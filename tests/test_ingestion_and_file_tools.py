from __future__ import annotations

import io
import json
import unittest
from types import SimpleNamespace

import httpx
from docx import Document as DocxDocument
from pptx import Presentation

from bot.db.database import ChunkRecord, Database, FileRecord
from bot.services.chunker import chunk_segments
from bot.services.embedder import EmbedClient
from bot.services.extractor import ExtractedSegment, extract_text, is_supported_file
from bot.services.ingestion import AttachmentInput, IngestionService
from bot.services.tools.file_tools import list_files, read_file_section
from bot.services.vector_store import VectorStore


def _build_minimal_pdf(text: str) -> bytes:
    """Create a minimal single-page PDF containing ASCII text extractable by pypdf."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)


class TestExtractorAndChunker(unittest.TestCase):
    def test_extract_pdf_with_page_number(self) -> None:
        pdf_bytes = _build_minimal_pdf("Midterm exam is scheduled for June 25.")
        result = extract_text(pdf_bytes, "syllabus.pdf", "application/pdf")
        self.assertTrue(result.supported)
        self.assertTrue(result.has_text)
        self.assertEqual(result.file_ext, "pdf")
        self.assertEqual(result.segments[0].page_number, 1)
        self.assertIn("June 25", result.segments[0].text)

    def test_extract_docx_paragraphs_and_tables(self) -> None:
        doc = DocxDocument()
        doc.add_paragraph("კურსის სილაბუსი")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "ეტაპი"
        table.cell(0, 1).text = "ქულა"
        table.cell(1, 0).text = "ეტაპი 2"
        table.cell(1, 1).text = "8"
        buf = io.BytesIO()
        doc.save(buf)

        result = extract_text(buf.getvalue(), "plan.docx")
        self.assertTrue(result.supported)
        self.assertTrue(result.has_text)
        combined = result.segments[0].text
        self.assertIn("კურსის სილაბუსი", combined)
        self.assertIn("ეტაპი 2 | 8", combined)

    def test_extract_docx_sdt_content_controls_and_skip_deleted(self) -> None:
        from docx.oxml import parse_xml

        doc = DocxDocument()
        p = doc.add_paragraph()
        p._p.append(
            parse_xml(
                '<w:sdt xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "  <w:sdtContent>"
                "    <w:r><w:t>ეტაპი 2 — მინიმუმ 3 tool და შეცდომებთან გამკლავება</w:t></w:r>"
                "  </w:sdtContent>"
                "</w:sdt>"
            )
        )
        p._p.append(
            parse_xml(
                '<w:del xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "  <w:r><w:delText>DELETED_SHOULD_NOT_APPEAR</w:delText></w:r>"
                "</w:del>"
            )
        )
        buf = io.BytesIO()
        doc.save(buf)

        result = extract_text(buf.getvalue(), "AI___.docx")
        self.assertTrue(result.supported)
        self.assertTrue(result.has_text)
        self.assertIn("ეტაპი 2 — მინიმუმ 3 tool", result.segments[0].text)
        self.assertNotIn("DELETED_SHOULD_NOT_APPEAR", result.segments[0].text)

    def test_extract_pptx_slides_and_notes(self) -> None:
        prs = Presentation()
        slide1 = prs.slides.add_slide(prs.slide_layouts[1])
        slide1.shapes.title.text = "LLM Agents"
        slide1.placeholders[1].text = "PEAS and environment properties"
        slide1.notes_slide.notes_text_frame.text = "Mention goal-based reasoning"
        slide2 = prs.slides.add_slide(prs.slide_layouts[1])
        slide2.shapes.title.text = "Tool Calling"
        slide2.placeholders[1].text = "Avoid static if branches"
        buf = io.BytesIO()
        prs.save(buf)

        result = extract_text(buf.getvalue(), "lecture.pptx")
        self.assertTrue(result.supported)
        self.assertEqual(len(result.segments), 2)
        self.assertEqual(result.segments[0].page_number, 1)
        self.assertIn("Mention goal-based reasoning", result.segments[0].text)
        self.assertEqual(result.segments[1].page_number, 2)

    def test_unsupported_binary_rejected(self) -> None:
        self.assertFalse(is_supported_file("diagram.png", "image/png"))
        res = extract_text(b"\x89PNG\r\n\x1a\n\x00\x00", "diagram.png", "image/png")
        self.assertFalse(res.supported)
        self.assertFalse(res.has_text)

    def test_chunk_segments_preserves_pages_and_overlap(self) -> None:
        long_page = "Paragraph about semantic RAG search and vector indexing. " * 25
        segments = [
            ExtractedSegment(text=long_page, page_number=1),
            ExtractedSegment(text="Second page summary about DeepSeek tool calling.", page_number=2),
        ]
        chunks = chunk_segments(segments, chunk_size=300, chunk_overlap=60)
        self.assertGreaterEqual(len(chunks), 5)
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))
        self.assertEqual(chunks[0].page_number, 1)
        self.assertEqual(chunks[-1].page_number, 2)


class TestDatabaseIngestionAndFileTools(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.db = Database(":memory:")
        await self.db.connect()
        self.fail_embed = False

        def handler(request: httpx.Request) -> httpx.Response:
            if self.fail_embed:
                return httpx.Response(503, text="GPU server offline")
            body = json.loads(request.content)
            vecs = [[0.25, 0.75, 0.0, 0.0] for _ in body["texts"]]
            return httpx.Response(
                200,
                json={
                    "model": "multilingual-e5-small",
                    "dimensions": 4,
                    "count": len(vecs),
                    "elapsed_ms": 1.5,
                    "embeddings": vecs,
                },
            )

        self.embedder = EmbedClient(
            "http://embed-test",
            max_retries=1,
            retry_backoff=0.0,
            transport=httpx.MockTransport(handler),
        )
        await self.embedder.start()
        self.store = VectorStore(":memory:", "test_collection")
        await self.store.connect()
        self.ingestion = IngestionService(
            self.db,
            self.embedder,
            self.store,
            max_file_size_mb=1.0,
            chunk_size=300,
            chunk_overlap=50,
            workers=1,
        )

    async def asyncTearDown(self) -> None:
        await self.ingestion.stop()
        await self.store.close()
        await self.embedder.close()
        await self.db.close()

    async def test_database_crud_stats_and_channel_sync(self) -> None:
        rec = FileRecord(
            attachment_id=10,
            guild_id=1,
            channel_id=100,
            channel_name="lectures",
            message_id=500,
            author_id=42,
            author_name="mariammikava14",
            filename="week6.pdf",
            file_ext="pdf",
            content_type="application/pdf",
            file_size=1024,
            message_content="Stage 1 notes",
            status="pending",
            error_message=None,
            created_at="2026-12-25T12:00:00+00:00",
        )
        await self.db.upsert_file(rec)
        await self.db.mark_file_indexed(
            10,
            [
                ChunkRecord("p-0", 10, 0, 1, "Page 1 PEAS overview"),
                ChunkRecord("p-1", 10, 1, 2, "Page 2 environment axes"),
            ],
        )
        self.assertTrue(await self.db.is_file_indexed(10))

        stats = await self.db.get_stats(1, allowed_channel_ids=[100])
        self.assertEqual(stats.indexed_files, 1)
        self.assertEqual(stats.total_chunks, 2)
        self.assertEqual(stats.by_extension, {"pdf": 1})

        await self.db.update_channel_sync(100, 1, 500)
        await self.db.update_channel_sync(100, 1, 450)  # Must not regress checkpoint
        self.assertEqual(await self.db.get_channel_sync(100), 500)

        deleted = await self.db.delete_files_by_message_ids([500])
        self.assertEqual(deleted, [10])
        self.assertIsNone(await self.db.get_file(10))

    async def test_ingestion_queue_limits_offline_and_delete(self) -> None:
        await self.ingestion.start()
        pdf_bytes = _build_minimal_pdf("Docker Compose runs Qdrant on port 6333.")

        async def dl_pdf() -> bytes:
            return pdf_bytes

        async def dl_txt() -> bytes:
            return b"Should fail while embed API is offline."

        item = AttachmentInput(
            attachment_id=201,
            guild_id=1,
            channel_id=100,
            channel_name="devops",
            message_id=601,
            author_id=7,
            author_name="Mariam",
            filename="docker.pdf",
            content_type="application/pdf",
            file_size=len(pdf_bytes),
            message_content="Qdrant setup",
            created_at="2026-12-26T10:00:00+00:00",
            download_fn=dl_pdf,
        )
        self.assertTrue(await self.ingestion.enqueue(item))
        await self.ingestion.wait_until_idle()
        self.assertTrue(await self.db.is_file_indexed(201))

        # Re-ingesting without force skips
        skip = await self.ingestion.ingest_attachment(item, force=False)
        self.assertEqual(skip.status, "skipped")

        # Oversized file marked unsupported
        huge = AttachmentInput(
            attachment_id=202,
            guild_id=1,
            channel_id=100,
            channel_name="devops",
            message_id=602,
            author_id=7,
            author_name="Mariam",
            filename="huge.pdf",
            content_type="application/pdf",
            file_size=5 * 1024 * 1024,
            message_content=None,
            created_at="2026-12-26T10:01:00+00:00",
            download_fn=dl_pdf,
        )
        res_huge = await self.ingestion.ingest_attachment(huge)
        self.assertEqual(res_huge.status, "unsupported")

        # Offline embed API marks failed cleanly without crashing
        self.fail_embed = True
        offline_item = AttachmentInput(
            attachment_id=203,
            guild_id=1,
            channel_id=100,
            channel_name="devops",
            message_id=603,
            author_id=7,
            author_name="Mariam",
            filename="notes.txt",
            content_type="text/plain",
            file_size=40,
            message_content=None,
            created_at="2026-12-26T10:02:00+00:00",
            download_fn=dl_txt,
        )
        res_off = await self.ingestion.ingest_attachment(offline_item)
        self.assertEqual(res_off.status, "failed")
        stored_off = await self.db.get_file(203)
        self.assertIsNotNone(stored_off)
        assert stored_off is not None
        self.assertEqual(stored_off.status, "failed")

        # Delete removes SQLite record and Qdrant vectors
        removed = await self.ingestion.delete_messages([601])
        self.assertEqual(removed, 1)
        hits = await self.store.search([0.25, 0.75, 0.0, 0.0], guild_id=1, allowed_channel_ids=[100])
        self.assertEqual(hits, [])

    async def test_file_tools_permissions_and_error_handling(self) -> None:
        async def dl_pub() -> bytes:
            return b"Public syllabus line one.\n\nPublic syllabus line two."

        async def dl_priv() -> bytes:
            return b"Private admin-only salary spreadsheet."

        await self.ingestion.ingest_attachment(
            AttachmentInput(
                attachment_id=301,
                guild_id=1,
                channel_id=100,
                channel_name="study",
                message_id=701,
                author_id=7,
                author_name="Mariam",
                filename="syllabus.txt",
                content_type="text/plain",
                file_size=55,
                message_content=None,
                created_at="2026-12-26T11:00:00+00:00",
                download_fn=dl_pub,
            )
        )
        await self.ingestion.ingest_attachment(
            AttachmentInput(
                attachment_id=302,
                guild_id=1,
                channel_id=999,
                channel_name="admin-private",
                message_id=702,
                author_id=8,
                author_name="Admin",
                filename="secret.txt",
                content_type="text/plain",
                file_size=45,
                message_content=None,
                created_at="2026-12-26T11:05:00+00:00",
                download_fn=dl_priv,
            )
        )

        ctx = SimpleNamespace(guild_id=1, allowed_channel_ids=(100,))

        listed = await list_files(self.db, ctx, {"channel_name": "#study", "file_ext": "txt"})
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["files"][0]["attachment_id"], 301)

        # Private channel file must not appear or be readable
        listed_all = await list_files(self.db, ctx, {})
        self.assertEqual([f["attachment_id"] for f in listed_all["files"]], [301])

        denied = await read_file_section(self.db, ctx, {"attachment_id": 302})
        self.assertIn("error", denied)

        # Parameter validation errors
        missing = await read_file_section(self.db, ctx, {})
        self.assertIn("error", missing)
        invalid_limit = await list_files(self.db, ctx, {"limit": "many"})
        self.assertIn("error", invalid_limit)

        # Empty result guidance
        empty = await list_files(self.db, ctx, {"filename_contains": "nonexistent_xyz"})
        self.assertEqual(empty["count"], 0)
        self.assertIn("message", empty)

        # Valid chunk read
        section = await read_file_section(self.db, ctx, {"attachment_id": 301, "chunk_index": 0})
        self.assertEqual(section["count"], 1)
        self.assertIn("Public syllabus", section["chunks"][0]["content"])
        self.assertEqual(section["sources"][0]["filename"], "syllabus.txt")


if __name__ == "__main__":
    unittest.main()
