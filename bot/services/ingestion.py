from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import discord

try:
    from ..db.database import ChunkRecord, Database, FileRecord
    from .chunker import TextChunk, chunk_segments
    from .embedder import EmbedAPIError, EmbedClient
    from .extractor import extract_text, is_supported_file, normalize_extension
    from .vector_store import ChunkPayload, VectorStore, VectorStoreError, make_point_id
except ImportError:
    from db.database import ChunkRecord, Database, FileRecord
    from services.chunker import TextChunk, chunk_segments
    from services.embedder import EmbedAPIError, EmbedClient
    from services.extractor import extract_text, is_supported_file, normalize_extension
    from services.vector_store import ChunkPayload, VectorStore, VectorStoreError, make_point_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AttachmentInput:
    attachment_id: int
    guild_id: int
    channel_id: int
    channel_name: str | None
    message_id: int
    author_id: int
    author_name: str | None
    filename: str
    content_type: str | None
    file_size: int
    message_content: str | None
    created_at: str
    download_fn: Callable[[], Awaitable[bytes]]

    @classmethod
    def from_discord(
        cls,
        message: discord.Message,
        attachment: discord.Attachment,
    ) -> AttachmentInput:
        if message.guild is None:
            raise ValueError("Cannot build AttachmentInput for a message outside a guild.")
        created = message.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        channel_name = getattr(message.channel, "name", None)
        author_name = getattr(message.author, "display_name", None) or getattr(
            message.author, "name", None
        )
        return cls(
            attachment_id=int(attachment.id),
            guild_id=int(message.guild.id),
            channel_id=int(message.channel.id),
            channel_name=channel_name,
            message_id=int(message.id),
            author_id=int(message.author.id),
            author_name=author_name,
            filename=attachment.filename,
            content_type=attachment.content_type,
            file_size=int(attachment.size),
            message_content=(message.content or "").strip() or None,
            created_at=created.astimezone(timezone.utc).isoformat(),
            download_fn=attachment.read,
        )


@dataclass(frozen=True)
class IngestResult:
    attachment_id: int
    filename: str
    status: str
    chunks_count: int = 0
    error: str | None = None


def _build_passage_text(item: AttachmentInput, chunk: TextChunk) -> str:
    header_parts = [f"File: {item.filename}"]
    if item.channel_name:
        header_parts.append(f"Channel: #{item.channel_name}")
    if chunk.page_number is not None:
        header_parts.append(f"Page/Slide: {chunk.page_number}")
    header = " | ".join(header_parts)

    if chunk.chunk_index == 0 and item.message_content:
        caption = item.message_content[:300]
        return f"{header}\nMessage context: {caption}\n\n{chunk.content}"
    return f"{header}\n\n{chunk.content}"


class IngestionService:
    """Downloads, parses, chunks, embeds, and indexes Discord file attachments asynchronously."""

    def __init__(
        self,
        db: Database,
        embedder: EmbedClient,
        vector_store: VectorStore,
        *,
        max_file_size_mb: float = 20.0,
        chunk_size: int = 900,
        chunk_overlap: int = 150,
        workers: int = 2,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.vector_store = vector_store
        self.max_file_size_bytes = int(max(1.0, float(max_file_size_mb)) * 1024 * 1024)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.worker_count = max(1, int(workers))

        self._queue: asyncio.Queue[AttachmentInput] = asyncio.Queue()
        self._tracked_ids: set[int] = set()
        self._workers: list[asyncio.Task[Any]] = []

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    @property
    def in_flight_count(self) -> int:
        return len(self._tracked_ids)

    @property
    def is_running(self) -> bool:
        return any(not task.done() for task in self._workers)

    async def start(self) -> None:
        if self.is_running:
            return
        self._workers = [
            asyncio.create_task(self._worker_loop(idx), name=f"ingestion-worker-{idx}")
            for idx in range(self.worker_count)
        ]
        logger.info("Started %d background ingestion worker(s).", self.worker_count)

    async def stop(self) -> None:
        if not self._workers:
            return
        for task in self._workers:
            task.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self._tracked_ids.clear()
        logger.info("Stopped background ingestion workers.")

    async def enqueue(self, item: AttachmentInput) -> bool:
        if item.attachment_id in self._tracked_ids:
            return False
        self._tracked_ids.add(item.attachment_id)
        await self._queue.put(item)
        return True

    async def wait_until_idle(self) -> None:
        await self._queue.join()

    async def _worker_loop(self, worker_id: int) -> None:
        while True:
            item = await self._queue.get()
            try:
                result = await self.ingest_attachment(item)
                if result.status == "indexed":
                    logger.info(
                        "[worker-%d] Indexed '%s' (%d chunks)",
                        worker_id,
                        item.filename,
                        result.chunks_count,
                    )
                elif result.status == "failed":
                    logger.warning(
                        "[worker-%d] Failed to index '%s': %s",
                        worker_id,
                        item.filename,
                        result.error,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "[worker-%d] Unexpected error while processing attachment %s",
                    worker_id,
                    item.attachment_id,
                )
            finally:
                self._tracked_ids.discard(item.attachment_id)
                self._queue.task_done()

    def _build_record(
        self,
        item: AttachmentInput,
        *,
        file_ext: str,
        status: str,
        error_message: str | None = None,
    ) -> FileRecord:
        return FileRecord(
            attachment_id=item.attachment_id,
            guild_id=item.guild_id,
            channel_id=item.channel_id,
            channel_name=item.channel_name,
            message_id=item.message_id,
            author_id=item.author_id,
            author_name=item.author_name,
            filename=item.filename,
            file_ext=file_ext or None,
            content_type=item.content_type,
            file_size=item.file_size,
            message_content=item.message_content,
            status=status,
            error_message=error_message,
            created_at=item.created_at,
            indexed_at=None,
        )

    async def ingest_attachment(
        self,
        item: AttachmentInput,
        *,
        force: bool = False,
    ) -> IngestResult:
        if not force and await self.db.is_file_indexed(item.attachment_id):
            return IngestResult(
                attachment_id=item.attachment_id,
                filename=item.filename,
                status="skipped",
            )

        ext = normalize_extension(item.filename)

        if item.file_size > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes / (1024 * 1024)
            reason = f"File exceeds {max_mb:.1f} MB size limit."
            await self.db.upsert_file(
                self._build_record(item, file_ext=ext, status="unsupported", error_message=reason)
            )
            return IngestResult(
                attachment_id=item.attachment_id,
                filename=item.filename,
                status="unsupported",
                error=reason,
            )

        if not is_supported_file(item.filename, item.content_type):
            reason = f"Unsupported file format: .{ext or 'unknown'}"
            await self.db.upsert_file(
                self._build_record(item, file_ext=ext, status="unsupported", error_message=reason)
            )
            return IngestResult(
                attachment_id=item.attachment_id,
                filename=item.filename,
                status="unsupported",
                error=reason,
            )

        await self.db.upsert_file(self._build_record(item, file_ext=ext, status="pending"))

        try:
            raw_bytes = await item.download_fn()
            extraction = await asyncio.to_thread(
                extract_text,
                raw_bytes,
                item.filename,
                item.content_type,
            )

            if not extraction.supported:
                reason = extraction.reason or "Unsupported file format."
                await self.db.mark_file_status(item.attachment_id, "unsupported", reason)
                return IngestResult(
                    attachment_id=item.attachment_id,
                    filename=item.filename,
                    status="unsupported",
                    error=reason,
                )

            if not extraction.has_text:
                reason = extraction.reason or "File contains no extractable text."
                await self.db.mark_file_status(item.attachment_id, "failed", reason)
                return IngestResult(
                    attachment_id=item.attachment_id,
                    filename=item.filename,
                    status="failed",
                    error=reason,
                )

            chunks = await asyncio.to_thread(
                chunk_segments,
                extraction.segments,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            if not chunks:
                reason = "Chunking produced no indexable text."
                await self.db.mark_file_status(item.attachment_id, "failed", reason)
                return IngestResult(
                    attachment_id=item.attachment_id,
                    filename=item.filename,
                    status="failed",
                    error=reason,
                )

            passage_texts = [_build_passage_text(item, chunk) for chunk in chunks]
            vectors = await self.embedder.embed_passages(passage_texts)

            if force:
                await self.vector_store.delete_by_attachment_ids([item.attachment_id])

            final_ext = extraction.file_ext or ext or "txt"
            payloads: list[ChunkPayload] = []
            chunk_records: list[ChunkRecord] = []

            for chunk, vector in zip(chunks, vectors):
                point_id = make_point_id(item.attachment_id, chunk.chunk_index)
                payloads.append(
                    ChunkPayload(
                        point_id=point_id,
                        vector=vector,
                        attachment_id=item.attachment_id,
                        guild_id=item.guild_id,
                        channel_id=item.channel_id,
                        channel_name=item.channel_name,
                        message_id=item.message_id,
                        author_id=item.author_id,
                        author_name=item.author_name,
                        filename=item.filename,
                        file_ext=final_ext,
                        chunk_index=chunk.chunk_index,
                        page_number=chunk.page_number,
                        content=chunk.content,
                        created_at=item.created_at,
                    )
                )
                chunk_records.append(
                    ChunkRecord(
                        point_id=point_id,
                        attachment_id=item.attachment_id,
                        chunk_index=chunk.chunk_index,
                        page_number=chunk.page_number,
                        content=chunk.content,
                    )
                )

            await self.vector_store.upsert_chunks(payloads)
            await self.db.mark_file_indexed(item.attachment_id, chunk_records)

            return IngestResult(
                attachment_id=item.attachment_id,
                filename=item.filename,
                status="indexed",
                chunks_count=len(chunk_records),
            )
        except (EmbedAPIError, VectorStoreError) as exc:
            err = str(exc)[:500]
            await self.db.mark_file_status(item.attachment_id, "failed", err)
            return IngestResult(
                attachment_id=item.attachment_id,
                filename=item.filename,
                status="failed",
                error=err,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"[:500]
            await self.db.mark_file_status(item.attachment_id, "failed", err)
            return IngestResult(
                attachment_id=item.attachment_id,
                filename=item.filename,
                status="failed",
                error=err,
            )

    async def delete_messages(self, message_ids: Sequence[int]) -> int:
        ids = list(dict.fromkeys(int(mid) for mid in message_ids))
        if not ids:
            return 0
        deleted_attachments = await self.db.delete_files_by_message_ids(ids)
        try:
            if deleted_attachments:
                await self.vector_store.delete_by_attachment_ids(deleted_attachments)
            await self.vector_store.delete_by_message_ids(ids)
        except VectorStoreError as exc:
            logger.warning("Failed to remove deleted message vectors from Qdrant: %s", exc)
        return len(deleted_attachments)
