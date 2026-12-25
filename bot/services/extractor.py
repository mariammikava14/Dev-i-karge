from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pptx import Presentation
from pypdf import PdfReader

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        "txt",
        "md",
        "markdown",
        "rst",
        "csv",
        "tsv",
        "json",
        "jsonl",
        "yaml",
        "yml",
        "toml",
        "ini",
        "cfg",
        "conf",
        "xml",
        "html",
        "htm",
        "log",
        "sql",
        "py",
        "js",
        "mjs",
        "cjs",
        "ts",
        "tsx",
        "jsx",
        "java",
        "kt",
        "c",
        "cpp",
        "cc",
        "h",
        "hpp",
        "cs",
        "go",
        "rs",
        "rb",
        "php",
        "sh",
        "bash",
        "zsh",
        "css",
        "scss",
        "tex",
        "dockerfile",
    }
)

DOCUMENT_EXTENSIONS: frozenset[str] = frozenset({"pdf", "docx", "pptx"})
SUPPORTED_EXTENSIONS: frozenset[str] = TEXT_EXTENSIONS | DOCUMENT_EXTENSIONS


@dataclass(frozen=True)
class ExtractedSegment:
    text: str
    page_number: int | None = None


@dataclass(frozen=True)
class ExtractionResult:
    segments: list[ExtractedSegment]
    file_ext: str
    supported: bool
    reason: str | None = None

    @property
    def has_text(self) -> bool:
        return any(seg.text.strip() for seg in self.segments)


def normalize_extension(filename: str) -> str:
    suffix = Path(filename).suffix.lower().lstrip(".")
    if not suffix and filename.lower() == "dockerfile":
        return "dockerfile"
    return suffix


def is_supported_file(filename: str, content_type: str | None = None) -> bool:
    ext = normalize_extension(filename)
    if ext in SUPPORTED_EXTENSIONS:
        return True
    if content_type:
        ct = content_type.split(";")[0].strip().lower()
        if ct.startswith("text/") or ct in {
            "application/pdf",
            "application/json",
            "application/xml",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        }:
            return True
    return False


def _decode_text_bytes(data: bytes) -> str:
    if b"\x00" in data[:4096]:
        raise ValueError("File appears to contain binary data rather than plain text.")
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_pdf(data: bytes) -> ExtractionResult:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            return ExtractionResult(
                segments=[],
                file_ext="pdf",
                supported=True,
                reason=f"Encrypted PDF could not be decrypted: {exc}",
            )
        if not decrypted:
            return ExtractionResult(
                segments=[],
                file_ext="pdf",
                supported=True,
                reason="PDF is password-protected.",
            )

    segments: list[ExtractedSegment] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            segments.append(ExtractedSegment(text=text, page_number=page_idx))

    if not segments:
        return ExtractionResult(
            segments=[],
            file_ext="pdf",
            supported=True,
            reason="PDF contains no extractable text (possibly scanned images without OCR).",
        )
    return ExtractionResult(segments=segments, file_ext="pdf", supported=True)


def _extract_docx(data: bytes) -> ExtractionResult:
    doc = DocxDocument(io.BytesIO(data))
    parts: list[str] = []

    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if text:
                parts.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            table_lines: list[str] = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    table_lines.append(" | ".join(cells))
            if table_lines:
                parts.append("\n".join(table_lines))

    full_text = "\n\n".join(parts).strip()
    if not full_text:
        return ExtractionResult(
            segments=[],
            file_ext="docx",
            supported=True,
            reason="DOCX document contains no extractable text.",
        )
    return ExtractionResult(
        segments=[ExtractedSegment(text=full_text, page_number=None)],
        file_ext="docx",
        supported=True,
    )


def _extract_pptx(data: bytes) -> ExtractionResult:
    prs = Presentation(io.BytesIO(data))
    segments: list[ExtractedSegment] = []

    for slide_idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                lines = [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
                if lines:
                    parts.append("\n".join(lines))
            if shape.has_table:
                table_lines: list[str] = []
                for row in shape.table.rows:
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(cells):
                        table_lines.append(" | ".join(cells))
                if table_lines:
                    parts.append("\n".join(table_lines))

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Notes: {notes}")

        slide_text = "\n\n".join(parts).strip()
        if slide_text:
            segments.append(ExtractedSegment(text=slide_text, page_number=slide_idx))

    if not segments:
        return ExtractionResult(
            segments=[],
            file_ext="pptx",
            supported=True,
            reason="PPTX presentation contains no extractable slide text.",
        )
    return ExtractionResult(segments=segments, file_ext="pptx", supported=True)


def extract_text(
    data: bytes,
    filename: str,
    content_type: str | None = None,
) -> ExtractionResult:
    ext = normalize_extension(filename)
    if not is_supported_file(filename, content_type):
        return ExtractionResult(
            segments=[],
            file_ext=ext,
            supported=False,
            reason=f"Unsupported file format: .{ext or 'unknown'}",
        )

    ct = (content_type or "").split(";")[0].strip().lower()

    if ext == "pdf" or ct == "application/pdf":
        return _extract_pdf(data)
    if ext == "docx" or ct == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return _extract_docx(data)
    if ext == "pptx" or ct == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
        return _extract_pptx(data)

    try:
        text = _decode_text_bytes(data).strip()
    except ValueError as exc:
        return ExtractionResult(segments=[], file_ext=ext, supported=False, reason=str(exc))

    if not text:
        return ExtractionResult(
            segments=[],
            file_ext=ext or "txt",
            supported=True,
            reason="File is empty.",
        )
    return ExtractionResult(
        segments=[ExtractedSegment(text=text, page_number=None)],
        file_ext=ext or "txt",
        supported=True,
    )
