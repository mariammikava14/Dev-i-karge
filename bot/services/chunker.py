from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

try:
    from .extractor import ExtractedSegment
except ImportError:
    from extractor import ExtractedSegment

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    page_number: int | None
    content: str


def clean_text(text: str) -> str:
    normalized = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    normalized = _TRAILING_SPACE_RE.sub("\n", normalized)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def _find_split_point(text: str, start: int, max_end: int) -> int:
    window = text[start:max_end]
    min_offset = len(window) // 2

    for sep in ("\n\n", "\n", ". ", "! ", "? ", "; ", " "):
        idx = window.rfind(sep)
        if idx >= min_offset:
            return start + idx + len(sep)
    return max_end


def _split_text_with_overlap(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    pieces: list[str] = []
    start = 0
    length = len(text)
    safe_overlap = max(0, min(chunk_overlap, chunk_size // 2))

    while start < length:
        if start + chunk_size >= length:
            piece = text[start:].strip()
            if piece:
                pieces.append(piece)
            break

        end = _find_split_point(text, start, start + chunk_size)
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)

        next_start = max(end - safe_overlap, start + 1)
        # Snap overlap start forward to a clean word boundary if nearby
        if next_start < end and next_start > 0 and not text[next_start - 1].isspace():
            space_pos = text.find(" ", next_start, end)
            if space_pos != -1 and space_pos - next_start < 40:
                next_start = space_pos + 1

        if next_start <= start:
            next_start = end
        start = next_start

    return pieces


def chunk_segments(
    segments: Sequence[ExtractedSegment],
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    min_chunk_chars: int = 15,
) -> list[TextChunk]:
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters.")

    raw_chunks: list[tuple[int | None, str]] = []
    for segment in segments:
        cleaned = clean_text(segment.text)
        if not cleaned:
            continue
        for piece in _split_text_with_overlap(cleaned, chunk_size, chunk_overlap):
            raw_chunks.append((segment.page_number, piece))

    if not raw_chunks:
        return []

    filtered = [
        (page, content)
        for page, content in raw_chunks
        if len(content) >= min_chunk_chars
    ]
    if not filtered:
        # Preserve short single-line files rather than discarding all content
        filtered = raw_chunks

    return [
        TextChunk(chunk_index=idx, page_number=page, content=content)
        for idx, (page, content) in enumerate(filtered)
    ]
