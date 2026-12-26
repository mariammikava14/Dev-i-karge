"""File metadata and section reader tools for the Discord RAG AI agent.

Author: mariammikava14
Tools provided:
- list_files: Search and filter indexed Discord files by metadata in SQLite.
- read_file_section: Read full pages, slides, or neighboring text chunks for a file.
"""

from __future__ import annotations

from typing import Any

try:
    from ...db.database import Database
except ImportError:
    from db.database import Database

LIST_FILES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "channel_name": {
            "type": "string",
            "description": "Optional channel name filter (partial match, e.g. 'homework' or '#lectures').",
        },
        "author_name": {
            "type": "string",
            "description": "Optional uploader display name or username filter (partial match).",
        },
        "file_ext": {
            "type": "string",
            "description": "Optional file extension filter without dot, e.g. 'pdf', 'docx', 'pptx', 'py'.",
        },
        "filename_contains": {
            "type": "string",
            "description": "Optional substring to match against the filename.",
        },
        "limit": {
            "type": "integer",
            "description": "Maximum number of files to return (1 to 30, default 10).",
            "minimum": 1,
            "maximum": 30,
        },
    },
    "required": [],
    "additionalProperties": False,
}

READ_FILE_SECTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "attachment_id": {
            "type": "integer",
            "description": "Discord attachment ID returned by list_files or search_file_contents.",
        },
        "page_number": {
            "type": "integer",
            "description": "Optional 1-based page number (PDF) or slide number (PPTX) to read.",
            "minimum": 1,
        },
        "chunk_index": {
            "type": "integer",
            "description": "Optional 0-based chunk index to center the reading window around.",
            "minimum": 0,
        },
        "window": {
            "type": "integer",
            "description": "Number of neighboring chunks before and after chunk_index (0 to 3, default 1).",
            "minimum": 0,
            "maximum": 3,
        },
    },
    "required": ["attachment_id"],
    "additionalProperties": False,
}


def _parse_int(value: Any, name: str, *, minimum: int | None = None, maximum: int | None = None) -> tuple[int | None, str | None]:
    if value is None:
        return None, None
    if isinstance(value, bool):
        return None, f"Invalid '{name}': expected an integer, got boolean."
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None, f"Invalid '{name}': expected an integer, got {value!r}."
    if minimum is not None and parsed < minimum:
        return None, f"Invalid '{name}': must be >= {minimum}."
    if maximum is not None and parsed > maximum:
        return None, f"Invalid '{name}': must be <= {maximum}."
    return parsed, None


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


async def list_files(
    db: Database,
    ctx: Any,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Tool: list_files

    Description:
        Search and list indexed files uploaded to the Discord server using metadata
        stored in SQLite, sorted from newest to oldest. Strictly respects the
        asking user's channel read permissions.

    Parameters:
        db (Database): Connected async SQLite repository instance.
        ctx (SearchContext): Request context providing guild_id and allowed_channel_ids.
        arguments (dict): Tool call arguments supporting:
            - channel_name (str, optional): Partial channel name filter.
            - author_name (str, optional): Partial author name filter.
            - file_ext (str, optional): File extension such as 'pdf', 'docx', 'pptx'.
            - filename_contains (str, optional): Substring match on filename.
            - limit (int, optional): Max results between 1 and 30 (default 10).

    Returns:
        dict: JSON-serializable payload with:
            - count (int): Number of matching indexed files.
            - files (list[dict]): File summaries including attachment_id, filename,
              file_ext, channel_name, author_name, created_at, and jump_url.
            - sources (list[dict]): Normalized citation objects for Discord embeds.
            - message (str, optional): Hint when no files match.
            - error (str, optional): Structured error description on failure.
    """
    if not isinstance(arguments, dict):
        return {"error": "Tool arguments must be a JSON object.", "recoverable": True}

    limit, err = _parse_int(arguments.get("limit", 10), "limit", minimum=1, maximum=30)
    if err:
        return {"error": err, "recoverable": True}
    assert limit is not None

    channel_name = _clean_optional_str(arguments.get("channel_name"))
    author_name = _clean_optional_str(arguments.get("author_name"))
    file_ext = _clean_optional_str(arguments.get("file_ext"))
    filename_contains = _clean_optional_str(arguments.get("filename_contains"))

    try:
        records = await db.list_files(
            guild_id=int(ctx.guild_id),
            allowed_channel_ids=list(ctx.allowed_channel_ids),
            channel_name=channel_name,
            author_name=author_name,
            file_ext=file_ext,
            filename_contains=filename_contains,
            status="indexed",
            limit=limit,
        )
    except Exception as exc:
        return {
            "error": f"Database error while listing files: {exc}",
            "recoverable": True,
            "hint": "Inform the user that the local file index is temporarily unavailable.",
        }

    if not records:
        return {
            "count": 0,
            "files": [],
            "sources": [],
            "message": (
                "No indexed files matched those filters in channels the user can access. "
                "Try loosening the filters, checking search_file_contents, or searching chat with search_channel_messages."
            ),
        }

    files_out = [record.to_summary_dict() for record in records]
    sources = [
        {
            "attachment_id": record.attachment_id,
            "filename": record.filename,
            "channel_name": record.channel_name or "unknown",
            "author_name": record.author_name or "unknown",
            "page_number": None,
            "jump_url": record.jump_url,
        }
        for record in records
    ]
    return {
        "count": len(files_out),
        "files": files_out,
        "sources": sources,
    }


async def read_file_section(
    db: Database,
    ctx: Any,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Tool: read_file_section

    Description:
        Read full text chunks from a specific indexed file stored in SQLite, either
        by page/slide number, by a chunk index with neighboring context window, or
        from the start of the document. Verifies guild membership and channel access
        permissions before returning any content.

    Parameters:
        db (Database): Connected async SQLite repository instance.
        ctx (SearchContext): Request context providing guild_id and allowed_channel_ids.
        arguments (dict): Tool call arguments supporting:
            - attachment_id (int, required): Target Discord attachment ID.
            - page_number (int, optional): 1-based page/slide number to read.
            - chunk_index (int, optional): 0-based chunk index to center around.
            - window (int, optional): Neighboring chunks on each side (0-3, default 1).

    Returns:
        dict: JSON-serializable payload with:
            - file (dict): File metadata summary including filename and jump_url.
            - total_chunks (int): Total chunks indexed for this file.
            - count (int): Number of returned chunks.
            - chunks (list[dict]): Ordered chunk objects with chunk_index, page_number, and content.
            - sources (list[dict]): Citation metadata for Discord embeds.
            - error (str, optional): Structured error description on invalid input or access denial.
    """
    if not isinstance(arguments, dict):
        return {"error": "Tool arguments must be a JSON object.", "recoverable": True}

    raw_att_id = arguments.get("attachment_id")
    if raw_att_id is None:
        return {
            "error": "Missing required parameter 'attachment_id'.",
            "recoverable": True,
            "hint": "Call list_files or search_file_contents first to obtain an attachment_id.",
        }

    attachment_id, err = _parse_int(raw_att_id, "attachment_id", minimum=1)
    if err:
        return {"error": err, "recoverable": True}
    assert attachment_id is not None

    page_number, err = _parse_int(arguments.get("page_number"), "page_number", minimum=1)
    if err:
        return {"error": err, "recoverable": True}

    chunk_index, err = _parse_int(arguments.get("chunk_index"), "chunk_index", minimum=0)
    if err:
        return {"error": err, "recoverable": True}

    window, err = _parse_int(arguments.get("window", 1), "window", minimum=0, maximum=3)
    if err:
        return {"error": err, "recoverable": True}
    assert window is not None

    try:
        record = await db.get_file(attachment_id)
    except Exception as exc:
        return {"error": f"Database error while loading file metadata: {exc}", "recoverable": True}

    allowed_set = set(ctx.allowed_channel_ids)
    if (
        record is None
        or record.guild_id != int(ctx.guild_id)
        or record.channel_id not in allowed_set
    ):
        return {
            "error": f"File with attachment_id={attachment_id} was not found or is not accessible to this user.",
            "recoverable": True,
            "hint": "Use list_files or search_file_contents to locate an accessible file.",
        }

    if record.status != "indexed":
        return {
            "error": (
                f"File '{record.filename}' is not indexed (status='{record.status}'"
                f"{': ' + record.error_message if record.error_message else ''})."
            ),
            "recoverable": True,
            "file": record.to_summary_dict(),
        }

    try:
        chunks = await db.get_chunk_window(
            attachment_id,
            chunk_index=chunk_index,
            page_number=page_number,
            window=window,
            max_chunks=6,
        )
        total_chunks = await db.get_chunk_count(attachment_id)
    except Exception as exc:
        return {"error": f"Database error while reading file chunks: {exc}", "recoverable": True}

    if not chunks:
        return {
            "count": 0,
            "total_chunks": total_chunks,
            "file": record.to_summary_dict(),
            "chunks": [],
            "sources": [],
            "message": (
                "No chunks found for the requested page_number or chunk_index. "
                f"This file has {total_chunks} chunk(s) indexed (0 to {max(0, total_chunks - 1)}). "
                "Try calling read_file_section with chunk_index=0 or omitting page_number."
            ),
        }

    first_page = next((c.page_number for c in chunks if c.page_number is not None), None)
    return {
        "file": record.to_summary_dict(),
        "total_chunks": total_chunks,
        "count": len(chunks),
        "chunks": [
            {
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "content": chunk.content,
            }
            for chunk in chunks
        ],
        "sources": [
            {
                "attachment_id": record.attachment_id,
                "filename": record.filename,
                "channel_name": record.channel_name or "unknown",
                "author_name": record.author_name or "unknown",
                "page_number": first_page,
                "jump_url": record.jump_url,
            }
        ],
    }


def register_file_tools(registry: Any, db: Database) -> None:
    """Register mariammikava14's SQLite file tools into a ToolRegistry."""

    async def _handle_list_files(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
        return await list_files(db, ctx, args)

    async def _handle_read_file_section(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
        return await read_file_section(db, ctx, args)

    registry.register(
        name="list_files",
        description=(
            "List and filter indexed files uploaded to the Discord server by channel name, "
            "uploader name, file extension (pdf/docx/pptx/py/txt), or filename substring. "
            "Use this for questions about what files exist, who uploaded a file, or recent uploads."
        ),
        parameters=LIST_FILES_SCHEMA,
        handler=_handle_list_files,
        author="mariammikava14",
    )

    registry.register(
        name="read_file_section",
        description=(
            "Read a specific page/slide or chunk window from an indexed file using its attachment_id. "
            "Use this after list_files or search_file_contents when you need fuller context or want to inspect a specific page."
        ),
        parameters=READ_FILE_SECTION_SCHEMA,
        handler=_handle_read_file_section,
        author="mariammikava14",
    )
