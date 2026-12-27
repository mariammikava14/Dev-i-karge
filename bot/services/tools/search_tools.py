"""Semantic RAG and live Discord message search tools for the AI agent.

Author: 8LUKALEA8
Tools provided:
- search_file_contents: Semantic vector search across indexed files via Qdrant and Embed API.
- search_channel_messages: Live Discord channel chat history search via the Discord API.
"""

from __future__ import annotations

from typing import Any

try:
    from ..embedder import EmbedAPIError
    from ..retriever import RAGRetriever, SearchContext
    from ..vector_store import VectorStoreError
    from .registry import ToolRegistry
except ImportError:
    from services.embedder import EmbedAPIError
    from services.retriever import RAGRetriever, SearchContext
    from services.vector_store import VectorStoreError
    from services.tools.registry import ToolRegistry

SEARCH_FILE_CONTENTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Natural-language search query describing the information to find inside files.",
        },
        "channel_name": {
            "type": "string",
            "description": "Optional channel name filter (partial match, e.g. 'homework').",
        },
        "author_name": {
            "type": "string",
            "description": "Optional uploader name filter (partial match).",
        },
        "file_ext": {
            "type": "string",
            "description": "Optional file extension filter without dot, e.g. 'pdf', 'docx', 'pptx'.",
        },
        "limit": {
            "type": "integer",
            "description": "Maximum number of matching chunks to return (1 to 12, default 6).",
            "minimum": 1,
            "maximum": 12,
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}

SEARCH_CHANNEL_MESSAGES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Optional keyword or phrase to search for in recent Discord chat messages.",
        },
        "channel_name": {
            "type": "string",
            "description": "Optional channel name filter (partial match). Defaults to current channel and up to 4 readable channels.",
        },
        "author_name": {
            "type": "string",
            "description": "Optional message author display name or username filter (partial match).",
        },
        "limit": {
            "type": "integer",
            "description": "Maximum matching chat messages to return (1 to 15, default 8).",
            "minimum": 1,
            "maximum": 15,
        },
    },
    "required": [],
    "additionalProperties": False,
}


def _parse_int(
    value: Any,
    name: str,
    *,
    minimum: int,
    maximum: int,
) -> tuple[int | None, str | None]:
    if isinstance(value, bool):
        return None, f"Invalid '{name}': expected an integer, got boolean."
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None, f"Invalid '{name}': expected an integer, got {value!r}."
    if parsed < minimum or parsed > maximum:
        return None, f"Invalid '{name}': must be between {minimum} and {maximum}."
    return parsed, None


def _clean_opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


async def search_file_contents(
    retriever: RAGRetriever,
    ctx: SearchContext,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Tool: search_file_contents

    Description:
        Perform multilingual semantic RAG search across indexed Discord files by
        embedding the query through the remote RTX Embedding API and querying Qdrant
        with strict user channel permission filters.

    Parameters:
        retriever (RAGRetriever): Permission-aware RAG retrieval service.
        ctx (SearchContext): Request scope with guild_id and allowed_channel_ids.
        arguments (dict): Tool call arguments supporting:
            - query (str, required): Semantic search query in any supported language.
            - channel_name (str, optional): Partial channel name filter.
            - author_name (str, optional): Partial uploader name filter.
            - file_ext (str, optional): Extension filter such as 'pdf', 'docx', 'pptx'.
            - limit (int, optional): Max chunks to return between 1 and 12 (default 6).

    Returns:
        dict: JSON-serializable payload with:
            - count (int): Number of relevant chunks found.
            - matches (list[dict]): Ranked excerpts with attachment_id, filename,
              chunk_index, page_number, score, content, and jump_url.
            - sources (list[dict]): Citation records for Discord Embed rendering.
            - message (str, optional): Guidance when no chunks match.
            - error (str, optional): Structured recoverable error if Embed API or Qdrant fails.
    """
    if not isinstance(arguments, dict):
        return {"error": "Tool arguments must be a JSON object.", "recoverable": True}

    query = _clean_opt_str(arguments.get("query"))
    if not query:
        return {
            "error": "Missing or empty required parameter 'query'.",
            "recoverable": True,
            "hint": "Provide a descriptive search query string.",
        }

    limit, err = _parse_int(arguments.get("limit", 6), "limit", minimum=1, maximum=12)
    if err:
        return {"error": err, "recoverable": True}
    assert limit is not None

    channel_name = _clean_opt_str(arguments.get("channel_name"))
    author_name = _clean_opt_str(arguments.get("author_name"))
    file_ext = _clean_opt_str(arguments.get("file_ext"))

    try:
        hits = await retriever.search_chunks(
            ctx,
            query,
            channel_name=channel_name,
            author_name=author_name,
            file_ext=file_ext,
            limit=limit,
        )
    except EmbedAPIError as exc:
        return {
            "error": f"Embedding service is currently unreachable: {exc}",
            "recoverable": True,
            "hint": (
                "Semantic search is temporarily offline because the embedding server is unreachable. "
                "Fall back to list_files + read_file_section or search_channel_messages to help the user."
            ),
        }
    except VectorStoreError as exc:
        return {
            "error": f"Vector database search failed: {exc}",
            "recoverable": True,
            "hint": "Qdrant is unavailable. Fall back to list_files, read_file_section, or search_channel_messages.",
        }
    except Exception as exc:
        return {
            "error": f"Unexpected search error: {type(exc).__name__}: {exc}",
            "recoverable": True,
        }

    if not hits:
        return {
            "count": 0,
            "matches": [],
            "sources": [],
            "message": (
                "No relevant file chunks matched this query in accessible channels. "
                "Try rephrasing the query (e.g. synonyms or English/Georgian equivalent), "
                "loosening filters, or using list_files / search_channel_messages."
            ),
        }

    return {
        "count": len(hits),
        "matches": [hit.to_tool_dict() for hit in hits],
        "sources": [hit.to_source_dict() for hit in hits],
    }


async def search_channel_messages(
    retriever: RAGRetriever,
    ctx: SearchContext,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Tool: search_channel_messages

    Description:
        Search recent live chat messages directly via the Discord API across channels
        the asking user is allowed to read. Useful when important details (such as
        deadlines, corrections, or comments about an uploaded file) were discussed in
        chat rather than written inside the attached document.

    Parameters:
        retriever (RAGRetriever): Permission-aware RAG retrieval service.
        ctx (SearchContext): Request scope with guild, current_channel_id, and allowed_channel_ids.
        arguments (dict): Tool call arguments supporting:
            - query (str, optional): Keyword or phrase to match against message text and filenames.
            - channel_name (str, optional): Partial channel name filter.
            - author_name (str, optional): Partial author name filter.
            - limit (int, optional): Max matching messages between 1 and 15 (default 8).

    Returns:
        dict: JSON-serializable payload with:
            - count (int): Number of matching Discord messages found.
            - messages (list[dict]): Matching chat messages with channel_name, author_name,
              content, attachments, created_at, and jump_url.
            - sources (list[dict]): Citation records linking directly to the Discord messages.
            - message (str, optional): Guidance when no messages match.
            - error (str, optional): Structured recoverable error if Discord history cannot be read.
    """
    if not isinstance(arguments, dict):
        return {"error": "Tool arguments must be a JSON object.", "recoverable": True}

    limit, err = _parse_int(arguments.get("limit", 8), "limit", minimum=1, maximum=15)
    if err:
        return {"error": err, "recoverable": True}
    assert limit is not None

    query = _clean_opt_str(arguments.get("query"))
    channel_name = _clean_opt_str(arguments.get("channel_name"))
    author_name = _clean_opt_str(arguments.get("author_name"))

    try:
        messages = await retriever.search_channel_messages(
            ctx,
            query=query,
            channel_name=channel_name,
            author_name=author_name,
            limit=limit,
        )
    except RuntimeError as exc:
        return {
            "error": str(exc),
            "recoverable": True,
            "hint": "Live Discord message search is unavailable in this context. Try search_file_contents or list_files.",
        }
    except Exception as exc:
        return {
            "error": f"Failed to search Discord channel messages: {type(exc).__name__}: {exc}",
            "recoverable": True,
        }

    if not messages:
        return {
            "count": 0,
            "messages": [],
            "sources": [],
            "message": (
                "No recent chat messages matched those criteria in accessible channels. "
                "Try broader keywords, another channel, or search indexed documents via search_file_contents."
            ),
        }

    return {
        "count": len(messages),
        "messages": [msg.to_tool_dict() for msg in messages],
        "sources": [msg.to_source_dict() for msg in messages],
    }


def register_search_tools(registry: ToolRegistry, retriever: RAGRetriever) -> None:
    """Register 8LUKALEA8's semantic RAG and live Discord message search tools."""

    async def _handle_search_file_contents(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
        return await search_file_contents(retriever, ctx, args)

    async def _handle_search_channel_messages(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
        return await search_channel_messages(retriever, ctx, args)

    registry.register(
        name="search_file_contents",
        description=(
            "Semantically search inside indexed Discord files (PDF, DOCX, PPTX, TXT, code) using Qdrant "
            "vector search. Use this when the user asks about topics, facts, dates, or explanations written inside files."
        ),
        parameters=SEARCH_FILE_CONTENTS_SCHEMA,
        handler=_handle_search_file_contents,
        author="8LUKALEA8",
    )

    registry.register(
        name="search_channel_messages",
        description=(
            "Search recent live chat messages in readable Discord channels via the Discord API. "
            "Use this when details, deadlines, or comments about a file might have been posted in chat messages rather than inside a document."
        ),
        parameters=SEARCH_CHANNEL_MESSAGES_SCHEMA,
        handler=_handle_search_channel_messages,
        author="8LUKALEA8",
    )
