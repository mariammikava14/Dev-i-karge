from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import timezone
from typing import Any, Sequence

import discord

try:
    from ..db.database import Database
    from .embedder import EmbedClient
    from .vector_store import VectorStore
except ImportError:
    from db.database import Database
    from services.embedder import EmbedClient
    from services.vector_store import VectorStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _clean_channel_filter(name: str) -> str:
    return name.strip().lstrip("#").lower()


def _clean_author_filter(name: str) -> str:
    return name.strip().lstrip("@").lower()


@dataclass(frozen=True)
class SearchContext:
    """Per-request context carrying guild scope and the asking user's channel permissions."""

    guild_id: int
    user_id: int
    user_name: str
    current_channel_id: int
    allowed_channel_ids: tuple[int, ...]
    guild: Any = None


@dataclass(frozen=True)
class RetrievedChunk:
    attachment_id: int
    filename: str
    file_ext: str | None
    channel_id: int
    channel_name: str | None
    author_id: int
    author_name: str | None
    message_id: int
    jump_url: str
    chunk_index: int
    page_number: int | None
    score: float
    content: str
    created_at: str

    def to_tool_dict(self) -> dict[str, Any]:
        return {
            "attachment_id": self.attachment_id,
            "filename": self.filename,
            "file_ext": self.file_ext,
            "channel_name": self.channel_name or "unknown",
            "author_name": self.author_name or "unknown",
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "score": round(self.score, 4),
            "content": self.content,
            "created_at": self.created_at,
            "jump_url": self.jump_url,
        }

    def to_source_dict(self) -> dict[str, Any]:
        return {
            "attachment_id": self.attachment_id,
            "filename": self.filename,
            "channel_name": self.channel_name or "unknown",
            "author_name": self.author_name or "unknown",
            "page_number": self.page_number,
            "jump_url": self.jump_url,
        }


@dataclass(frozen=True)
class ChannelMessageHit:
    message_id: int
    channel_id: int
    channel_name: str
    author_id: int
    author_name: str
    content: str
    attachments: tuple[str, ...]
    created_at: str
    jump_url: str

    def to_tool_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "channel_name": self.channel_name,
            "author_name": self.author_name,
            "content": self.content[:600],
            "attachments": list(self.attachments),
            "created_at": self.created_at,
            "jump_url": self.jump_url,
        }

    def to_source_dict(self) -> dict[str, Any]:
        label = f"#{self.channel_name} message"
        if self.attachments:
            label = f"{self.attachments[0]} (in #{self.channel_name})"
        return {
            "attachment_id": None,
            "filename": label,
            "channel_name": self.channel_name,
            "author_name": self.author_name,
            "page_number": None,
            "jump_url": self.jump_url,
        }


class RAGRetriever:
    """Permission-aware retrieval layer combining Qdrant semantic search, SQLite metadata, and live Discord history."""

    def __init__(
        self,
        db: Database,
        embedder: EmbedClient,
        vector_store: VectorStore,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.vector_store = vector_store

    async def search_chunks(
        self,
        ctx: SearchContext,
        query: str,
        *,
        channel_id: int | None = None,
        channel_name: str | None = None,
        author_id: int | None = None,
        author_name: str | None = None,
        file_ext: str | None = None,
        limit: int = 6,
        score_threshold: float | None = 0.25,
    ) -> list[RetrievedChunk]:
        cleaned_query = query.strip()
        if not cleaned_query:
            return []
        if not ctx.allowed_channel_ids:
            return []

        allowed_set = set(ctx.allowed_channel_ids)
        target_channel_ids: list[int] | None = None

        if channel_id is not None:
            if channel_id not in allowed_set:
                return []
            target_channel_ids = [channel_id]
        elif channel_name:
            resolved_channels = await self.db.resolve_channel_ids(
                ctx.guild_id,
                channel_name,
                allowed_channel_ids=ctx.allowed_channel_ids,
            )
            if not resolved_channels:
                return []
            target_channel_ids = resolved_channels

        target_author_ids: list[int] | None = None
        if author_id is not None:
            target_author_ids = [author_id]
        elif author_name:
            resolved_authors = await self.db.resolve_author_ids(
                ctx.guild_id,
                author_name,
                allowed_channel_ids=target_channel_ids or ctx.allowed_channel_ids,
            )
            if not resolved_authors:
                return []
            target_author_ids = resolved_authors

        query_vector = await self.embedder.embed_query(cleaned_query)

        hits = await self.vector_store.search(
            query_vector,
            guild_id=ctx.guild_id,
            allowed_channel_ids=ctx.allowed_channel_ids,
            channel_ids=target_channel_ids,
            author_ids=target_author_ids,
            file_ext=file_ext,
            limit=limit,
            score_threshold=score_threshold,
        )
        if not hits:
            return []

        records = await self.db.get_files_by_attachment_ids([h.attachment_id for h in hits])

        results: list[RetrievedChunk] = []
        for hit in hits:
            record = records.get(hit.attachment_id)
            if record is not None:
                # Re-verify permissions and live status against SQLite source of truth
                if record.guild_id != ctx.guild_id or record.channel_id not in allowed_set:
                    continue
                if record.status != "indexed":
                    continue
                jump_url = record.jump_url
                filename = record.filename
                channel_label = record.channel_name or hit.channel_name
                author_label = record.author_name or hit.author_name
                created_at = record.created_at
                ext = record.file_ext or hit.file_ext
            else:
                if hit.channel_id not in allowed_set:
                    continue
                jump_url = f"https://discord.com/channels/{hit.guild_id}/{hit.channel_id}/{hit.message_id}"
                filename = hit.filename
                channel_label = hit.channel_name
                author_label = hit.author_name
                created_at = hit.created_at
                ext = hit.file_ext

            results.append(
                RetrievedChunk(
                    attachment_id=hit.attachment_id,
                    filename=filename,
                    file_ext=ext,
                    channel_id=hit.channel_id,
                    channel_name=channel_label,
                    author_id=hit.author_id,
                    author_name=author_label,
                    message_id=hit.message_id,
                    jump_url=jump_url,
                    chunk_index=hit.chunk_index,
                    page_number=hit.page_number,
                    score=hit.score,
                    content=hit.content,
                    created_at=created_at,
                )
            )
        return results

    def _select_live_channels(
        self,
        ctx: SearchContext,
        channel_name: str | None,
    ) -> list[Any]:
        guild = ctx.guild
        if guild is None or not ctx.allowed_channel_ids:
            return []

        allowed_set = set(ctx.allowed_channel_ids)
        candidates: list[Any] = []
        seen: set[int] = set()

        for collection_attr in ("text_channels", "threads"):
            for ch in getattr(guild, collection_attr, ()) or ():
                ch_id = getattr(ch, "id", None)
                if ch_id is None or ch_id in seen or ch_id not in allowed_set:
                    continue
                me = getattr(guild, "me", None)
                if me is not None and hasattr(ch, "permissions_for"):
                    perms = ch.permissions_for(me)
                    if not (perms.view_channel and perms.read_message_history):
                        continue
                seen.add(ch_id)
                candidates.append(ch)

        if channel_name:
            needle = _clean_channel_filter(channel_name)
            candidates = [
                ch for ch in candidates if needle in str(getattr(ch, "name", "")).lower()
            ]
        else:
            # Prioritize current channel first, then cap how many channels are scanned live
            candidates.sort(key=lambda ch: (0 if ch.id == ctx.current_channel_id else 1, str(getattr(ch, "name", ""))))
            candidates = candidates[:5]

        return candidates

    @staticmethod
    def _matches_query(text: str, attachments: Sequence[str], query: str | None) -> bool:
        if not query:
            return True
        haystack = f"{text} {' '.join(attachments)}".lower()
        needle = query.strip().lower()
        if not needle:
            return True
        if needle in haystack:
            return True
        tokens = [tok for tok in _TOKEN_RE.findall(needle) if len(tok) >= 2]
        if not tokens:
            return False
        matched = sum(1 for tok in tokens if tok in haystack)
        return matched >= max(1, (len(tokens) + 1) // 2)

    async def search_channel_messages(
        self,
        ctx: SearchContext,
        *,
        query: str | None = None,
        channel_name: str | None = None,
        author_name: str | None = None,
        limit: int = 10,
        scan_limit: int = 120,
    ) -> list[ChannelMessageHit]:
        if ctx.guild is None:
            raise RuntimeError("Live Discord guild context is unavailable for message search.")

        channels = self._select_live_channels(ctx, channel_name)
        if not channels:
            return []

        clamped_limit = max(1, min(int(limit), 20))
        clamped_scan = max(20, min(int(scan_limit), 200))
        per_channel_scan = max(20, clamped_scan // len(channels))
        author_needle = _clean_author_filter(author_name) if author_name else None

        hits: list[ChannelMessageHit] = []
        for ch in channels:
            ch_name = str(getattr(ch, "name", "unknown"))
            try:
                async for msg in ch.history(limit=per_channel_scan):
                    author_obj = getattr(msg, "author", None)
                    if author_obj is None or getattr(author_obj, "bot", False):
                        continue

                    display = str(
                        getattr(author_obj, "display_name", None)
                        or getattr(author_obj, "name", "unknown")
                    )
                    username = str(getattr(author_obj, "name", display))
                    if author_needle and (
                        author_needle not in display.lower()
                        and author_needle not in username.lower()
                    ):
                        continue

                    content = (getattr(msg, "content", "") or "").strip()
                    att_names = tuple(
                        str(getattr(att, "filename", ""))
                        for att in (getattr(msg, "attachments", ()) or ())
                    )
                    if not content and not att_names:
                        continue

                    if not self._matches_query(content, att_names, query):
                        continue

                    created = getattr(msg, "created_at", None)
                    if created is not None:
                        if created.tzinfo is None:
                            created = created.replace(tzinfo=timezone.utc)
                        created_iso = created.astimezone(timezone.utc).isoformat()
                    else:
                        created_iso = ""

                    jump_url = getattr(msg, "jump_url", None) or (
                        f"https://discord.com/channels/{ctx.guild_id}/{ch.id}/{msg.id}"
                    )

                    hits.append(
                        ChannelMessageHit(
                            message_id=int(msg.id),
                            channel_id=int(ch.id),
                            channel_name=ch_name,
                            author_id=int(getattr(author_obj, "id", 0)),
                            author_name=display,
                            content=content,
                            attachments=att_names,
                            created_at=created_iso,
                            jump_url=str(jump_url),
                        )
                    )
            except discord.Forbidden:
                logger.debug("Missing read permission in channel %s during live search.", ch.id)
                continue
            except discord.HTTPException as exc:
                logger.warning("Discord HTTP error scanning channel %s: %s", ch.id, exc)
                continue

        hits.sort(key=lambda item: (item.created_at, item.message_id), reverse=True)
        return hits[:clamped_limit]
