from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any, Sequence

from qdrant_client import AsyncQdrantClient, models

logger = logging.getLogger(__name__)

_POINT_NAMESPACE = uuid.UUID("c7f196e6-5c02-4a83-94a3-7024112dc9ab")

_PAYLOAD_INDEXES: tuple[tuple[str, models.PayloadSchemaType], ...] = (
    ("guild_id", models.PayloadSchemaType.INTEGER),
    ("channel_id", models.PayloadSchemaType.INTEGER),
    ("author_id", models.PayloadSchemaType.INTEGER),
    ("attachment_id", models.PayloadSchemaType.INTEGER),
    ("message_id", models.PayloadSchemaType.INTEGER),
    ("file_ext", models.PayloadSchemaType.KEYWORD),
)


class VectorStoreError(RuntimeError):
    """Raised when Qdrant operations fail or the server is unreachable."""


def make_point_id(attachment_id: int, chunk_index: int) -> str:
    """Return a deterministic UUIDv5 point ID for idempotent chunk upserts."""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{attachment_id}:{chunk_index}"))


@dataclass(frozen=True)
class ChunkPayload:
    point_id: str
    vector: list[float]
    attachment_id: int
    guild_id: int
    channel_id: int
    channel_name: str | None
    message_id: int
    author_id: int
    author_name: str | None
    filename: str
    file_ext: str | None
    chunk_index: int
    page_number: int | None
    content: str
    created_at: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "attachment_id": self.attachment_id,
            "guild_id": self.guild_id,
            "channel_id": self.channel_id,
            "channel_name": self.channel_name or "",
            "message_id": self.message_id,
            "author_id": self.author_id,
            "author_name": self.author_name or "",
            "filename": self.filename,
            "file_ext": (self.file_ext or "").lower(),
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "content": self.content,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class VectorHit:
    point_id: str
    score: float
    attachment_id: int
    guild_id: int
    channel_id: int
    channel_name: str | None
    message_id: int
    author_id: int
    author_name: str | None
    filename: str
    file_ext: str | None
    chunk_index: int
    page_number: int | None
    content: str
    created_at: str


class VectorStore:
    """Async Qdrant wrapper for storing and querying Discord file chunk embeddings."""

    def __init__(
        self,
        url: str,
        collection_name: str,
        api_key: str = "",
        *,
        timeout: float = 30.0,
        client: AsyncQdrantClient | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.collection_name = collection_name
        self.api_key = api_key
        self.timeout = timeout
        self._client = client
        self._owns_client = client is None
        self._collection_ready = False
        self._vector_size: int | None = None

    @property
    def client(self) -> AsyncQdrantClient:
        if self._client is None:
            raise RuntimeError("VectorStore is not connected. Call connect() first.")
        return self._client

    async def connect(self) -> None:
        if self._client is not None:
            return
        if self.url == ":memory:":
            self._client = AsyncQdrantClient(location=":memory:")
        else:
            self._client = AsyncQdrantClient(
                url=self.url,
                api_key=self.api_key or None,
                timeout=self.timeout,
            )
        self._owns_client = True

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.close()
            self._client = None
        self._collection_ready = False

    async def ensure_collection(self, vector_size: int) -> None:
        if vector_size <= 0:
            raise ValueError("vector_size must be a positive integer.")
        if self._collection_ready and self._vector_size == vector_size:
            return

        try:
            exists = await self.client.collection_exists(self.collection_name)
            if not exists:
                await self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
                logger.info(
                    "Created Qdrant collection '%s' (dim=%d, distance=COSINE)",
                    self.collection_name,
                    vector_size,
                )
            else:
                info = await self.client.get_collection(self.collection_name)
                vectors_cfg = info.config.params.vectors
                existing_size = getattr(vectors_cfg, "size", None)
                if existing_size is not None and int(existing_size) != vector_size:
                    raise VectorStoreError(
                        f"Qdrant collection '{self.collection_name}' has dimension {existing_size}, "
                        f"but embedding model returned dimension {vector_size}."
                    )

            await self._ensure_payload_indexes()
            self._vector_size = vector_size
            self._collection_ready = True
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize Qdrant collection: {exc}") from exc

    async def _ensure_payload_indexes(self) -> None:
        # In-memory Qdrant does not require payload indexes and skips some index ops
        if self.url == ":memory:":
            return
        for field_name, field_schema in _PAYLOAD_INDEXES:
            try:
                await self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=field_schema,
                )
            except Exception as exc:
                logger.debug("Payload index '%s' setup note: %s", field_name, exc)

    async def upsert_chunks(
        self,
        chunks: Sequence[ChunkPayload],
        *,
        batch_size: int = 100,
    ) -> int:
        if not chunks:
            return 0

        await self.ensure_collection(len(chunks[0].vector))

        points = [
            models.PointStruct(
                id=chunk.point_id,
                vector=chunk.vector,
                payload=chunk.to_payload(),
            )
            for chunk in chunks
        ]

        try:
            for start in range(0, len(points), batch_size):
                batch = points[start : start + batch_size]
                await self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch,
                    wait=True,
                )
            return len(points)
        except Exception as exc:
            raise VectorStoreError(f"Failed to upsert chunks into Qdrant: {exc}") from exc

    async def delete_by_attachment_ids(self, attachment_ids: Sequence[int]) -> None:
        unique_ids = list(dict.fromkeys(int(x) for x in attachment_ids))
        if not unique_ids:
            return
        try:
            if not await self.client.collection_exists(self.collection_name):
                return
            selector = models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="attachment_id",
                            match=models.MatchAny(any=unique_ids),
                        )
                    ]
                )
            )
            await self.client.delete(
                collection_name=self.collection_name,
                points_selector=selector,
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to delete attachment vectors from Qdrant: {exc}") from exc

    async def delete_by_message_ids(self, message_ids: Sequence[int]) -> None:
        unique_ids = list(dict.fromkeys(int(x) for x in message_ids))
        if not unique_ids:
            return
        try:
            if not await self.client.collection_exists(self.collection_name):
                return
            selector = models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="message_id",
                            match=models.MatchAny(any=unique_ids),
                        )
                    ]
                )
            )
            await self.client.delete(
                collection_name=self.collection_name,
                points_selector=selector,
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to delete message vectors from Qdrant: {exc}") from exc

    async def search(
        self,
        query_vector: list[float],
        *,
        guild_id: int,
        allowed_channel_ids: Sequence[int] | None = None,
        channel_ids: Sequence[int] | None = None,
        author_ids: Sequence[int] | None = None,
        file_ext: str | None = None,
        limit: int = 6,
        score_threshold: float | None = None,
    ) -> list[VectorHit]:
        if allowed_channel_ids is not None and len(allowed_channel_ids) == 0:
            return []
        if channel_ids is not None and len(channel_ids) == 0:
            return []
        if author_ids is not None and len(author_ids) == 0:
            return []

        effective_channels: list[int] | None = None
        if allowed_channel_ids is not None and channel_ids is not None:
            allowed_set = set(allowed_channel_ids)
            effective_channels = [cid for cid in channel_ids if cid in allowed_set]
            if not effective_channels:
                return []
        elif allowed_channel_ids is not None:
            effective_channels = list(dict.fromkeys(allowed_channel_ids))
        elif channel_ids is not None:
            effective_channels = list(dict.fromkeys(channel_ids))

        must_conditions: list[models.Condition] = [
            models.FieldCondition(
                key="guild_id",
                match=models.MatchValue(value=int(guild_id)),
            )
        ]

        if effective_channels is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="channel_id",
                    match=models.MatchAny(any=[int(c) for c in effective_channels]),
                )
            )

        if author_ids is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="author_id",
                    match=models.MatchAny(any=[int(a) for a in dict.fromkeys(author_ids)]),
                )
            )

        if file_ext:
            cleaned_ext = file_ext.strip().lstrip(".").lower()
            if cleaned_ext:
                must_conditions.append(
                    models.FieldCondition(
                        key="file_ext",
                        match=models.MatchValue(value=cleaned_ext),
                    )
                )

        query_filter = models.Filter(must=must_conditions)
        clamped_limit = max(1, min(int(limit), 30))

        try:
            if not await self.client.collection_exists(self.collection_name):
                return []
            response = await self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=clamped_limit,
                with_payload=True,
                score_threshold=score_threshold,
            )
        except Exception as exc:
            raise VectorStoreError(f"Qdrant semantic search failed: {exc}") from exc

        hits: list[VectorHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                VectorHit(
                    point_id=str(point.id),
                    score=float(point.score),
                    attachment_id=int(payload.get("attachment_id", 0)),
                    guild_id=int(payload.get("guild_id", guild_id)),
                    channel_id=int(payload.get("channel_id", 0)),
                    channel_name=payload.get("channel_name") or None,
                    message_id=int(payload.get("message_id", 0)),
                    author_id=int(payload.get("author_id", 0)),
                    author_name=payload.get("author_name") or None,
                    filename=str(payload.get("filename", "")),
                    file_ext=payload.get("file_ext") or None,
                    chunk_index=int(payload.get("chunk_index", 0)),
                    page_number=payload.get("page_number"),
                    content=str(payload.get("content", "")),
                    created_at=str(payload.get("created_at", "")),
                )
            )
        return hits
