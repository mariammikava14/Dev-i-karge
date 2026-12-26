from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Literal, Sequence

import httpx

logger = logging.getLogger(__name__)

PrefixType = Literal["query", "passage"]
_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})


class EmbedAPIError(RuntimeError):
    """Raised when the remote embedding API is unreachable or returns an error."""


@dataclass(frozen=True)
class EmbedHealth:
    status: str
    model: str
    device: str
    dimensions: int
    fp16: bool
    auth_enabled: bool
    gpu: str | None = None
    cpu_threads: int | None = None


class EmbedClient:
    """Async HTTP client for the remote SentenceTransformer embed_api service."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        *,
        batch_size: int = 64,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_backoff: float = 0.5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.batch_size = max(1, min(int(batch_size), 128))
        self.timeout = max(5.0, float(timeout))
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff = max(0.0, float(retry_backoff))
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self.dimensions: int | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("EmbedClient is not started. Call start() first.")
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    async def start(self) -> None:
        if self._client is not None:
            return
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._headers(),
            timeout=httpx.Timeout(self.timeout, connect=10.0),
            transport=self._transport,
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _request_with_retry(
        self,
        method: str,
        path: str,
        *,
        json_body: dict | None = None,
    ) -> httpx.Response:
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = await self.client.request(method, path, json=json_body)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = self.retry_backoff * (2 ** (attempt - 1))
                    logger.warning(
                        "Embed API %s %s failed (attempt %d/%d): %s; retrying in %.1fs",
                        method,
                        path,
                        attempt,
                        self.max_retries,
                        exc,
                        delay,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                raise EmbedAPIError(
                    f"Embedding API ({self.base_url}) is unreachable after {self.max_retries} attempts: {exc}"
                ) from exc

            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                delay = self.retry_backoff * (2 ** (attempt - 1))
                logger.warning(
                    "Embed API returned HTTP %d (attempt %d/%d); retrying in %.1fs",
                    response.status_code,
                    attempt,
                    self.max_retries,
                    delay,
                )
                if delay > 0:
                    await asyncio.sleep(delay)
                continue

            if response.status_code == 401:
                raise EmbedAPIError("Embedding API authentication failed (check EMBED_API_KEY).")
            if response.status_code >= 400:
                detail = response.text[:300]
                raise EmbedAPIError(f"Embedding API returned HTTP {response.status_code}: {detail}")

            return response

        raise EmbedAPIError(f"Embedding API request failed: {last_exc}")

    async def health(self) -> EmbedHealth:
        response = await self._request_with_retry("GET", "/health")
        data = response.json()
        health = EmbedHealth(
            status=str(data.get("status", "unknown")),
            model=str(data.get("model", "")),
            device=str(data.get("device", "")),
            dimensions=int(data.get("dimensions", 0)),
            fp16=bool(data.get("fp16", False)),
            auth_enabled=bool(data.get("auth_enabled", False)),
            gpu=data.get("gpu"),
            cpu_threads=data.get("cpu_threads"),
        )
        if health.dimensions > 0:
            self.dimensions = health.dimensions
        return health

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        prefix: PrefixType | None = None,
        normalize: bool = True,
    ) -> list[list[float]]:
        if not texts:
            return []

        cleaned = [t.strip() for t in texts]
        if any(not t for t in cleaned):
            raise ValueError("Cannot embed empty or whitespace-only text.")

        all_vectors: list[list[float]] = []
        for start in range(0, len(cleaned), self.batch_size):
            batch = cleaned[start : start + self.batch_size]
            payload = {
                "texts": batch,
                "prefix": prefix,
                "normalize": normalize,
            }
            response = await self._request_with_retry("POST", "/embed", json_body=payload)
            body = response.json()
            vectors = body.get("embeddings")
            if not isinstance(vectors, list) or len(vectors) != len(batch):
                raise EmbedAPIError(
                    f"Embedding API returned unexpected count: expected {len(batch)}, got {len(vectors) if isinstance(vectors, list) else type(vectors).__name__}"
                )
            dims = int(body.get("dimensions") or (len(vectors[0]) if vectors else 0))
            if dims > 0:
                self.dimensions = dims
            all_vectors.extend(vectors)

        return all_vectors

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.embed_texts(texts, prefix="passage", normalize=True)

    async def embed_query(self, query: str) -> list[float]:
        vectors = await self.embed_texts([query], prefix="query", normalize=True)
        return vectors[0]
