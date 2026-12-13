from typing import Literal

from pydantic import BaseModel, Field, field_validator

try:
    from .config import settings
except ImportError:
    from config import settings

PrefixType = Literal["query", "passage"]


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=settings.max_texts)
    prefix: PrefixType | None = Field(
        default=None ,
        description='Use "passage" for document chunks and "query" for search queries with E5 models.',
    )
    normalize: bool = Field(
        default=True,
        description="L2-normalize vectors (recommended for cosine similarity / Qdrant).",
    )

    @field_validator("texts")
    @classmethod
    def validate_non_empty_texts(cls, texts: list[str]) -> list[str]:
        if any(not text.strip() for text in texts):
            raise ValueError("texts must not contain empty or whitespace-only strings")
        return texts


class EmbedResponse(BaseModel):
    model: str
    dimensions: int
    count: int
    elapsed_ms: float
    embeddings: list[list[float]]


class HealthResponse(BaseModel):
    status: Literal["ok", "loading"]
    model: str
    device: str
    dimensions: int
    fp16: bool
    auth_enabled: bool
    gpu: str | None = None
    cpu_threads: int | None = None

