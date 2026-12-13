import asyncio
import logging
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal

import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

# Load embed_api/.env if present (without overriding existing OS env vars)
load_dotenv(Path(__file__).with_name(".env"))

logger = logging.getLogger("embed_api")

MODEL_NAME = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
REQUESTED_DEVICE = os.getenv("EMBED_DEVICE", "auto").lower()
USE_FP16 = os.getenv("EMBED_FP16", "false").lower() in ("1", "true", "yes")
CPU_THREADS = int(os.getenv("EMBED_CPU_THREADS", "4"))
BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))
MAX_TEXTS = int(os.getenv("EMBED_MAX_TEXTS", "128"))
API_KEY = os.getenv("EMBED_API_KEY", "").strip()
HOST = os.getenv("EMBED_HOST", "127.0.0.1")
PORT = int(os.getenv("EMBED_PORT", "8080"))


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


class EmbeddingService:
    def __init__(self) -> None:
        self.model: SentenceTransformer | None = None
        self.device: str = select_device(REQUESTED_DEVICE)
        self.dimensions: int = 0
        self.fp16_active: bool = False
        self.gpu_name: str | None = None

    def load(self) -> None:
        if self.device == "cpu" and CPU_THREADS > 0:
            cpu_count = os.cpu_count() or 1
            torch.set_num_threads(min(CPU_THREADS, cpu_count))

        if self.device.startswith("cuda") and torch.cuda.is_available():
            self.gpu_name = torch.cuda.get_device_name(0)

        model = SentenceTransformer(MODEL_NAME, device=self.device)
        if USE_FP16 and self.device in ("cuda", "mps"):
            model.half()
            self.fp16_active = True

        self.model = model
        get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        self.dimensions = int(get_dim() or 0)

        if self.device.startswith("cuda") and torch.cuda.is_available():
            model.encode("query: warmup", show_progress_bar=False)
            sync_device(self.device)

    def embed(
        self,
        texts: list[str],
        prefix: Literal["query", "passage"] | None,
        normalize: bool,
    ) -> tuple[list[list[float]], float]:
        if self.model is None:
            raise RuntimeError("Embedding model is not loaded.")

        inputs = [f"{prefix}: {t}" for t in texts] if prefix else texts

        sync_device(self.device)
        start = perf_counter()
        vectors = self.model.encode(
            inputs,
            batch_size=BATCH_SIZE,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        sync_device(self.device)
        elapsed_ms = (perf_counter() - start) * 1000

        return vectors.tolist(), round(elapsed_ms, 2)


service = EmbeddingService()
ml_executor = ThreadPoolExecutor(max_workers=1)


async def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if not API_KEY:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not API_KEY:
        logger.warning("EMBED_API_KEY is not set; /embed is running without authentication.")
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(ml_executor, service.load)
    try:
        yield
    finally:
        ml_executor.shutdown(wait=False)


app = FastAPI(title="Embedding Model API", lifespan=lifespan)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_TEXTS)
    prefix: Literal["query", "passage"] | None = Field(
        default=None,
        description='Use "passage" for document chunks and "query" for search queries with E5 models.',
    )
    normalize: bool = Field(
        default=True,
        description="L2-normalize vectors (recommended for cosine similarity / Qdrant).",
    )


class EmbedResponse(BaseModel):
    model: str
    dimensions: int
    count: int
    elapsed_ms: float
    embeddings: list[list[float]]


@app.get("/health")
async def health():
    info = {
        "status": "ok" if service.model is not None else "loading",
        "model": MODEL_NAME,
        "device": service.device,
        "dimensions": service.dimensions,
        "fp16": service.fp16_active,
        "auth_enabled": bool(API_KEY),
    }
    if service.gpu_name:
        info["gpu"] = service.gpu_name
    elif service.device == "cpu":
        info["cpu_threads"] = torch.get_num_threads()
    return info


@app.post("/embed", response_model=EmbedResponse, dependencies=[Depends(verify_api_key)])
async def embed(payload: EmbedRequest):
    if any(not t.strip() for t in payload.texts):
        raise HTTPException(status_code=400, detail="texts must not contain empty strings")

    loop = asyncio.get_running_loop()
    vectors, elapsed_ms = await loop.run_in_executor(
        ml_executor,
        service.embed,
        payload.texts,
        payload.prefix,
        payload.normalize,
    )
    return EmbedResponse(
        model=MODEL_NAME,
        dimensions=len(vectors[0]) if vectors else service.dimensions,
        count=len(vectors),
        elapsed_ms=elapsed_ms,
        embeddings=vectors,
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host=HOST, port=PORT)
