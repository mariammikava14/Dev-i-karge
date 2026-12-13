import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"

INITIAL_DOCUMENTS = [
    "In Python, a decorator is a function that modifies the behavior of another function.",
    "The exam will be held on June 25 at 10:00 AM in Building 2.",
    "To run a Discord bot, you need the discord.py library and a bot token.",
]


class DocumentStore:
    def __init__(self) -> None:
        self.model: SentenceTransformer | None = None
        self.documents: list[str] = []
        self.embeddings: torch.Tensor | None = None

    def load(self) -> None:
        self.model = SentenceTransformer(MODEL_NAME)
        self.set_documents(INITIAL_DOCUMENTS, replace=True)

    def _require_model(self) -> SentenceTransformer:
        if self.model is None:
            raise RuntimeError("Model is not loaded yet.")
        return self.model

    def set_documents(self, texts: list[str], replace: bool = False) -> int:
        model = self._require_model()
        if replace:
            self.documents = []
            self.embeddings = None

        cleaned = [t.strip() for t in texts if t.strip()]
        if not cleaned:
            return len(self.documents)

        new_embeddings = model.encode(
            [f"passage: {doc}" for doc in cleaned],
            convert_to_tensor=True,
        )
        self.documents.extend(cleaned)
        self.embeddings = (
            new_embeddings
            if self.embeddings is None
            else torch.cat([self.embeddings, new_embeddings], dim=0)
        )
        return len(self.documents)

    def search(self, query: str, top_k: int) -> tuple[list[dict], float]:
        model = self._require_model()
        if not self.documents or self.embeddings is None:
            return [], 0.0

        start = perf_counter()
        query_embedding = model.encode(f"query: {query}", convert_to_tensor=True)
        similarities = model.similarity(query_embedding, self.embeddings)[0].tolist()
        elapsed_ms = (perf_counter() - start) * 1000

        ranked = sorted(
            zip(self.documents, similarities),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]

        return (
            [{"document": doc, "score": round(score, 4)} for doc, score in ranked],
            round(elapsed_ms, 2),
        )

    def embed(
        self, texts: list[str], prefix: Literal["query", "passage"] | None
    ) -> tuple[list[list[float]], float]:
        model = self._require_model()
        inputs = [f"{prefix}: {text}" for text in texts] if prefix else texts

        start = perf_counter()
        vectors = model.encode(inputs, convert_to_tensor=True).tolist()
        elapsed_ms = (perf_counter() - start) * 1000
        return vectors, round(elapsed_ms, 2)


store = DocumentStore()
ml_executor = ThreadPoolExecutor(max_workers=1)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(ml_executor, store.load)
    try:
        yield
    finally:
        ml_executor.shutdown(wait=False)


app = FastAPI(title="Embedding Search Test API", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["When is the exam?"])
    top_k: int = Field(default=3, ge=1, le=50)


class DocumentsRequest(BaseModel):
    documents: list[str]
    replace: bool = False


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    prefix: Literal["query", "passage"] | None = None


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "documents_count": len(store.documents),
    }


@app.get("/documents")
async def list_documents():
    return {"documents": store.documents}


@app.post("/documents")
async def add_documents(payload: DocumentsRequest):
    loop = asyncio.get_running_loop()
    count = await loop.run_in_executor(
        ml_executor, store.set_documents, payload.documents, payload.replace
    )
    return {"documents_count": count}


@app.post("/search")
async def search(payload: SearchRequest):
    loop = asyncio.get_running_loop()
    results, elapsed_ms = await loop.run_in_executor(
        ml_executor, store.search, payload.query, payload.top_k
    )
    return {
        "query": payload.query,
        "elapsed_ms": elapsed_ms,
        "results": results,
    }


@app.post("/embed")
async def embed(payload: EmbedRequest):
    if not any(t.strip() for t in payload.texts):
        raise HTTPException(status_code=400, detail="texts cannot be empty")
    loop = asyncio.get_running_loop()
    vectors, elapsed_ms = await loop.run_in_executor(
        ml_executor, store.embed, payload.texts, payload.prefix
    )
    return {
        "dimensions": len(vectors[0]) if vectors else 0,
        "elapsed_ms": elapsed_ms,
        "embeddings": vectors,
    }


if __name__ == "__main__":
    uvicorn.run("api:app", host="127.0.0.1", port=8080)

