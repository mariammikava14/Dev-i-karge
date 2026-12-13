import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, HTTPException

try:
    from .auth import verify_api_key
    from .config import settings
    from .schemas import EmbedRequest, EmbedResponse, HealthResponse
    from .service import EmbeddingService
except ImportError:
    from auth import verify_api_key
    from config import settings
    from schemas import EmbedRequest, EmbedResponse, HealthResponse
    from service import EmbeddingService

logger = logging.getLogger("embed_api")
service = EmbeddingService(settings)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not settings.api_key:
        logger.warning("EMBED_API_KEY is not set; /embed is running without authentication.")
    await service.start()
    try:
        yield
    finally:
        service.stop()


app = FastAPI(title="Embedding Model API", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse, response_model_exclude_none=True)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if service.is_ready else "loading",
        model=settings.model_name,
        device=service.device,
        dimensions=service.dimensions,
        fp16=service.fp16_active,
        auth_enabled=bool(settings.api_key),
        gpu=service.gpu_name,
        cpu_threads=service.cpu_threads,
    )


@app.post("/embed", response_model=EmbedResponse, dependencies=[Depends(verify_api_key)])
async def embed(payload: EmbedRequest) -> EmbedResponse:
    if not service.is_ready:
        raise HTTPException(status_code=503, detail="Embedding model is still loading")

    vectors, elapsed_ms = await service.embed_async(
        payload.texts,
        payload.prefix,
        payload.normalize,
    )
    return EmbedResponse(
        model=settings.model_name,
        dimensions=len(vectors[0]) if vectors else service.dimensions,
        count=len(vectors),
        elapsed_ms=elapsed_ms,
        embeddings=vectors,
    )


if __name__ == "__main__":
    uvicorn.run(app, host=settings.host, port=settings.port)
