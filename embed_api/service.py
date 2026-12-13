import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch
from sentence_transformers import SentenceTransformer

try:
    from .config import Settings
    from .schemas import PrefixType
except ImportError:
    from config import Settings
    from schemas import PrefixType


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
    """Loads SentenceTransformer once and runs inference on a single worker thread."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device: str = select_device(settings.device)
        self.model: SentenceTransformer | None = None
        self.dimensions: int = 0
        self.fp16_active: bool = False
        self.gpu_name: str | None = None
        self._executor: ThreadPoolExecutor | None = None

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    @property
    def cpu_threads(self) -> int | None:
        return torch.get_num_threads() if self.device == "cpu" else None

    def _load_sync(self) -> None:
        if self.device == "cpu" and self.settings.cpu_threads > 0:
            cpu_count = os.cpu_count() or 1
            torch.set_num_threads(min(self.settings.cpu_threads, cpu_count))

        if self.device.startswith("cuda") and torch.cuda.is_available():
            self.gpu_name = torch.cuda.get_device_name(0)

        model = SentenceTransformer(self.settings.model_name, device=self.device)
        if self.settings.use_fp16 and self.device in ("cuda", "mps"):
            model.half()
            self.fp16_active = True

        get_dim = (
            getattr(model, "get_embedding_dimension", None)
            or model.get_sentence_embedding_dimension
        )
        self.dimensions = int(get_dim() or 0)
        self.model = model

        if self.device.startswith("cuda") and torch.cuda.is_available():
            model.encode("query: warmup", show_progress_bar=False)
            sync_device(self.device)

    def _embed_sync(
        self,
        texts: list[str],
        prefix: PrefixType | None,
        normalize: bool,
    ) -> tuple[list[list[float]], float]:
        if self.model is None:
            raise RuntimeError("Embedding model is not loaded.")

        inputs = [f"{prefix}: {text}" for text in texts] if prefix else texts

        sync_device(self.device)
        start = perf_counter()
        vectors = self.model.encode(
            inputs,
            batch_size=self.settings.batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        sync_device(self.device)
        elapsed_ms = (perf_counter() - start) * 1000

        return vectors.tolist(), round(elapsed_ms, 2)

    async def start(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._load_sync)

    def stop(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    async def embed_async(
        self,
        texts: list[str],
        prefix: PrefixType | None,
        normalize: bool,
    ) -> tuple[list[list[float]], float]:
        if self._executor is None or self.model is None:
            raise RuntimeError("Embedding service is not started.")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            self._embed_sync,
            texts,
            prefix,
            normalize,
        )

