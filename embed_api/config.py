import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    model_name: str
    device: str
    use_fp16: bool
    cpu_threads: int
    batch_size: int
    max_texts: int
    api_key: str
    host: str
    port: int


def load_settings() -> Settings:
    return Settings(
        model_name=os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small"),
        device=os.getenv("EMBED_DEVICE", "auto").strip().lower(),
        use_fp16=_env_bool("EMBED_FP16", default=False),
        cpu_threads=max(0, int(os.getenv("EMBED_CPU_THREADS", "4"))),
        batch_size=max(1, int(os.getenv("EMBED_BATCH_SIZE", "32"))),
        max_texts=max(1, int(os.getenv("EMBED_MAX_TEXTS", "128"))),
        api_key=os.getenv("EMBED_API_KEY", "").strip(),
        host=os.getenv("EMBED_HOST", "127.0.0.1"),
        port=int(os.getenv("EMBED_PORT", "8080")),
    )


settings = load_settings()

