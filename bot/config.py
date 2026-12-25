import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BOT_DIR = Path(__file__).resolve().parent
ROOT_DIR = BOT_DIR.parent

# bot/.env takes priority; falls back to root .env if present
load_dotenv(BOT_DIR / ".env", override=False)
load_dotenv(ROOT_DIR / ".env", override=False)


def _env_int(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    raw = os.getenv(name, "").strip()
    value = int(raw) if raw else default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    raw = os.getenv(name, "").strip()
    value = float(raw) if raw else default
    if minimum is not None:
        value = max(minimum, value)
    return value


def _env_optional_int(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else None


@dataclass(frozen=True)
class Settings:
    discord_token: str
    command_prefix: str
    sync_guild_id: int | None
    embed_api_url: str
    embed_api_key: str
    embed_batch_size: int
    embed_timeout: float
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str
    sqlite_path: Path
    deepseek_api_key: str
    deepseek_base_url: str
    deepseek_model: str
    deepseek_temperature: float
    agent_max_steps: int
    max_file_size_mb: float
    chunk_size: int
    chunk_overlap: int
    ingestion_workers: int
    default_search_limit: int


def load_settings() -> Settings:
    default_db = BOT_DIR / "data" / "bot.db"
    chunk_size = _env_int("CHUNK_SIZE", 900, minimum=200)
    chunk_overlap = _env_int("CHUNK_OVERLAP", 150, minimum=0, maximum=chunk_size // 2)
    return Settings(
        discord_token=os.getenv("DISCORD_TOKEN", "").strip(),
        command_prefix=os.getenv("BOT_PREFIX", "!"),
        sync_guild_id=_env_optional_int("DISCORD_GUILD_ID"),
        embed_api_url=os.getenv("EMBED_API_URL", "http://127.0.0.1:8080").rstrip("/"),
        embed_api_key=os.getenv("EMBED_API_KEY", "").strip(),
        embed_batch_size=_env_int("EMBED_BATCH_SIZE", 64, minimum=1, maximum=128),
        embed_timeout=_env_float("EMBED_TIMEOUT", 60.0, minimum=5.0),
        qdrant_url=os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/"),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", "").strip(),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "discord_file_chunks"),
        sqlite_path=Path(os.getenv("SQLITE_PATH", str(default_db))),
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/"),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip(),
        deepseek_temperature=_env_float("DEEPSEEK_TEMPERATURE", 0.2, minimum=0.0),
        agent_max_steps=_env_int("AGENT_MAX_STEPS", 6, minimum=1, maximum=12),
        max_file_size_mb=_env_float("MAX_FILE_SIZE_MB", 20.0, minimum=1.0),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        ingestion_workers=_env_int("INGESTION_WORKERS", 2, minimum=1, maximum=8),
        default_search_limit=_env_int("DEFAULT_SEARCH_LIMIT", 6, minimum=1, maximum=20),
    )


settings = load_settings()
