import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BOT_DIR = Path(__file__).resolve().parent
ROOT_DIR = BOT_DIR.parent

# bot/.env takes priority; falls back to root .env if present
load_dotenv(BOT_DIR / ".env", override=False)
load_dotenv(ROOT_DIR / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    discord_token: str
    command_prefix: str
    embed_api_url: str
    embed_api_key: str
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str
    sqlite_path: Path


def load_settings() -> Settings:
    default_db = BOT_DIR / "data" / "bot.db"
    return Settings(
        discord_token=os.getenv("DISCORD_TOKEN", "").strip(),
        command_prefix=os.getenv("BOT_PREFIX", "!"),
        embed_api_url=os.getenv("EMBED_API_URL", "http://127.0.0.1:8080").rstrip("/"),
        embed_api_key=os.getenv("EMBED_API_KEY", "").strip(),
        qdrant_url=os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/"),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", "").strip(),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "discord_file_chunks"),
        sqlite_path=Path(os.getenv("SQLITE_PATH", str(default_db))),
    )


settings = load_settings()

