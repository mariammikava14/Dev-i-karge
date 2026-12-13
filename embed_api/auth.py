import secrets

from fastapi import Header, HTTPException

try:
    from .config import settings
except ImportError:
    from config import settings


async def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if not settings.api_key:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

