from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import aiosqlite

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_channel_name(name: str) -> str:
    return name.strip().lstrip("#").lower()


def _clean_author_name(name: str) -> str:
    return name.strip().lstrip("@").lower()


def _clean_ext(ext: str) -> str:
    return ext.strip().lstrip(".").lower()


@dataclass(frozen=True)
class FileRecord:
    attachment_id: int
    guild_id: int
    channel_id: int
    channel_name: str | None
    message_id: int
    author_id: int
    author_name: str | None
    filename: str
    file_ext: str | None
    content_type: str | None
    file_size: int | None
    message_content: str | None
    status: str
    error_message: str | None
    created_at: str
    indexed_at: str | None = None

    @property
    def jump_url(self) -> str:
        return f"https://discord.com/channels/{self.guild_id}/{self.channel_id}/{self.message_id}"

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "attachment_id": self.attachment_id,
            "filename": self.filename,
            "file_ext": self.file_ext,
            "file_size": self.file_size,
            "channel_id": self.channel_id,
            "channel_name": self.channel_name,
            "author_id": self.author_id,
            "author_name": self.author_name,
            "message_content": (self.message_content or "")[:200],
            "created_at": self.created_at,
            "jump_url": self.jump_url,
        }


@dataclass(frozen=True)
class ChunkRecord:
    point_id: str
    attachment_id: int
    chunk_index: int
    page_number: int | None
    content: str


@dataclass(frozen=True)
class FileStats:
    total_files: int
    indexed_files: int
    pending_files: int
    failed_files: int
    unsupported_files: int
    total_chunks: int
    by_extension: dict[str, int]
    top_channels: list[dict[str, Any]]
    top_authors: list[dict[str, Any]]
    latest_created_at: str | None


class Database:
    """Async SQLite repository for Discord file metadata, text chunks, and sync checkpoints."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected. Call connect() first.")
        return self._conn

    async def connect(self) -> None:
        if self._conn is not None:
            return
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = await aiosqlite.connect(str(self.db_path))
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA foreign_keys = ON;")
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute("PRAGMA busy_timeout = 5000;")

        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        await conn.executescript(schema_sql)
        await conn.commit()
        self._conn = conn

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @staticmethod
    def _row_to_file(row: aiosqlite.Row) -> FileRecord:
        return FileRecord(
            attachment_id=row["attachment_id"],
            guild_id=row["guild_id"],
            channel_id=row["channel_id"],
            channel_name=row["channel_name"],
            message_id=row["message_id"],
            author_id=row["author_id"],
            author_name=row["author_name"],
            filename=row["filename"],
            file_ext=row["file_ext"],
            content_type=row["content_type"],
            file_size=row["file_size"],
            message_content=row["message_content"],
            status=row["status"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            indexed_at=row["indexed_at"],
        )

    @staticmethod
    def _row_to_chunk(row: aiosqlite.Row) -> ChunkRecord:
        return ChunkRecord(
            point_id=row["point_id"],
            attachment_id=row["attachment_id"],
            chunk_index=row["chunk_index"],
            page_number=row["page_number"],
            content=row["content"],
        )

    async def upsert_file(self, record: FileRecord) -> None:
        sql = """
        INSERT INTO files (
            attachment_id, guild_id, channel_id, channel_name, message_id,
            author_id, author_name, filename, file_ext, content_type,
            file_size, message_content, status, error_message, created_at, indexed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(attachment_id) DO UPDATE SET
            channel_name = excluded.channel_name,
            author_name = excluded.author_name,
            filename = excluded.filename,
            file_ext = excluded.file_ext,
            content_type = excluded.content_type,
            file_size = excluded.file_size,
            message_content = excluded.message_content,
            status = excluded.status,
            error_message = excluded.error_message,
            indexed_at = excluded.indexed_at
        """
        async with self._write_lock:
            await self.conn.execute(
                sql,
                (
                    record.attachment_id,
                    record.guild_id,
                    record.channel_id,
                    record.channel_name,
                    record.message_id,
                    record.author_id,
                    record.author_name,
                    record.filename,
                    record.file_ext,
                    record.content_type,
                    record.file_size,
                    record.message_content,
                    record.status,
                    record.error_message,
                    record.created_at,
                    record.indexed_at,
                ),
            )
            await self.conn.commit()

    async def mark_file_indexed(
        self,
        attachment_id: int,
        chunks: Sequence[ChunkRecord],
    ) -> None:
        now = utc_now_iso()
        async with self._write_lock:
            await self.conn.execute(
                "DELETE FROM file_chunks WHERE attachment_id = ?",
                (attachment_id,),
            )
            if chunks:
                await self.conn.executemany(
                    """
                    INSERT INTO file_chunks (point_id, attachment_id, chunk_index, page_number, content)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (c.point_id, c.attachment_id, c.chunk_index, c.page_number, c.content)
                        for c in chunks
                    ],
                )
            await self.conn.execute(
                """
                UPDATE files
                SET status = 'indexed', error_message = NULL, indexed_at = ?
                WHERE attachment_id = ?
                """,
                (now, attachment_id),
            )
            await self.conn.commit()

    async def mark_file_status(
        self,
        attachment_id: int,
        status: str,
        error_message: str | None = None,
    ) -> None:
        async with self._write_lock:
            await self.conn.execute(
                """
                UPDATE files
                SET status = ?, error_message = ?
                WHERE attachment_id = ?
                """,
                (status, error_message, attachment_id),
            )
            await self.conn.commit()

    async def get_file(self, attachment_id: int) -> FileRecord | None:
        async with self.conn.execute(
            "SELECT * FROM files WHERE attachment_id = ?",
            (attachment_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return self._row_to_file(row) if row is not None else None

    async def get_files_by_attachment_ids(
        self,
        attachment_ids: Sequence[int],
    ) -> dict[int, FileRecord]:
        unique_ids = list(dict.fromkeys(attachment_ids))
        if not unique_ids:
            return {}
        placeholders = ",".join("?" for _ in unique_ids)
        async with self.conn.execute(
            f"SELECT * FROM files WHERE attachment_id IN ({placeholders})",
            unique_ids,
        ) as cursor:
            rows = await cursor.fetchall()
        return {row["attachment_id"]: self._row_to_file(row) for row in rows}

    async def is_file_indexed(self, attachment_id: int) -> bool:
        async with self.conn.execute(
            "SELECT status FROM files WHERE attachment_id = ?",
            (attachment_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return row is not None and row["status"] == "indexed"

    async def delete_files_by_message_ids(self, message_ids: Sequence[int]) -> list[int]:
        unique_ids = list(dict.fromkeys(message_ids))
        if not unique_ids:
            return []
        placeholders = ",".join("?" for _ in unique_ids)
        async with self._write_lock:
            async with self.conn.execute(
                f"SELECT attachment_id FROM files WHERE message_id IN ({placeholders})",
                unique_ids,
            ) as cursor:
                rows = await cursor.fetchall()
            attachment_ids = [int(row["attachment_id"]) for row in rows]
            if attachment_ids:
                await self.conn.execute(
                    f"DELETE FROM files WHERE message_id IN ({placeholders})",
                    unique_ids,
                )
                await self.conn.commit()
        return attachment_ids

    async def list_files(
        self,
        guild_id: int,
        allowed_channel_ids: Sequence[int] | None = None,
        *,
        channel_id: int | None = None,
        channel_name: str | None = None,
        author_id: int | None = None,
        author_name: str | None = None,
        file_ext: str | None = None,
        filename_contains: str | None = None,
        status: str | None = "indexed",
        limit: int = 15,
    ) -> list[FileRecord]:
        if allowed_channel_ids is not None and len(allowed_channel_ids) == 0:
            return []

        clamped_limit = max(1, min(int(limit), 50))
        clauses = ["guild_id = ?"]
        params: list[Any] = [guild_id]

        if allowed_channel_ids is not None:
            placeholders = ",".join("?" for _ in allowed_channel_ids)
            clauses.append(f"channel_id IN ({placeholders})")
            params.extend(allowed_channel_ids)

        if status is not None:
            clauses.append("status = ?")
            params.append(status)

        if channel_id is not None:
            clauses.append("channel_id = ?")
            params.append(channel_id)
        elif channel_name:
            cleaned = _clean_channel_name(channel_name)
            if cleaned:
                clauses.append("LOWER(COALESCE(channel_name, '')) LIKE ?")
                params.append(f"%{cleaned}%")

        if author_id is not None:
            clauses.append("author_id = ?")
            params.append(author_id)
        elif author_name:
            cleaned = _clean_author_name(author_name)
            if cleaned:
                clauses.append("LOWER(COALESCE(author_name, '')) LIKE ?")
                params.append(f"%{cleaned}%")

        if file_ext:
            cleaned_ext = _clean_ext(file_ext)
            if cleaned_ext:
                clauses.append("LOWER(COALESCE(file_ext, '')) = ?")
                params.append(cleaned_ext)

        if filename_contains:
            cleaned_name = filename_contains.strip().lower()
            if cleaned_name:
                clauses.append("LOWER(filename) LIKE ?")
                params.append(f"%{cleaned_name}%")

        where_sql = " AND ".join(clauses)
        query = f"""
            SELECT * FROM files
            WHERE {where_sql}
            ORDER BY created_at DESC, attachment_id DESC
            LIMIT ?
        """
        params.append(clamped_limit)

        async with self.conn.execute(query, params) as cursor:
            rows = await cursor.fetchall()
        return [self._row_to_file(row) for row in rows]

    async def resolve_channel_ids(
        self,
        guild_id: int,
        channel_name: str,
        allowed_channel_ids: Sequence[int] | None = None,
    ) -> list[int]:
        if allowed_channel_ids is not None and len(allowed_channel_ids) == 0:
            return []
        cleaned = _clean_channel_name(channel_name)
        if not cleaned:
            return []

        clauses = ["guild_id = ?", "LOWER(COALESCE(channel_name, '')) LIKE ?"]
        params: list[Any] = [guild_id, f"%{cleaned}%"]
        if allowed_channel_ids is not None:
            placeholders = ",".join("?" for _ in allowed_channel_ids)
            clauses.append(f"channel_id IN ({placeholders})")
            params.extend(allowed_channel_ids)

        sql = f"SELECT DISTINCT channel_id FROM files WHERE {' AND '.join(clauses)}"
        async with self.conn.execute(sql, params) as cursor:
            rows = await cursor.fetchall()
        return [int(row["channel_id"]) for row in rows]

    async def resolve_author_ids(
        self,
        guild_id: int,
        author_name: str,
        allowed_channel_ids: Sequence[int] | None = None,
    ) -> list[int]:
        if allowed_channel_ids is not None and len(allowed_channel_ids) == 0:
            return []
        cleaned = _clean_author_name(author_name)
        if not cleaned:
            return []

        clauses = ["guild_id = ?", "LOWER(COALESCE(author_name, '')) LIKE ?"]
        params: list[Any] = [guild_id, f"%{cleaned}%"]
        if allowed_channel_ids is not None:
            placeholders = ",".join("?" for _ in allowed_channel_ids)
            clauses.append(f"channel_id IN ({placeholders})")
            params.extend(allowed_channel_ids)

        sql = f"SELECT DISTINCT author_id FROM files WHERE {' AND '.join(clauses)}"
        async with self.conn.execute(sql, params) as cursor:
            rows = await cursor.fetchall()
        return [int(row["author_id"]) for row in rows]

    async def get_chunk_window(
        self,
        attachment_id: int,
        *,
        chunk_index: int | None = None,
        page_number: int | None = None,
        window: int = 1,
        max_chunks: int = 8,
    ) -> list[ChunkRecord]:
        clamped_window = max(0, min(int(window), 5))
        clamped_max = max(1, min(int(max_chunks), 20))

        if page_number is not None:
            async with self.conn.execute(
                """
                SELECT * FROM file_chunks
                WHERE attachment_id = ? AND page_number = ?
                ORDER BY chunk_index ASC
                LIMIT ?
                """,
                (attachment_id, int(page_number), clamped_max),
            ) as cursor:
                rows = await cursor.fetchall()
            return [self._row_to_chunk(row) for row in rows]

        if chunk_index is not None:
            start_idx = max(0, int(chunk_index) - clamped_window)
            end_idx = int(chunk_index) + clamped_window
            async with self.conn.execute(
                """
                SELECT * FROM file_chunks
                WHERE attachment_id = ? AND chunk_index BETWEEN ? AND ?
                ORDER BY chunk_index ASC
                LIMIT ?
                """,
                (attachment_id, start_idx, end_idx, clamped_max),
            ) as cursor:
                rows = await cursor.fetchall()
            return [self._row_to_chunk(row) for row in rows]

        async with self.conn.execute(
            """
            SELECT * FROM file_chunks
            WHERE attachment_id = ?
            ORDER BY chunk_index ASC
            LIMIT ?
            """,
            (attachment_id, clamped_max),
        ) as cursor:
            rows = await cursor.fetchall()
        return [self._row_to_chunk(row) for row in rows]

    async def get_chunk_count(self, attachment_id: int) -> int:
        async with self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM file_chunks WHERE attachment_id = ?",
            (attachment_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return int(row["cnt"]) if row is not None else 0

    async def get_stats(
        self,
        guild_id: int,
        allowed_channel_ids: Sequence[int] | None = None,
        *,
        channel_id: int | None = None,
        channel_name: str | None = None,
    ) -> FileStats:
        if allowed_channel_ids is not None and len(allowed_channel_ids) == 0:
            return FileStats(
                total_files=0,
                indexed_files=0,
                pending_files=0,
                failed_files=0,
                unsupported_files=0,
                total_chunks=0,
                by_extension={},
                top_channels=[],
                top_authors=[],
                latest_created_at=None,
            )

        clauses = ["f.guild_id = ?"]
        params: list[Any] = [guild_id]
        if allowed_channel_ids is not None:
            placeholders = ",".join("?" for _ in allowed_channel_ids)
            clauses.append(f"f.channel_id IN ({placeholders})")
            params.extend(allowed_channel_ids)
        if channel_id is not None:
            clauses.append("f.channel_id = ?")
            params.append(channel_id)
        elif channel_name:
            cleaned = _clean_channel_name(channel_name)
            if cleaned:
                clauses.append("LOWER(COALESCE(f.channel_name, '')) LIKE ?")
                params.append(f"%{cleaned}%")

        where_sql = " AND ".join(clauses)

        async with self.conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_files,
                SUM(CASE WHEN f.status = 'indexed' THEN 1 ELSE 0 END) AS indexed_files,
                SUM(CASE WHEN f.status = 'pending' THEN 1 ELSE 0 END) AS pending_files,
                SUM(CASE WHEN f.status = 'failed' THEN 1 ELSE 0 END) AS failed_files,
                SUM(CASE WHEN f.status = 'unsupported' THEN 1 ELSE 0 END) AS unsupported_files,
                MAX(f.created_at) AS latest_created_at
            FROM files f
            WHERE {where_sql}
            """,
            params,
        ) as cursor:
            summary = await cursor.fetchone()

        async with self.conn.execute(
            f"""
            SELECT COUNT(c.point_id) AS total_chunks
            FROM file_chunks c
            JOIN files f ON f.attachment_id = c.attachment_id
            WHERE {where_sql}
            """,
            params,
        ) as cursor:
            chunk_row = await cursor.fetchone()

        async with self.conn.execute(
            f"""
            SELECT COALESCE(LOWER(f.file_ext), 'unknown') AS ext, COUNT(*) AS cnt
            FROM files f
            WHERE {where_sql} AND f.status = 'indexed'
            GROUP BY ext
            ORDER BY cnt DESC
            """,
            params,
        ) as cursor:
            ext_rows = await cursor.fetchall()

        async with self.conn.execute(
            f"""
            SELECT f.channel_id, COALESCE(f.channel_name, 'unknown') AS channel_name, COUNT(*) AS cnt
            FROM files f
            WHERE {where_sql} AND f.status = 'indexed'
            GROUP BY f.channel_id, channel_name
            ORDER BY cnt DESC
            LIMIT 5
            """,
            params,
        ) as cursor:
            channel_rows = await cursor.fetchall()

        async with self.conn.execute(
            f"""
            SELECT f.author_id, COALESCE(f.author_name, 'unknown') AS author_name, COUNT(*) AS cnt
            FROM files f
            WHERE {where_sql} AND f.status = 'indexed'
            GROUP BY f.author_id, author_name
            ORDER BY cnt DESC
            LIMIT 5
            """,
            params,
        ) as cursor:
            author_rows = await cursor.fetchall()

        return FileStats(
            total_files=int(summary["total_files"] or 0),
            indexed_files=int(summary["indexed_files"] or 0),
            pending_files=int(summary["pending_files"] or 0),
            failed_files=int(summary["failed_files"] or 0),
            unsupported_files=int(summary["unsupported_files"] or 0),
            total_chunks=int(chunk_row["total_chunks"] or 0),
            by_extension={row["ext"]: int(row["cnt"]) for row in ext_rows},
            top_channels=[
                {
                    "channel_id": int(row["channel_id"]),
                    "channel_name": row["channel_name"],
                    "count": int(row["cnt"]),
                }
                for row in channel_rows
            ],
            top_authors=[
                {
                    "author_id": int(row["author_id"]),
                    "author_name": row["author_name"],
                    "count": int(row["cnt"]),
                }
                for row in author_rows
            ],
            latest_created_at=summary["latest_created_at"],
        )

    async def get_channel_sync(self, channel_id: int) -> int | None:
        async with self.conn.execute(
            "SELECT last_message_id FROM channel_sync WHERE channel_id = ?",
            (channel_id,),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None or row["last_message_id"] is None:
            return None
        return int(row["last_message_id"])

    async def update_channel_sync(
        self,
        channel_id: int,
        guild_id: int,
        last_message_id: int,
    ) -> None:
        now = utc_now_iso()
        async with self._write_lock:
            await self.conn.execute(
                """
                INSERT INTO channel_sync (channel_id, guild_id, last_message_id, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(channel_id) DO UPDATE SET
                    last_message_id = CASE
                        WHEN channel_sync.last_message_id IS NULL THEN excluded.last_message_id
                        WHEN excluded.last_message_id > channel_sync.last_message_id THEN excluded.last_message_id
                        ELSE channel_sync.last_message_id
                    END,
                    updated_at = excluded.updated_at
                """,
                (channel_id, guild_id, last_message_id, now),
            )
            await self.conn.commit()
