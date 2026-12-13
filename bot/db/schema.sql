CREATE TABLE IF NOT EXISTS files (
    attachment_id   INTEGER PRIMARY KEY,
    guild_id        INTEGER NOT NULL,
    channel_id      INTEGER NOT NULL,
    channel_name    TEXT,
    message_id      INTEGER NOT NULL,
    author_id       INTEGER NOT NULL,
    author_name     TEXT,
    filename        TEXT NOT NULL,
    file_ext        TEXT,
    content_type    TEXT,
    file_size       INTEGER,
    message_content TEXT,
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'indexed', 'unsupported', 'failed')),
    error_message   TEXT,
    created_at      TEXT NOT NULL,
    indexed_at      TEXT
);

CREATE TABLE IF NOT EXISTS file_chunks (
    point_id        TEXT PRIMARY KEY,
    attachment_id   INTEGER NOT NULL,
    chunk_index     INTEGER NOT NULL,
    page_number     INTEGER,
    content         TEXT NOT NULL,
    UNIQUE (attachment_id, chunk_index),
    FOREIGN KEY (attachment_id) REFERENCES files(attachment_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS channel_sync (
    channel_id      INTEGER PRIMARY KEY,
    guild_id        INTEGER NOT NULL,
    last_message_id INTEGER,
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_files_guild_channel ON files (guild_id, channel_id);
CREATE INDEX IF NOT EXISTS idx_files_message       ON files (message_id);
CREATE INDEX IF NOT EXISTS idx_files_guild_author  ON files (guild_id, author_id);
CREATE INDEX IF NOT EXISTS idx_files_guild_ext     ON files (guild_id, file_ext);
CREATE INDEX IF NOT EXISTS idx_chunks_attachment   ON file_chunks (attachment_id);

