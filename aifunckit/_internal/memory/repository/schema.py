from __future__ import annotations

import sqlite3
import aiosqlite

from aifunckit._internal.log_config import logger


class SQLiteSchemaManager:
    """Initialize SQLite connection, pragmas, tables, and schema migrations."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    async def initialize(self) -> aiosqlite.Connection:
        try:
            conn = await aiosqlite.connect(self.db_path)
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode = WAL;")
            await conn.execute("PRAGMA synchronous = NORMAL;")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    layer TEXT NOT NULL,
                    user_prompt TEXT NOT NULL,
                    context_snapshot TEXT NOT NULL,
                    extracted_json TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    is_archived INTEGER DEFAULT 0,
                    capabilities_hash TEXT DEFAULT '',
                    hit_count INTEGER DEFAULT 1,
                    confidence INTEGER DEFAULT 3,
                    is_active INTEGER DEFAULT 1
                )
                """
            )
            await self._apply_migrations(conn)
            await conn.commit()
            logger.info("SQLite memory store initialized at '%s'", self.db_path)
            return conn
        except aiosqlite.Error as exc:
            logger.error("Failed to initialize SQLite memory store: %s", exc, exc_info=True)
            raise

    async def _apply_migrations(self, conn: aiosqlite.Connection) -> None:
        migrations = (
            "ALTER TABLE memory_history ADD COLUMN capabilities_hash TEXT DEFAULT ''",
            "ALTER TABLE memory_history ADD COLUMN hit_count INTEGER DEFAULT 1",
            "ALTER TABLE memory_history ADD COLUMN confidence INTEGER DEFAULT 3",
            "ALTER TABLE memory_history ADD COLUMN is_active INTEGER DEFAULT 1",
        )
        for ddl in migrations:
            try:
                await conn.execute(ddl)
            except (sqlite3.OperationalError, aiosqlite.OperationalError):
                pass
