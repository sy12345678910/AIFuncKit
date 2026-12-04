from __future__ import annotations

from typing import Optional

import aiosqlite

from aifunckit._internal.log_config import logger
from aifunckit._internal.memory.repository.schema import SQLiteSchemaManager
from aifunckit._internal.memory.repository.serialise import RecordSerializer
from aifunckit._internal.schemas.memory_schemas import ActiveVectors, MemoryRecord, RecordData
from aifunckit.exceptions.db_exceptions import DBArchiveError
from aifunckit.exceptions.vector_exceptions import FetchVectorError

VALID_LAYERS: tuple[str, str] = ("decomposition", "extraction")


class BaseRepository:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path


class SQLiteRepository(BaseRepository):
    """Pure SQLite CRUD and lifecycle repository for RAG memory records."""

    def __init__(self, db_path: str) -> None:
        super().__init__(db_path)
        self.db: Optional[aiosqlite.Connection] = None
        self.schema_manager = SQLiteSchemaManager(db_path=db_path)
        self.serializer = RecordSerializer()

    def _conn(self) -> aiosqlite.Connection:
        if self.db is None:
            raise RuntimeError("Database not initialized. Call init_db() first.")
        return self.db

    async def init_db(self) -> None:
        if self.db is None:
            self.db = await self.schema_manager.initialize()

    async def load_all_active_vectors(self) -> list[ActiveVectors]:
        conn = self._conn()
        try:
            async with conn.execute(
                """
                SELECT id, layer, embedding, capabilities_hash, hit_count
                FROM memory_history
                WHERE is_archived = 0 AND is_active = 1 AND confidence > 0
                """
            ) as cursor:
                rows = await cursor.fetchall()
                return [self.serializer.to_active_vector(row) for row in rows]
        except aiosqlite.Error as exc:
            logger.error("Failed to fetch vectors from SQLite: %s", exc, exc_info=True)
            raise FetchVectorError("Vectors aren't fetched from SQLite database") from exc

    async def add_record(self, record_data: RecordData) -> int:
        if record_data.layer not in VALID_LAYERS:
            raise ValueError("Invalid layer name. Choose 'decomposition' or 'extraction'.")

        conn = self._conn()
        try:
            params = self.serializer.to_insert_params(record_data)
            async with conn.execute(
                """
                INSERT INTO memory_history
                (layer, user_prompt, context_snapshot, extracted_json, embedding,
                 capabilities_hash, hit_count, confidence, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            ) as cursor:
                inserted_id = int(cursor.lastrowid)
            await conn.commit()
            logger.info("Stored RAG record id=%s on layer='%s'", inserted_id, record_data.layer)
            return inserted_id
        except (aiosqlite.Error, TypeError, ValueError) as exc:
            logger.error(
                "Failed to persist memory record on layer '%s': %s",
                record_data.layer,
                exc,
                exc_info=True,
            )
            raise

    async def get_record_by_id(self, record_id: int) -> Optional[MemoryRecord]:
        conn = self._conn()
        try:
            async with conn.execute(
                """
                SELECT id, user_prompt, context_snapshot, extracted_json, capabilities_hash, hit_count
                FROM memory_history
                WHERE id = ? AND is_archived = 0 AND is_active = 1 AND confidence > 0
                """,
                (record_id,),
            ) as cursor:
                row = await cursor.fetchone()
                return self.serializer.to_memory_record(row) if row else None
        except (aiosqlite.Error, TypeError, ValueError) as exc:
            logger.error("Failed to fetch RAG record id=%s: %s", record_id, exc, exc_info=True)
            return None

    async def increment_hit(self, record_id: int) -> None:
        conn = self._conn()
        try:
            await conn.execute(
                "UPDATE memory_history SET hit_count = hit_count + 1 WHERE id = ?",
                (record_id,),
            )
            await conn.commit()
            logger.debug("Incremented hit_count for RAG record id=%s", record_id)
        except aiosqlite.Error as exc:
            logger.error(
                "Failed to increment hit_count for record id=%s: %s",
                record_id,
                exc,
                exc_info=True,
            )
            raise

    async def penalize_record(self, record_id: int) -> bool:
        """Decrease confidence by 1. Return True if the record remains active, False if deactivated."""
        conn = self._conn()
        try:
            await conn.execute(
                """
                UPDATE memory_history
                SET confidence = confidence - 1,
                    is_active = CASE WHEN confidence - 1 <= 0 THEN 0 ELSE is_active END
                WHERE id = ?
                """,
                (record_id,),
            )
            await conn.commit()

            async with conn.execute(
                "SELECT is_active FROM memory_history WHERE id = ?",
                (record_id,),
            ) as cursor:
                row = await cursor.fetchone()
                still_active = bool(row[0]) if row else False

            logger.warning(
                "Penalized RAG record id=%s (still_active=%s)", record_id, still_active
            )
            return still_active
        except aiosqlite.Error as exc:
            logger.error("Failed to penalize record id=%s: %s", record_id, exc, exc_info=True)
            raise

    async def archive_old_records(self, days_limit: int = 365) -> None:
        conn = self._conn()
        modifier = f"-{days_limit} days"
        try:
            await conn.execute(
                "UPDATE memory_history SET is_archived = 1 WHERE timestamp < datetime('now', ?)",
                (modifier,),
            )
            await conn.commit()
            logger.info("Archived memory records older than %s days", days_limit)
        except aiosqlite.Error as exc:
            logger.error("Failed to archive old records: %s", exc, exc_info=True)
            raise DBArchiveError("Archiving is failed") from exc

    async def close(self) -> None:
        if self.db is not None:
            await self.db.close()
            self.db = None
            logger.info("SQLite connection closed safely.")
