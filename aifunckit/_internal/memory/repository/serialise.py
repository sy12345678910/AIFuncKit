from __future__ import annotations

import json
from typing import Any

import aiosqlite

from aifunckit._internal.schemas.memory_schemas import ActiveVectors, MemoryRecord, RecordData


class RecordSerializer:
    """Serialize DTOs to SQLite parameters and deserialize DB rows back to models."""

    def to_insert_params(self, record_data: RecordData) -> tuple[Any, ...]:
        blob: bytes = record_data.raw_vector.tobytes()
        json_str: str = json.dumps(record_data.args, ensure_ascii=False, default=str)
        context_str: str = json.dumps(record_data.context_dict, ensure_ascii=False, default=str)
        return (
            record_data.layer,
            record_data.user_prompt,
            context_str,
            json_str,
            blob,
            record_data.capabilities_hash,
            1,
            3,
            1,
        )

    def to_active_vector(self, row: aiosqlite.Row) -> ActiveVectors:
        return ActiveVectors.model_validate(dict(row))

    def to_memory_record(self, row: aiosqlite.Row) -> MemoryRecord:
        snapshot: Any = self._safe_json_loads(row[2])
        extracted: Any = self._safe_json_loads(row[3])
        return MemoryRecord(
            id=int(row[0]),
            user_prompt=str(row[1]),
            context_snapshot=snapshot,
            extracted_json=extracted,
            capabilities_hash=str(row[4] or ""),
            hit_count=int(row[5] if row[5] is not None else 1),
        )

    def _safe_json_loads(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
