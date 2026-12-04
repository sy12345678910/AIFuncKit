from __future__ import annotations

from typing import List, Optional

import numpy as np

from aifunckit._internal.log_config import logger
from aifunckit._internal.memory.repository.repository import SQLiteRepository
from aifunckit._internal.memory.search_engine import VectorSearchEngine
from aifunckit._internal.schemas.memory_schemas import ActiveVectors, MemoryRecord, RecordData

VALID_LAYERS: tuple[str, str] = ("decomposition", "extraction")
DEDUP_SIMILARITY_THRESHOLD: float = 0.96


class AIRAGMemoryManager:
    """SQLite-backed memory cache for decomposition and extraction embeddings."""

    def __init__(self, db_path: str = "aie_runtime.db") -> None:
        self.repository = SQLiteRepository(db_path=db_path)
        self.search_engine = VectorSearchEngine()

    async def initialize(self) -> None:
        try:
            await self.repository.init_db()
            records: List[ActiveVectors] = await self.repository.load_all_active_vectors()
            for layer_name in VALID_LAYERS:
                layer_records = [r for r in records if r.layer == layer_name]
                if layer_records:
                    self.search_engine.load_initial_cache(
                        layer=layer_name,
                        ids=[r.id for r in layer_records],
                        vectors=[r.vector for r in layer_records],
                        capabilities_hashes=[r.capabilities_hash for r in layer_records],
                        hit_counts=[r.hit_count for r in layer_records],
                    )
            logger.info("RAG memory initialized with %d record(s)", len(records))
        except Exception as exc:
            logger.error("Failed to initialize RAG memory: %s", exc, exc_info=True)
            raise

    async def init_and_load_cache(self) -> None:
        try:
            await self.initialize()
            logger.info("RAG memory cache loaded")
        except Exception as exc:
            logger.error("Failed to load RAG memory cache: %s", exc, exc_info=True)
            raise

    async def add_record(self, record_data: RecordData) -> None:
        try:
            existing = self.search_engine.find_best_match_with_score(
                layer=record_data.layer,
                query_raw_vector=record_data.raw_vector,
                threshold=DEDUP_SIMILARITY_THRESHOLD,
                capabilities_hash=record_data.capabilities_hash,
            )
            if existing is not None:
                existing_id, score = existing
                await self.increment_hit(existing_id, layer=record_data.layer)
                logger.info(
                    "Deduplicated RAG record on layer '%s' (existing_id=%d, score=%.4f)",
                    record_data.layer,
                    existing_id,
                    score,
                )
                return

            inserted_id = await self.repository.add_record(record_data=record_data)
            self.search_engine.add_vector_to_cache(
                layer=record_data.layer,
                record_id=inserted_id,
                raw_vector=record_data.raw_vector,
                capabilities_hash=record_data.capabilities_hash,
                hit_count=record_data.hit_count,
            )
            logger.info("RAG record %d added to layer '%s'", inserted_id, record_data.layer)
        except Exception as exc:
            logger.error("Failed to add RAG record to layer '%s': %s", record_data.layer, exc, exc_info=True)
            raise

    async def search_with_score(
        self,
        layer: str,
        current_task_embedding: np.ndarray,
        capabilities_hash: Optional[str] = None,
        threshold: float = 0.4,
    ) -> Optional[tuple[MemoryRecord, float]]:
        try:
            match = self.search_engine.find_best_match_with_score(
                layer=layer,
                query_raw_vector=current_task_embedding,
                threshold=threshold,
                capabilities_hash=capabilities_hash,
            )
            if match is None:
                logger.info("No relevant RAG example found for layer '%s'", layer)
                return None

            target_id, score = match
            example = await self.repository.get_record_by_id(target_id)
            if example is None:
                return None

            logger.info("Relevant RAG example found for layer '%s' (score=%.4f)", layer, score)
            return example, score
        except Exception as exc:
            logger.error("Failed to search RAG examples on layer '%s': %s", layer, exc, exc_info=True)
            raise

    async def search_relevant_example(
        self,
        layer: str,
        current_task_embedding: np.ndarray,
        capabilities_hash: Optional[str] = None,
    ) -> Optional[MemoryRecord]:
        result = await self.search_with_score(
            layer=layer,
            current_task_embedding=current_task_embedding,
            capabilities_hash=capabilities_hash,
        )
        return result[0] if result is not None else None

    async def increment_hit(self, record_id: int, layer: Optional[str] = None) -> None:
        await self.repository.increment_hit(record_id)
        if layer is not None:
            self.search_engine.increment_hit_in_cache(layer, record_id)
        else:
            for layer_name in VALID_LAYERS:
                self.search_engine.increment_hit_in_cache(layer_name, record_id)

    async def penalize_record(self, record_id: int) -> None:
        await self.repository.penalize_record(record_id)

    async def close(self) -> None:
        try:
            await self.repository.close()
            logger.info("RAG memory closed")
        except Exception as exc:
            logger.error("Failed to close RAG memory: %s", exc, exc_info=True)
            raise


AIRAGMemory = AIRAGMemoryManager
