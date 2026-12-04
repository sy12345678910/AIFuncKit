from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from aifunckit._internal.log_config import logger
from aifunckit._internal.memory.vector_engine.vector_matching import match
from aifunckit._internal.memory.vector_engine.vector_index import LayerVectorIndex

class VectorSearchEngine:
    """Facade coordinating per-layer vector indexes and similarity matching."""

    def __init__(self) -> None:
        self._layers: dict[str, LayerVectorIndex] = {
            "decomposition": LayerVectorIndex(),
            "extraction": LayerVectorIndex(),
        }

    def _get_layer(self, layer: str) -> LayerVectorIndex:
        if layer not in self._layers:
            self._layers[layer] = LayerVectorIndex()
        return self._layers[layer]

    def load_initial_cache(
        self,
        ids: list[int],
        layer: str,
        vectors: list[NDArray[np.float32]],
        capabilities_hashes: Optional[list[str]] = None,
        hit_counts: Optional[list[int]] = None,
    ) -> None:
        self._get_layer(layer).load(ids, vectors, capabilities_hashes, hit_counts)
        logger.debug("Loaded %d vectors into search cache for layer '%s'", len(ids), layer)

    def add_vector_to_cache(
        self,
        layer: str,
        record_id: int,
        raw_vector: NDArray[np.float32],
        capabilities_hash: str = "",
        hit_count: int = 1,
    ) -> None:
        self._get_layer(layer).add(record_id, raw_vector, capabilities_hash, hit_count)

    def increment_hit_in_cache(self, layer: str, record_id: int) -> None:
        self._get_layer(layer).increment_hit(record_id)

    def remove_from_cache(self, layer: str, record_id: int) -> None:
        self._get_layer(layer).remove(record_id)

    def clear(self) -> None:
        for index in self._layers.values():
            index.clear()

    def find_best_match_with_score(
        self,
        layer: str,
        query_raw_vector: NDArray[np.float32],
        threshold: float = 0.4,
        capabilities_hash: Optional[str] = None,
    ) -> Optional[tuple[int, float]]:
        try:
            index = self._get_layer(layer)
            return match(
                state=index.state,
                query_raw_vector=query_raw_vector,
                threshold=threshold,
                capabilities_hash=capabilities_hash,
            )
        except Exception as exc:
            logger.error("Vector search failed on layer '%s': %s", layer, exc, exc_info=True)
            return None

    def find_best_match_id(
        self,
        layer: str,
        query_raw_vector: NDArray[np.float32],
        threshold: float = 0.4,
        capabilities_hash: Optional[str] = None,
    ) -> Optional[int]:
        match = self.find_best_match_with_score(
            layer=layer,
            query_raw_vector=query_raw_vector,
            threshold=threshold,
            capabilities_hash=capabilities_hash,
        )
        return match[0] if match is not None else None