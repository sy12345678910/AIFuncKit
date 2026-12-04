from __future__ import annotations

from typing import Optional
import numpy as np
from numpy.typing import NDArray
from aifunckit._internal.schemas.vector_schemas import VectorLayerState
from aifunckit._internal.memory.vector import normalize_vector

def match(
    state: VectorLayerState,
    query_raw_vector: NDArray[np.float32],
    threshold: float = 0.4,
    capabilities_hash: Optional[str] = None,
) -> Optional[tuple[int, float]]:
    """Stateless vector similarity calculator over a LayerVectorIndex."""
    if state.is_empty() or state.matrix is None:
        return None

    query = normalize_vector(query_raw_vector)

    if capabilities_hash is not None:
        candidates = [i for i, h in enumerate(state.hashes) if h == capabilities_hash]
        if not candidates:
            return None
        matrix = state.matrix[candidates]
        candidate_ids = [state.ids[i] for i in candidates]
    else:
        matrix = state.matrix
        candidate_ids = state.ids

    similarities = np.dot(matrix, query)
    best_idx = int(np.argmax(similarities))
    best_score = float(similarities[best_idx])

    if best_score < threshold:
        return None

    return candidate_ids[best_idx], best_score