from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from aifunckit._internal.memory.vector import normalize_vector
from aifunckit._internal.schemas.vector_schemas import VectorLayerState


class LayerVectorIndex:
    """Manages mutations and queries over a VectorLayerState."""

    def __init__(self, state: Optional[VectorLayerState] = None) -> None:
        self.state = state or VectorLayerState()

    def load(
        self,
        ids: list[int],
        vectors: list[NDArray[np.float32]],
        hashes: Optional[list[str]] = None,
        hit_counts: Optional[list[int]] = None,
    ) -> None:
        """Populate the layer state from a batch of vectors and metadata."""
        if not vectors:
            self.clear()
            return

        self.state.ids = list(ids)
        self.state.hashes = list(hashes) if hashes is not None else [""] * len(ids)
        self.state.hit_counts = list(hit_counts) if hit_counts is not None else [1] * len(ids)

        norm_vectors = [normalize_vector(v) for v in vectors]
        self.state.matrix = np.stack(norm_vectors, axis=0)

    def add(
        self,
        record_id: int,
        raw_vector: NDArray[np.float32],
        capabilities_hash: str = "",
        hit_count: int = 1,
    ) -> None:
        """Append a single normalized vector and its metadata to the layer state."""
        norm_vec = normalize_vector(raw_vector).reshape(1, -1)
        self.state.ids.append(record_id)
        self.state.hashes.append(capabilities_hash)
        self.state.hit_counts.append(hit_count)

        if self.state.matrix is not None:
            self.state.matrix = np.vstack([self.state.matrix, norm_vec])
        else:
            self.state.matrix = norm_vec

    def increment_hit(self, record_id: int) -> None:
        """Increment hit_count for an existing record in memory."""
        if record_id in self.state.ids:
            idx = self.state.ids.index(record_id)
            self.state.hit_counts[idx] += 1

    def remove(self, record_id: int) -> None:
        """Remove a deactivated record from the in-memory matrix and metadata."""
        if record_id not in self.state.ids:
            return

        idx = self.state.ids.index(record_id)
        self.state.ids.pop(idx)
        self.state.hashes.pop(idx)
        self.state.hit_counts.pop(idx)

        if self.state.matrix is not None:
            self.state.matrix = np.delete(self.state.matrix, idx, axis=0)
            if self.state.matrix.size == 0:
                self.state.matrix = None

    def clear(self) -> None:
        """Reset all vectors and metadata in this layer."""
        self.state.ids.clear()
        self.state.hashes.clear()
        self.state.hit_counts.clear()
        self.state.matrix = None
