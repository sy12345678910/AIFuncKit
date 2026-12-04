from typing import Optional
from pydantic import BaseModel, Field, ConfigDict
import numpy as np
from numpy.typing import NDArray

class ActiveVectors(BaseModel):
    id: int
    layer: str
    embedding: bytes
    capabilities_hash: str = ""
    hit_count: int = 1

    @property
    def vector(self) -> NDArray[np.float32]:
        return np.frombuffer(self.embedding, dtype=np.float32)


class VectorLayerState(BaseModel):
    """In-memory storage state for a single RAG layer (vectors + metadata aligned by index)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    ids: list[int] = Field(default_factory=list)
    hashes: list[str] = Field(default_factory=list)
    hit_counts: list[int] = Field(default_factory=list)
    matrix: Optional[NDArray[np.float32]] = None

    def is_empty(self) -> bool:
        """Return True if the layer has no indexed vectors."""
        return self.matrix is None or len(self.ids) == 0

    def __len__(self) -> int:
        return len(self.ids)

