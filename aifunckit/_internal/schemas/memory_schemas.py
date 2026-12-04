from typing import Any, Dict, Optional
from pydantic import BaseModel, ConfigDict
import numpy as np
from numpy.typing import NDArray


class MemoryRecord(BaseModel):
    id: Optional[int] = None
    user_prompt: str
    context_snapshot: Any
    extracted_json: Any
    capabilities_hash: str = ""
    hit_count: int = 1


class ActiveVectors(BaseModel):
    id: int
    layer: str
    embedding: bytes
    capabilities_hash: str = ""
    hit_count: int = 1

    @property
    def vector(self) -> NDArray[np.float32]:
        return np.frombuffer(self.embedding, dtype=np.float32)


class RecordData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    layer: str
    user_prompt: str
    context_dict: Dict
    args: Dict
    raw_vector: np.ndarray
    capabilities_hash: str = ""
    hit_count: int = 1

