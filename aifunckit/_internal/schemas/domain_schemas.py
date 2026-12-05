from __future__ import annotations

from typing import Any, Callable, Optional
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field


class ActionMetadata(BaseModel):
    """Typed metadata record for a registered function or plugin method."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: Callable[..., Any] | str
    action_name: str
    description: str = ""
    args: dict[str, Any] = Field(default_factory=dict)
    plugin_name: Optional[str] = None
    keywords: list[str] = Field(default_factory=list)
    description_embedding: Optional[NDArray[np.float32]] = None
    is_acceptable_by_default: bool = True

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


class ExecutionPayload(BaseModel):
    """Typed execution contract passed between routing, extraction, and action execution."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    method: Optional[Callable[..., Any] | str] = None
    action_name: str
    plugin_name: Optional[str] = None
    args: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    has_result: bool = False
    is_acceptable_by_default: bool = True

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)
