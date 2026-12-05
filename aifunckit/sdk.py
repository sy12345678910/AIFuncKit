from __future__ import annotations

import inspect
from abc import ABC
from typing import Any, Callable, Optional

from aifunckit._internal.log_config import logger
from aifunckit._internal.schemas.domain_schemas import ActionMetadata

class BasePlugin(ABC):
    """Base class for all runtime plugins that expose action methods."""

    type: Optional[str] = None
    plugin_name: str

    def __init__(self) -> None:
        """Create an empty live-context dictionary for dynamic plugin state."""
        self.live_context: dict[str, Any] = {}

    def get_methods(self) -> list[ActionMetadata]:
        """Collect all decorated action methods and their metadata for registration."""
        methods_list: list[ActionMetadata] = []

        for attr_name in dir(self):
            if attr_name.startswith("_"):
                continue

            attr: Any = getattr(self, attr_name)

            if callable(attr) and hasattr(attr, "_desc"):
                sig: inspect.Signature = inspect.signature(attr)
                args_types: dict[str, Any] = {}

                for param_name, param in sig.parameters.items():
                    if param_name in ("self", "args", "kwargs"):
                        continue
                    if param.annotation != inspect.Parameter.empty:
                        ann = param.annotation
                        args_types[param_name] = getattr(ann, "__name__", str(ann))
                    else:
                        args_types[param_name] = "str"

                methods_list.append(
                    ActionMetadata(
                        name= attr,
                        action_name= attr_name,
                        description= attr._desc,
                        args= args_types,
                        is_acceptable_by_default=getattr(attr, "_is_acceptable_by_default", True),
                    )
                )

        logger.info(
            "Discovered %s decorated methods for plugin '%s'",
            len(methods_list),
            getattr(self, "plugin_name", type(self).__name__),
        )
        return methods_list

    def verify_environment(self) -> tuple[str, ...]:
        """Return a tuple of required environment checks for the plugin."""
        return ()

    def get_live_context(self) -> dict[str, Any]:
        """Return the current plugin runtime context dictionary."""
        return self.live_context

    def update_context(self, key: str, value: Any) -> None:
        """Store a value in the plugin live context under the provided key."""
        self.live_context[key] = value

    update_contetx = update_context


def description(
    text: str,
    is_acceptable_by_default: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Attach a natural-language description to a plugin action method."""

    def wrapper(func: Callable[..., Any]) -> Callable[..., Any]:
        """Store the description metadata on the decorated function."""
        func._desc = text
        func._is_acceptable_by_default = is_acceptable_by_default
        return func

    return wrapper


describe = description
decription = description
