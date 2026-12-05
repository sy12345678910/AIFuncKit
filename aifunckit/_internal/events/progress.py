from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from typing import Any, Awaitable, Callable, Iterable, Optional


class ProgressStatus(str, Enum):
    STARTED = "started"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    REJECTED = "rejected"


@dataclass(frozen=True)
class ProgressEvent:
    action_name: str
    status: ProgressStatus
    progress: float
    message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


ProgressSubscriber = Callable[[ProgressEvent], Any]


class ProgressEventBus:
    """Observer/Pub-Sub bus for domain progress events."""

    def __init__(self) -> None:
        self._subscribers: list[ProgressSubscriber] = []

    def subscribe(self, subscriber: ProgressSubscriber) -> Callable[[], None]:
        self._subscribers.append(subscriber)

        def unsubscribe() -> None:
            if subscriber in self._subscribers:
                self._subscribers.remove(subscriber)

        return unsubscribe

    async def publish(self, event: ProgressEvent) -> None:
        for subscriber in list(self._subscribers):
            result = subscriber(event)
            if inspect.isawaitable(result):
                await result


progress_events = ProgressEventBus()


def progress_observer(action_name: Optional[str] = None):
    """Decorator that emits progress start/completed/failed domain events."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        name = action_name or getattr(func, "__name__", "action")

        if inspect.iscoroutinefunction(func):
            @wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                await progress_events.publish(ProgressEvent(name, ProgressStatus.STARTED, 0.0))
                try:
                    result = await func(*args, **kwargs)
                    await progress_events.publish(ProgressEvent(name, ProgressStatus.COMPLETED, 1.0))
                    return result
                except asyncio.TimeoutError:
                    await progress_events.publish(ProgressEvent(name, ProgressStatus.TIMED_OUT, 1.0))
                    raise
                except Exception as exc:
                    await progress_events.publish(
                        ProgressEvent(name, ProgressStatus.FAILED, 1.0, message=str(exc))
                    )
                    raise

            return async_wrapper

        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("Use async progress_observer only for async callables")

        return sync_wrapper

    return decorator
