from __future__ import annotations

import asyncio

import pytest

from aifunckit._internal.events.progress import (
    ProgressEvent,
    ProgressEventBus,
    ProgressStatus,
    progress_observer,
)


@pytest.mark.asyncio
async def test_bus_delivers_to_subscriber():
    bus = ProgressEventBus()
    received = []
    unsubscribe = bus.subscribe(lambda event: received.append(event))

    await bus.publish(ProgressEvent("task", ProgressStatus.RUNNING, 0.5))

    assert len(received) == 1
    assert received[0].action_name == "task"
    assert received[0].progress == 0.5
    unsubscribe()


@pytest.mark.asyncio
async def test_bus_unsubscribe_stops_delivery():
    bus = ProgressEventBus()
    received = []
    unsubscribe = bus.subscribe(received.append)
    unsubscribe()

    await bus.publish(ProgressEvent("task", ProgressStatus.STARTED, 0.0))

    assert received == []


@pytest.mark.asyncio
async def test_async_subscriber_is_awaited():
    bus = ProgressEventBus()
    received = []

    async def subscriber(event):
        await asyncio.sleep(0)
        received.append(event.status)

    bus.subscribe(subscriber)
    await bus.publish(ProgressEvent("task", ProgressStatus.COMPLETED, 1.0))

    assert received == [ProgressStatus.COMPLETED]


@pytest.mark.asyncio
async def test_progress_decorator_completed():
    bus = ProgressEventBus()
    events = []
    bus.subscribe(events.append)

    from aifunckit._internal.events import progress as progress_module
    original_bus = progress_module.progress_events
    progress_module.progress_events = bus

    try:
        @progress_observer("decorated_action")
        async def action():
            await asyncio.sleep(0)
            return 42

        assert await action() == 42
    finally:
        progress_module.progress_events = original_bus

    assert [event.status for event in events] == [
        ProgressStatus.STARTED,
        ProgressStatus.COMPLETED,
    ]


@pytest.mark.asyncio
async def test_progress_decorator_failed():
    bus = ProgressEventBus()
    events = []

    from aifunckit._internal.events import progress as progress_module
    original_bus = progress_module.progress_events
    progress_module.progress_events = bus
    bus.subscribe(events.append)

    try:
        @progress_observer("decorated_action")
        async def action():
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            await action()
    finally:
        progress_module.progress_events = original_bus

    assert events[-1].status is ProgressStatus.FAILED
    assert events[-1].message == "boom"


@pytest.mark.asyncio
async def test_progress_decorator_timed_out():
    bus = ProgressEventBus()

    from aifunckit._internal.events import progress as progress_module
    original_bus = progress_module.progress_events
    progress_module.progress_events = bus

    try:
        @progress_observer("slow_action")
        async def action():
            raise asyncio.TimeoutError()

        with pytest.raises(asyncio.TimeoutError):
            await action()
    finally:
        progress_module.progress_events = original_bus


@pytest.mark.parametrize("status", [ProgressStatus.STARTED, ProgressStatus.RUNNING, ProgressStatus.COMPLETED, ProgressStatus.FAILED, ProgressStatus.TIMED_OUT, ProgressStatus.REJECTED])
def test_progress_status_values(status):
    event = ProgressEvent("action", status, 1.0)
    assert event.status == status
