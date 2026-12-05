from __future__ import annotations

import hashlib
import inspect
import json
from typing import Any, Iterable

from aifunckit._internal.schemas.domain_schemas import ActionMetadata
from aifunckit._internal.log_config import logger

def metadata_action_name(meta: ActionMetadata | dict[str, Any]) -> str:
    """Resolve the action name from a metadata record while handling callable names."""
    action_name: Any = meta.get("action_name") if isinstance(meta, dict) else meta.action_name
    if action_name:
        return str(action_name)
    stored: Any = meta.get("name") if isinstance(meta, dict) else meta.name
    if callable(stored):
        return getattr(stored, "__name__", str(stored))
    return str(stored or "")


def compute_capabilities_hash(cached_metadata: Iterable[ActionMetadata | dict[str, Any]]) -> str:
    """Compute a deterministic 16-char SHA-256 fingerprint of registered actions and argument names."""
    items = list(cached_metadata or [])
    if not items:
        return "empty"

    signatures: list[str] = []
    for meta in items:
        action_name = metadata_action_name(meta)
        raw_args = meta.get("args") if isinstance(meta, dict) else meta.args
        args_keys = sorted(str(k) for k in (raw_args or {}).keys())
        signatures.append(f"{action_name}({','.join(args_keys)})")

    signatures.sort()
    raw_payload = json.dumps(signatures, ensure_ascii=False)
    return hashlib.sha256(raw_payload.encode("utf-8")).hexdigest()[:16]


async def maybe_await(value: Any) -> Any:
    """Await coroutine-like values while leaving eager results unchanged."""
    if inspect.isawaitable(value):
        return await value
    return value

def extract_tasks_from_rag_record(record: Any) -> list[Any]:
    """Parse and extract a list of decomposed tasks from a stored MemoryRecord."""
    extracted = getattr(record, "extracted_json", None)
    if isinstance(extracted, str):
        try:
            extracted = json.loads(extracted)
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning("Failed to parse stored RAG tasks JSON: %s", exc)
            return []

    if isinstance(extracted, dict):
        tasks = extracted.get("tasks", [])
    elif isinstance(extracted, list):
        tasks = extracted
    else:
        return []

    return list(tasks) if isinstance(tasks, list) else []

def extract_task_text(task: Any) -> str:
    """Return clean human-readable task description from a string, dict, or model."""
    if isinstance(task, str):
        return task
    if isinstance(task, dict):
        return str(task.get("task") or task.get("description") or task)
    return str(getattr(task, "task", None) or getattr(task, "description", None) or task)
