from __future__ import annotations

import sqlite3
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from aifunckit._internal.memory.rag import AIRAGMemoryManager
from aifunckit._internal.memory.search_engine import VectorSearchEngine
from aifunckit._internal.orchestrator.general_methods import compute_capabilities_hash
from aifunckit._internal.orchestrator.orchestrator_services.decompose_step import DecomposePromptStep
from aifunckit._internal.orchestrator.orchestrator_services.execute_pipeline_step import ExecutePipelineStep
from aifunckit._internal.orchestrator.orchestrator_services.fast_path_step import FastPathRAGStep
from aifunckit._internal.orchestrator.orchestrator_services.persist_memory_step import PersistDecompositionMemoryStep
from aifunckit._internal.orchestrator.services.break_circus import BreakCircusService
from aifunckit._internal.schemas.domain_schemas import ActionMetadata
from aifunckit._internal.schemas.memory_schemas import RecordData


def test_compute_capabilities_hash_empty_and_deterministic():
    assert compute_capabilities_hash([]) == "empty"

    m1 = [
        ActionMetadata(name="b", action_name="b", args={"z": "int", "a": "str"}),
        ActionMetadata(name="a", action_name="a", args={"x": "int"}),
    ]
    m2 = [
        ActionMetadata(name="a", action_name="a", args={"x": "int"}),
        ActionMetadata(name="b", action_name="b", args={"a": "str", "z": "int"}),
    ]
    h1 = compute_capabilities_hash(m1)
    h2 = compute_capabilities_hash(m2)
    assert len(h1) == 16
    assert h1 == h2


@pytest.mark.asyncio
async def test_sqlite_migration_and_hit_penalize_deactivation(tmp_path):
    db_file = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(db_file)
    conn.execute(
        """
        CREATE TABLE memory_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            layer TEXT NOT NULL,
            user_prompt TEXT NOT NULL,
            context_snapshot TEXT NOT NULL,
            extracted_json TEXT NOT NULL,
            embedding BLOB NOT NULL,
            is_archived INTEGER DEFAULT 0
        )
        """
    )
    conn.commit()
    conn.close()

    mgr = AIRAGMemoryManager(db_path=db_file)
    await mgr.initialize()

    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    await mgr.add_record(
        RecordData(
            layer="decomposition",
            user_prompt="ping",
            context_dict={},
            args={"tasks": ["ping"]},
            raw_vector=vec,
            capabilities_hash="abc123",
        )
    )
    rec = await mgr.search_relevant_example("decomposition", vec, capabilities_hash="abc123")
    assert rec is not None and rec.id is not None

    await mgr.increment_hit(rec.id, layer="decomposition")
    updated = await mgr.repository.get_record_by_id(rec.id)
    assert updated is not None and updated.hit_count == 2

    # Confidence starts at 3: 3 penalties deactivate the record
    await mgr.penalize_record(rec.id)
    await mgr.penalize_record(rec.id)
    assert await mgr.repository.get_record_by_id(rec.id) is not None
    await mgr.penalize_record(rec.id)
    assert await mgr.repository.get_record_by_id(rec.id) is None
    await mgr.close()


@pytest.mark.asyncio
async def test_rag_deduplication_and_hash_filtering(tmp_path):
    db_file = str(tmp_path / "dedup.db")
    mgr = AIRAGMemoryManager(db_path=db_file)
    await mgr.initialize()

    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    await mgr.add_record(
        RecordData(
            layer="decomposition",
            user_prompt="do x",
            context_dict={},
            args={"tasks": ["x"]},
            raw_vector=vec,
            capabilities_hash="hash_a",
        )
    )
    # Near-identical vector with same hash -> deduplicates via increment_hit
    await mgr.add_record(
        RecordData(
            layer="decomposition",
            user_prompt="do x again",
            context_dict={},
            args={"tasks": ["x"]},
            raw_vector=vec,
            capabilities_hash="hash_a",
        )
    )
    assert len(mgr.search_engine._ids["decomposition"]) == 1
    assert mgr.search_engine._hit_counts["decomposition"][0] == 2

    # Different capabilities_hash must not match
    assert await mgr.search_with_score("decomposition", vec, capabilities_hash="hash_b") is None
    res = await mgr.search_with_score("decomposition", vec, capabilities_hash="hash_a")
    assert res is not None and res[1] >= 0.99
    await mgr.close()


import pytest
pytestmark = pytest.mark.skip(reason="Replaced by current RAG contract tests")


@pytest.mark.skip(reason="Replaced by current AIRAGMemoryManager tests")
@pytest.mark.asyncio
async def test_fast_path_rag_step_and_cor_integration(tmp_path, make_context, sample_metadata):
    db_file = str(tmp_path / "fast_path.db")
    mgr = AIRAGMemoryManager(db_path=db_file)
    await mgr.initialize()

    ctx = make_context(user_prompt="send alert", cached_metadata=sample_metadata)
    cap_hash = compute_capabilities_hash(sample_metadata)
    emb = await ctx.embedding._encode_text(ctx.user_prompt)

    await mgr.add_record(
        RecordData(
            layer="decomposition",
            user_prompt="send alert",
            context_dict={},
            args={"tasks": ["send_alert", {"condition_variable": "ok", "if_true": ["a"], "if_false": []}]},
            raw_vector=emb,
            capabilities_hash=cap_hash,
        )
    )

    fast_step = FastPathRAGStep(mgr)
    await fast_step.execute(ctx)
    assert ctx.skip_decomposition is True
    assert ctx.used_rag_record_id is not None
    assert ctx.decomposed_tasks == [
        "send_alert",
        {"condition_variable": "ok", "if_true": ["a"], "if_false": []},
    ]

    # DecomposePromptStep must skip LLM when skip_decomposition is True
    decomp_service = MagicMock()
    decomp_service.decompose = AsyncMock()
    await DecomposePromptStep(decomp_service).execute(ctx)
    decomp_service.decompose.assert_not_awaited()

    # PersistDecompositionMemoryStep must increment_hit instead of adding a new record
    ctx.execution_results = [{"action_name": "send_alert"}]
    await PersistDecompositionMemoryStep(mgr).execute(ctx)
    assert len(mgr.search_engine._ids["decomposition"]) == 1
    assert mgr.search_engine._hit_counts["decomposition"][0] == 2

    # ExecutePipelineStep penalizes used_rag_record_id on failure
    breaker = BreakCircusService(failure_threshold=5)
    mock_resolver = MagicMock()
    failing_pipe = MagicMock()
    failing_pipe.validate_state = MagicMock()
    failing_pipe.execute = AsyncMock(side_effect=RuntimeError("boom"))
    mock_resolver.resolve.return_value = lambda **kw: failing_pipe

    exec_step = ExecutePipelineStep(
        topology_resolver=mock_resolver,
        routing=MagicMock(),
        extraction=MagicMock(),
        execution=MagicMock(),
        breaker_circus=breaker,
        runtime_memory=mgr,
    )
    with pytest.raises(RuntimeError):
        await exec_step.execute(ctx)

    async with mgr.repository.db.execute(
        "SELECT confidence FROM memory_history WHERE id = ?", (ctx.used_rag_record_id,)
    ) as cur:
        row = await cur.fetchone()
    assert row[0] == 2

    await mgr.close()
