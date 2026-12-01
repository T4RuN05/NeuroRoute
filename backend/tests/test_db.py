from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiosqlite
import pytest

from app.core.model_registry import TIER1_MODEL_ID, TIER2_MODEL_ID, TIER3_MODEL_ID
from app.core.schemas import (
    ConfidenceBreakdown,
    DAGNodeSpec,
    DAGPlan,
    NodeExecutionRecord,
    ReplayRecord,
    TokenUsage,
)
from app.storage.db import TelemetryDB, compute_counterfactual_frontier_usd


def _record(
    run_id: str,
    *,
    prompt: str = "Explain the answer",
    pathway: str = "direct",
    selected_model: str = TIER1_MODEL_ID,
    final_model: str | None = None,
    escalated: bool = False,
    total_cost_usd: float = 0.0002,
    frontier_usd: float = 0.0,
    latency_ms: int = 120,
    created_at: datetime | None = None,
) -> ReplayRecord:
    chosen_model = final_model or selected_model
    usage = TokenUsage(
        prompt_tokens=100,
        candidates_tokens=50,
        thoughts_tokens=20,
        cached_tokens=2,
        audio_input_tokens=0,
        total_tokens=170,
        cost_usd=total_cost_usd,
    )
    nodes = [
        NodeExecutionRecord(
            node_id="generate",
            kind="generate",
            model_id=selected_model,
            status="completed",
            started_at_ms=10,
            ended_at_ms=90,
            latency_ms=80,
            usage=usage,
            metadata={"attempt": 1, "temperature": 0.2},
        ),
        NodeExecutionRecord(
            node_id="verify",
            kind="verifier",
            model_id=chosen_model,
            status="completed",
            started_at_ms=91,
            ended_at_ms=120,
            latency_ms=29,
            usage=TokenUsage(
                prompt_tokens=45,
                candidates_tokens=20,
                thoughts_tokens=8,
                cached_tokens=0,
                audio_input_tokens=0,
                total_tokens=73,
                cost_usd=0.0001,
            ),
            metadata={"verified": True},
        ),
    ]
    return ReplayRecord(
        run_id=run_id,
        created_at=created_at or datetime.now(timezone.utc),
        prompt=prompt,
        tau=0.04,
        pathway=pathway,
        selected_model=selected_model,
        final_model=chosen_model,
        escalated=escalated,
        termination_reason="completed",
        dag_plan=DAGPlan(
            pathway=pathway,
            selected_model=selected_model,
            tau=0.04,
            nodes=[
                DAGNodeSpec(
                    id="generate",
                    kind="generate",
                    label="Generate answer",
                    model_id=selected_model,
                    thinking_level="LOW",
                    max_output_tokens=128,
                    est_cost_usd=0.001,
                    est_latency_ms=150,
                ),
                DAGNodeSpec(
                    id="verify",
                    kind="verifier",
                    label="Verify answer",
                    model_id=chosen_model,
                    thinking_level="LOW",
                    max_output_tokens=64,
                    est_cost_usd=0.001,
                    est_latency_ms=100,
                ),
            ],
            edges=[("generate", "verify")],
            decisions={"reason": "confidence threshold"},
            est_cost_usd=0.002,
            est_latency_ms=250,
        ),
        nodes=nodes,
        confidence=ConfidenceBreakdown(
            composite_score=0.91,
            active_signals={"cross_tier_verifier": 0.95},
            weights_used={"cross_tier_verifier": 1.0},
            whitebox_available=False,
            should_escalate=escalated,
            reasons=["verified"],
        ),
        answer="The answer is 42.",
        pre_escalation_answer="The initial answer is 42." if escalated else None,
        citations=[
            {
                "title": "Source",
                "url": "https://example.test/source",
                "domain": "example.test",
            }
        ],
        total_cost_usd=total_cost_usd,
        counterfactual_frontier_usd=frontier_usd,
        total_latency_ms=latency_ms,
    )


@pytest.mark.asyncio
async def test_wal_mode_and_schema_are_initialized_under_nested_path(
    tmp_path: Path,
) -> None:
    db = TelemetryDB(tmp_path / "nested" / "telemetry.db")
    await db.init_db()

    async with aiosqlite.connect(str(db.sqlite_path)) as connection:
        cursor = await connection.execute("PRAGMA journal_mode")
        journal_mode = (await cursor.fetchone())[0]
        await cursor.close()
        cursor = await connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        tables = [row[0] for row in await cursor.fetchall()]
        await cursor.close()

    assert journal_mode.lower() == "wal"
    assert tables == ["cost_ledger", "pareto_evals", "run_nodes", "runs"]
    print(f"WAL check: journal_mode={journal_mode}, tables={','.join(tables)}")


@pytest.mark.asyncio
async def test_run_trace_round_trip_preserves_canonical_record_and_nodes(
    tmp_path: Path,
) -> None:
    db = TelemetryDB(tmp_path / "telemetry.db")
    record = _record("round-trip", escalated=True)
    expected_frontier = compute_counterfactual_frontier_usd(record)

    saved = await db.save_run_trace(record, record_ledger=False)
    loaded = await db.get_replay(record.run_id)

    assert loaded == saved
    assert loaded is not None
    assert loaded.counterfactual_frontier_usd == expected_frontier
    assert loaded.pre_escalation_answer == record.pre_escalation_answer
    assert loaded.citations == record.citations
    assert loaded.confidence == record.confidence
    async with aiosqlite.connect(str(db.sqlite_path)) as connection:
        cursor = await connection.execute(
            "SELECT COUNT(*), SUM(thoughts_tokens) FROM run_nodes WHERE run_id = ?",
            (record.run_id,),
        )
        node_count, thoughts_tokens = await cursor.fetchone()
        await cursor.close()
    assert node_count == len(record.nodes)
    assert thoughts_tokens == sum(
        node.usage.thoughts_tokens for node in record.nodes if node.usage
    )
    assert await db.get_replay("missing") is None


@pytest.mark.asyncio
async def test_concurrent_run_writes_are_atomic_and_ledger_totals_are_exact(
    tmp_path: Path,
) -> None:
    db = TelemetryDB(tmp_path / "telemetry.db")
    date_key = "2026-07-14"
    costs = [0.001 + index * 0.0001 for index in range(25)]

    await asyncio.gather(
        *(
            db.save_run_trace(
                _record(f"parallel-{index:02d}", total_cost_usd=cost),
                utc_date=date_key,
            )
            for index, cost in enumerate(costs)
        )
    )

    async with aiosqlite.connect(str(db.sqlite_path)) as connection:
        cursor = await connection.execute(
            "SELECT spend_usd, run_count FROM cost_ledger WHERE utc_date = ?",
            (date_key,),
        )
        spend, run_count = await cursor.fetchone()
        await cursor.close()
    aggregates = await db.get_aggregates()
    assert run_count == 25
    assert spend == pytest.approx(sum(costs), abs=1e-9)
    assert aggregates.total_runs == 25
    print(
        f"Concurrent writes: 25 completed, ledger_runs={run_count}, "
        f"ledger_spend_usd={spend:.8f}"
    )


@pytest.mark.asyncio
async def test_daily_budget_circuit_breaker_transitions_at_80_and_100_percent(
    tmp_path: Path,
) -> None:
    db = TelemetryDB(tmp_path / "telemetry.db", daily_cap_usd=10.0)
    date_key = "2026-07-15"

    await db.record_spend(7.99, utc_date=date_key)
    below_threshold = await db.check_daily_budget(utc_date=date_key)
    await db.record_spend(0.01, utc_date=date_key)
    at_eighty = await db.check_daily_budget(utc_date=date_key)
    await db.record_spend(2.0, utc_date=date_key)
    at_cap = await db.check_daily_budget(utc_date=date_key)

    assert (below_threshold.status, below_threshold.force_economy) == ("ok", False)
    assert below_threshold.allow_request is True
    assert (at_eighty.status, at_eighty.force_economy) == (
        "economy_override",
        True,
    )
    assert at_eighty.allow_request is True
    assert (at_cap.status, at_cap.force_economy) == ("blocked", True)
    assert at_cap.allow_request is False
    print(
        "Circuit breaker: $7.99=ok, $8.00=economy_override, "
        "$10.00=blocked"
    )


@pytest.mark.asyncio
async def test_replay_filters_pagination_and_aggregate_savings_math(
    tmp_path: Path,
) -> None:
    db = TelemetryDB(tmp_path / "telemetry.db", daily_cap_usd=10.0)
    now = datetime.now(timezone.utc)
    records = [
        _record(
            "direct-001",
            prompt="Explain a small example",
            pathway="direct",
            selected_model=TIER1_MODEL_ID,
            total_cost_usd=0.1,
            frontier_usd=0.2,
            latency_ms=100,
            created_at=now,
        ),
        _record(
            "rag-002",
            prompt="Search for database guidance",
            pathway="hybrid_rag",
            selected_model=TIER2_MODEL_ID,
            final_model=TIER3_MODEL_ID,
            escalated=True,
            total_cost_usd=0.2,
            frontier_usd=0.5,
            latency_ms=300,
            created_at=now + timedelta(seconds=1),
        ),
        _record(
            "rag-003",
            prompt="Explain another database example",
            pathway="hybrid_rag",
            selected_model=TIER2_MODEL_ID,
            total_cost_usd=0.3,
            frontier_usd=0.5,
            latency_ms=200,
            created_at=now + timedelta(seconds=2),
        ),
    ]
    for record in records:
        await db.save_run_trace(record, utc_date=now.date().isoformat())

    pathway = await db.list_replays(pathway="hybrid_rag")
    model = await db.list_replays(model=TIER2_MODEL_ID)
    escalated = await db.list_replays(escalated_only=True)
    search = await db.list_replays(search="DATABASE")
    page = await db.list_replays(limit=1, offset=1)
    clamped = await db.list_replays(limit=500, offset=-3)
    aggregates = await db.get_aggregates()

    assert pathway.total == 2
    assert model.total == 2
    assert escalated.total == 1 and escalated.items[0].run_id == "rag-002"
    assert search.total == 2
    assert len(page.items) == 1 and page.items[0].run_id == "rag-002"
    assert (clamped.limit, clamped.offset) == (100, 0)
    assert aggregates.total_runs == 3
    assert aggregates.total_neuroroute_usd == pytest.approx(0.6)
    assert aggregates.total_frontier_usd == pytest.approx(1.2)
    assert aggregates.net_savings_usd == pytest.approx(0.6)
    assert aggregates.net_savings_inr == pytest.approx(55.374)
    assert aggregates.net_savings_pct == pytest.approx(50.0)
    assert aggregates.avg_latency_ms == pytest.approx(200.0)
    assert aggregates.escalation_rate_pct == pytest.approx(100 / 3)
    assert aggregates.pathway_counts == {"direct": 1, "hybrid_rag": 2}
    assert aggregates.model_counts == {TIER1_MODEL_ID: 1, TIER2_MODEL_ID: 1, TIER3_MODEL_ID: 1}
    print(
        "Aggregates: total_cost_usd=0.60000000 frontier_usd=1.20000000 "
        "savings_usd=0.60000000 savings_inr=55.37400000 savings_pct=50.00 "
        "avg_latency_ms=200.00 escalation_rate_pct=33.33"
    )


@pytest.mark.asyncio
async def test_pareto_eval_store_round_trip_returns_latest_summary(
    tmp_path: Path,
) -> None:
    db = TelemetryDB(tmp_path / "telemetry.db")

    assert await db.get_latest_pareto_eval() is None
    await db.save_pareto_eval(
        "eval-old",
        {"generated_at": "2026-01-01", "strategies": [{"model": TIER1_MODEL_ID}]},
    )
    await asyncio.sleep(0.002)
    latest = {"generated_at": "2026-01-02", "quality": 0.94, "runs": 180}
    await db.save_pareto_eval("eval-latest", latest)

    assert await db.get_latest_pareto_eval() == latest
