from __future__ import annotations

import asyncio
import json
import math
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Literal

import aiosqlite
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings, get_settings
from app.core.model_registry import TIER3_MODEL_ID, compute_cost_usd
from app.core.schemas import ReplayRecord


class BudgetStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    utc_date: str
    daily_spend_usd: float
    daily_cap_usd: float
    utilization_pct: float
    status: Literal["ok", "economy_override", "blocked"]
    force_economy: bool
    allow_request: bool


class ReplaySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    created_at: str
    prompt_preview: str
    tau: float
    pathway: str
    selected_model: str
    final_model: str
    escalated: bool
    termination_reason: str
    composite_confidence: float | None
    total_cost_usd: float
    counterfactual_frontier_usd: float
    savings_pct: float
    total_latency_ms: float


class ReplayListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[ReplaySummary]
    total: int
    limit: int
    offset: int


class ReplayAggregates(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_runs: int
    total_neuroroute_usd: float
    total_frontier_usd: float
    net_savings_usd: float
    net_savings_inr: float
    net_savings_pct: float
    avg_latency_ms: float
    escalation_rate_pct: float
    pathway_counts: dict[str, int]
    model_counts: dict[str, int]
    daily_spend_usd: float
    daily_cap_usd: float
    budget_status: Literal["ok", "economy_override", "blocked"]


def _today_utc() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _validate_cost(cost_usd: float) -> float:
    cost = float(cost_usd)
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("cost_usd must be a finite non-negative number")
    return cost


def compute_counterfactual_frontier_usd(record: ReplayRecord) -> float:
    if record.counterfactual_frontier_usd > 0:
        return record.counterfactual_frontier_usd

    prompt_tokens = 0
    candidates_tokens = 0
    thoughts_tokens = 0
    for node in record.nodes:
        usage = node.usage
        if usage is None:
            continue
        if "embedding" in node.kind.lower() or (
            node.model_id is not None and "embedding" in node.model_id.lower()
        ):
            continue
        prompt_tokens += usage.prompt_tokens
        candidates_tokens += usage.candidates_tokens
        thoughts_tokens += usage.thoughts_tokens

    if prompt_tokens + candidates_tokens + thoughts_tokens == 0:
        return 0.0
    frontier = compute_cost_usd(
        TIER3_MODEL_ID,
        prompt_tokens=prompt_tokens,
        candidates_tokens=candidates_tokens,
        thoughts_tokens=thoughts_tokens,
        location="global",
    )
    return max(frontier, record.total_cost_usd)


class TelemetryDB:
    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        daily_cap_usd: float | None = None,
        settings: Settings | None = None,
    ) -> None:
        resolved_settings = settings or get_settings()
        self.sqlite_path = Path(db_path or resolved_settings.sqlite_path)
        self.daily_cap_usd = (
            daily_cap_usd
            if daily_cap_usd is not None
            else resolved_settings.daily_usd_cap
        )
        self._write_lock = asyncio.Lock()
        self._initialized = False
        self._session_started_at = datetime.now(timezone.utc)

    async def _connect(self) -> aiosqlite.Connection:
        connection = await aiosqlite.connect(
            str(self.sqlite_path),
            timeout=5.0,
        )
        connection.row_factory = aiosqlite.Row
        await connection.execute("PRAGMA synchronous=NORMAL")
        await connection.execute("PRAGMA foreign_keys=ON")
        await connection.execute("PRAGMA busy_timeout=5000")
        return connection

    async def init_db(self) -> None:
        if self._initialized:
            return
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        async with self._write_lock:
            if self._initialized:
                return
            connection = await self._connect()
            try:
                await connection.execute("PRAGMA journal_mode=WAL")
                await connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        prompt TEXT NOT NULL,
                        tau REAL NOT NULL,
                        pathway TEXT NOT NULL,
                        selected_model TEXT NOT NULL,
                        final_model TEXT NOT NULL,
                        escalated INTEGER NOT NULL,
                        termination_reason TEXT NOT NULL,
                        composite_confidence REAL,
                        total_cost_usd REAL NOT NULL,
                        counterfactual_frontier_usd REAL NOT NULL,
                        total_latency_ms REAL NOT NULL,
                        record_json TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_runs_created_at
                        ON runs(created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_runs_pathway
                        ON runs(pathway);
                    CREATE INDEX IF NOT EXISTS idx_runs_final_model
                        ON runs(final_model);
                    CREATE INDEX IF NOT EXISTS idx_runs_escalated
                        ON runs(escalated);

                    CREATE TABLE IF NOT EXISTS run_nodes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                        seq INTEGER NOT NULL,
                        node_id TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        model_id TEXT,
                        status TEXT NOT NULL,
                        started_at_ms REAL NOT NULL,
                        ended_at_ms REAL NOT NULL,
                        latency_ms REAL NOT NULL,
                        prompt_tokens INTEGER NOT NULL DEFAULT 0,
                        candidates_tokens INTEGER NOT NULL DEFAULT 0,
                        thoughts_tokens INTEGER NOT NULL DEFAULT 0,
                        cost_usd REAL NOT NULL DEFAULT 0.0,
                        metadata_json TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_run_nodes_run_seq
                        ON run_nodes(run_id, seq);

                    CREATE TABLE IF NOT EXISTS pareto_evals (
                        eval_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        summary_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS cost_ledger (
                        utc_date TEXT PRIMARY KEY,
                        spend_usd REAL NOT NULL DEFAULT 0.0,
                        run_count INTEGER NOT NULL DEFAULT 0,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
                await connection.commit()
                self._initialized = True
            finally:
                await connection.close()

    @asynccontextmanager
    async def _read_connection(
        self,
    ) -> AsyncGenerator[aiosqlite.Connection, None]:
        await self.init_db()
        connection = await self._connect()
        try:
            yield connection
        finally:
            await connection.close()

    @asynccontextmanager
    async def _write_connection(
        self,
    ) -> AsyncGenerator[aiosqlite.Connection, None]:
        await self.init_db()
        async with self._write_lock:
            connection = await self._connect()
            try:
                await connection.execute("BEGIN IMMEDIATE")
                yield connection
                await connection.commit()
            except BaseException:
                await connection.rollback()
                raise
            finally:
                await connection.close()

    @staticmethod
    async def _upsert_ledger(
        connection: aiosqlite.Connection,
        cost_usd: float,
        utc_date: str,
    ) -> float:
        now = datetime.now(timezone.utc).isoformat()
        cursor = await connection.execute(
            """
            INSERT INTO cost_ledger (utc_date, spend_usd, run_count, updated_at)
            VALUES (?, ?, 1, ?)
            ON CONFLICT(utc_date) DO UPDATE SET
                spend_usd = cost_ledger.spend_usd + excluded.spend_usd,
                run_count = cost_ledger.run_count + 1,
                updated_at = excluded.updated_at
            """,
            (utc_date, cost_usd, now),
        )
        await cursor.close()
        cursor = await connection.execute(
            "SELECT spend_usd FROM cost_ledger WHERE utc_date = ?",
            (utc_date,),
        )
        row = await cursor.fetchone()
        await cursor.close()
        if row is None:
            raise RuntimeError(f"Cost ledger row missing after upsert for {utc_date}")
        return float(row["spend_usd"])

    async def check_daily_budget(
        self,
        *,
        daily_cap_usd: float | None = None,
        utc_date: str | None = None,
    ) -> BudgetStatus:
        date_key = utc_date or _today_utc()
        cap = daily_cap_usd if daily_cap_usd is not None else self.daily_cap_usd
        async with self._read_connection() as connection:
            cursor = await connection.execute(
                "SELECT spend_usd FROM cost_ledger WHERE utc_date = ?",
                (date_key,),
            )
            row = await cursor.fetchone()
            await cursor.close()
        spend = float(row["spend_usd"]) if row is not None else 0.0
        if cap <= 0 or not math.isfinite(cap):
            status: Literal["ok", "economy_override", "blocked"] = "blocked"
            force_economy = True
            allow_request = False
            utilization_pct = 100.0 if spend > 0 else 0.0
        else:
            ratio = spend / cap
            utilization_pct = ratio * 100.0
            if ratio < 0.80:
                status = "ok"
                force_economy = False
                allow_request = True
            elif ratio < 1.0:
                status = "economy_override"
                force_economy = True
                allow_request = True
            else:
                status = "blocked"
                force_economy = True
                allow_request = False
        return BudgetStatus(
            utc_date=date_key,
            daily_spend_usd=spend,
            daily_cap_usd=cap,
            utilization_pct=utilization_pct,
            status=status,
            force_economy=force_economy,
            allow_request=allow_request,
        )

    async def record_spend(
        self,
        cost_usd: float,
        *,
        utc_date: str | None = None,
    ) -> float:
        cost = _validate_cost(cost_usd)
        date_key = utc_date or _today_utc()
        async with self._write_connection() as connection:
            return await self._upsert_ledger(connection, cost, date_key)

    async def save_run_trace(
        self,
        record: ReplayRecord,
        *,
        record_ledger: bool = True,
        utc_date: str | None = None,
    ) -> ReplayRecord:
        frontier = compute_counterfactual_frontier_usd(record)
        persisted_record = (
            record
            if record.counterfactual_frontier_usd == frontier
            else record.model_copy(
                update={"counterfactual_frontier_usd": frontier}
            )
        )
        record_json = persisted_record.model_dump_json()
        async with self._write_connection() as connection:
            await connection.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, created_at, prompt, tau, pathway, selected_model,
                    final_model, escalated, termination_reason,
                    composite_confidence, total_cost_usd,
                    counterfactual_frontier_usd, total_latency_ms, record_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    persisted_record.run_id,
                    persisted_record.created_at.isoformat(),
                    persisted_record.prompt,
                    persisted_record.tau,
                    persisted_record.pathway,
                    persisted_record.selected_model,
                    persisted_record.final_model,
                    int(persisted_record.escalated),
                    persisted_record.termination_reason,
                    persisted_record.confidence.composite_score,
                    persisted_record.total_cost_usd,
                    frontier,
                    persisted_record.total_latency_ms,
                    record_json,
                ),
            )
            await connection.execute(
                "DELETE FROM run_nodes WHERE run_id = ?",
                (persisted_record.run_id,),
            )
            for seq, node in enumerate(persisted_record.nodes):
                usage = node.usage
                await connection.execute(
                    """
                    INSERT INTO run_nodes (
                        run_id, seq, node_id, kind, model_id, status,
                        started_at_ms, ended_at_ms, latency_ms, prompt_tokens,
                        candidates_tokens, thoughts_tokens, cost_usd, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        persisted_record.run_id,
                        seq,
                        node.node_id,
                        node.kind,
                        node.model_id,
                        node.status,
                        node.started_at_ms,
                        node.ended_at_ms,
                        node.latency_ms,
                        usage.prompt_tokens if usage else 0,
                        usage.candidates_tokens if usage else 0,
                        usage.thoughts_tokens if usage else 0,
                        usage.cost_usd if usage else 0.0,
                        json.dumps(node.metadata, separators=(",", ":"), ensure_ascii=False),
                    ),
                )
            if record_ledger:
                await self._upsert_ledger(
                    connection,
                    _validate_cost(persisted_record.total_cost_usd),
                    utc_date or _today_utc(),
                )
        return persisted_record

    @staticmethod
    def _summary_from_row(row: aiosqlite.Row) -> ReplaySummary:
        frontier = float(row["counterfactual_frontier_usd"])
        cost = float(row["total_cost_usd"])
        return ReplaySummary(
            run_id=row["run_id"],
            created_at=row["created_at"],
            prompt_preview=row["prompt"][:160],
            tau=float(row["tau"]),
            pathway=row["pathway"],
            selected_model=row["selected_model"],
            final_model=row["final_model"],
            escalated=bool(row["escalated"]),
            termination_reason=row["termination_reason"],
            composite_confidence=(
                float(row["composite_confidence"])
                if row["composite_confidence"] is not None
                else None
            ),
            total_cost_usd=cost,
            counterfactual_frontier_usd=frontier,
            savings_pct=(frontier - cost) / frontier * 100.0 if frontier > 0 else 0.0,
            total_latency_ms=float(row["total_latency_ms"]),
        )

    async def list_replays(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        pathway: str | None = None,
        model: str | None = None,
        escalated_only: bool = False,
        search: str | None = None,
    ) -> ReplayListResponse:
        page_limit = min(100, max(1, int(limit)))
        page_offset = max(0, int(offset))
        clauses: list[str] = []
        parameters: list[Any] = []
        if pathway is not None:
            clauses.append("pathway = ?")
            parameters.append(pathway)
        if model is not None:
            clauses.append("(final_model = ? OR selected_model = ?)")
            parameters.extend((model, model))
        if escalated_only:
            clauses.append("escalated = 1")
        if search:
            clauses.append("(LOWER(prompt) LIKE LOWER(?) OR LOWER(run_id) LIKE LOWER(?))")
            pattern = f"%{search}%"
            parameters.extend((pattern, pattern))
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        async with self._read_connection() as connection:
            cursor = await connection.execute(
                f"SELECT COUNT(*) AS total FROM runs{where_sql}",
                parameters,
            )
            count_row = await cursor.fetchone()
            await cursor.close()
            cursor = await connection.execute(
                f"""
                SELECT run_id, created_at, prompt, tau, pathway, selected_model,
                       final_model, escalated, termination_reason,
                       composite_confidence, total_cost_usd,
                       counterfactual_frontier_usd, total_latency_ms
                FROM runs{where_sql}
                ORDER BY created_at DESC, run_id DESC
                LIMIT ? OFFSET ?
                """,
                [*parameters, page_limit, page_offset],
            )
            rows = await cursor.fetchall()
            await cursor.close()
        return ReplayListResponse(
            items=[self._summary_from_row(row) for row in rows],
            total=int(count_row["total"]) if count_row is not None else 0,
            limit=page_limit,
            offset=page_offset,
        )

    async def get_replay(self, run_id: str) -> ReplayRecord | None:
        async with self._read_connection() as connection:
            cursor = await connection.execute(
                "SELECT record_json FROM runs WHERE run_id = ?",
                (run_id,),
            )
            row = await cursor.fetchone()
            await cursor.close()
        if row is None:
            return None
        return ReplayRecord.model_validate_json(row["record_json"])

    async def get_aggregates(
        self,
        *,
        window: Literal["all", "session", "today"] = "all",
        daily_cap_usd: float | None = None,
        inr_per_usd: float = 92.29,
    ) -> ReplayAggregates:
        if window not in {"all", "session", "today"}:
            raise ValueError(f"Unsupported aggregate window: {window}")
        where_sql = ""
        parameters: tuple[str, ...] = ()
        if window == "session":
            where_sql = " WHERE created_at >= ?"
            parameters = (self._session_started_at.isoformat(),)
        elif window == "today":
            today_start = datetime.now(timezone.utc).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            where_sql = " WHERE created_at >= ?"
            parameters = (today_start.isoformat(),)

        async with self._read_connection() as connection:
            cursor = await connection.execute(
                f"""
                SELECT COUNT(*) AS total_runs,
                       COALESCE(SUM(total_cost_usd), 0.0) AS total_cost,
                       COALESCE(SUM(counterfactual_frontier_usd), 0.0) AS total_frontier,
                       COALESCE(AVG(total_latency_ms), 0.0) AS avg_latency,
                       COALESCE(SUM(escalated), 0) AS escalated_count
                FROM runs{where_sql}
                """,
                parameters,
            )
            totals = await cursor.fetchone()
            await cursor.close()
            cursor = await connection.execute(
                f"SELECT pathway, COUNT(*) AS count FROM runs{where_sql} GROUP BY pathway",
                parameters,
            )
            pathway_rows = await cursor.fetchall()
            await cursor.close()
            cursor = await connection.execute(
                f"SELECT final_model, COUNT(*) AS count FROM runs{where_sql} GROUP BY final_model",
                parameters,
            )
            model_rows = await cursor.fetchall()
            await cursor.close()
            date_key = _today_utc()
            cursor = await connection.execute(
                "SELECT spend_usd FROM cost_ledger WHERE utc_date = ?",
                (date_key,),
            )
            ledger_row = await cursor.fetchone()
            await cursor.close()

        total_runs = int(totals["total_runs"])
        total_cost = float(totals["total_cost"])
        total_frontier = float(totals["total_frontier"])
        escalated_count = int(totals["escalated_count"])
        cap = daily_cap_usd if daily_cap_usd is not None else self.daily_cap_usd
        daily_spend = float(ledger_row["spend_usd"]) if ledger_row else 0.0
        budget = self._budget_values(date_key, daily_spend, cap)
        savings = total_frontier - total_cost
        return ReplayAggregates(
            total_runs=total_runs,
            total_neuroroute_usd=total_cost,
            total_frontier_usd=total_frontier,
            net_savings_usd=savings,
            net_savings_inr=savings * inr_per_usd,
            net_savings_pct=(savings / total_frontier * 100.0)
            if total_frontier > 0
            else 0.0,
            avg_latency_ms=float(totals["avg_latency"]),
            escalation_rate_pct=(
                escalated_count / total_runs * 100.0 if total_runs > 0 else 0.0
            ),
            pathway_counts={
                row["pathway"]: int(row["count"]) for row in pathway_rows
            },
            model_counts={
                row["final_model"]: int(row["count"]) for row in model_rows
            },
            daily_spend_usd=daily_spend,
            daily_cap_usd=cap,
            budget_status=budget.status,
        )

    @staticmethod
    def _budget_values(
        utc_date: str,
        spend: float,
        cap: float,
    ) -> BudgetStatus:
        if cap <= 0 or not math.isfinite(cap):
            status: Literal["ok", "economy_override", "blocked"] = "blocked"
            force_economy = True
            allow_request = False
            utilization_pct = 100.0 if spend > 0 else 0.0
        else:
            ratio = spend / cap
            utilization_pct = ratio * 100.0
            if ratio < 0.80:
                status = "ok"
                force_economy = False
                allow_request = True
            elif ratio < 1.0:
                status = "economy_override"
                force_economy = True
                allow_request = True
            else:
                status = "blocked"
                force_economy = True
                allow_request = False
        return BudgetStatus(
            utc_date=utc_date,
            daily_spend_usd=spend,
            daily_cap_usd=cap,
            utilization_pct=utilization_pct,
            status=status,
            force_economy=force_economy,
            allow_request=allow_request,
        )

    async def save_pareto_eval(
        self,
        eval_id: str,
        summary: dict[str, Any],
    ) -> None:
        summary_json = json.dumps(
            summary,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        async with self._write_connection() as connection:
            await connection.execute(
                """
                INSERT OR REPLACE INTO pareto_evals (eval_id, created_at, summary_json)
                VALUES (?, ?, ?)
                """,
                (eval_id, datetime.now(timezone.utc).isoformat(), summary_json),
            )

    async def get_latest_pareto_eval(self) -> dict[str, Any] | None:
        async with self._read_connection() as connection:
            cursor = await connection.execute(
                """
                SELECT summary_json FROM pareto_evals
                ORDER BY created_at DESC, eval_id DESC
                LIMIT 1
                """
            )
            row = await cursor.fetchone()
            await cursor.close()
        if row is None:
            return None
        summary = json.loads(row["summary_json"])
        if not isinstance(summary, dict):
            raise ValueError("Stored Pareto evaluation summary is not a JSON object")
        return summary


_DB_SINGLETON: TelemetryDB | None = None


def get_db() -> TelemetryDB:
    global _DB_SINGLETON
    if _DB_SINGLETON is None:
        _DB_SINGLETON = TelemetryDB()
    return _DB_SINGLETON
