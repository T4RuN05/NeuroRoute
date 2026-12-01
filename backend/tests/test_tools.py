from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from google.genai import types

from app.core.model_registry import TIER2_MODEL_ID
from app.core.schemas import TokenUsage
from app.services.vertex_client import VertexClient
from app.tools import python_sandbox
from app.tools.python_sandbox import (
    execute_python_sandbox,
    extract_python_code,
    validate_code_ast,
)
from app.tools.search_grounding import (
    parse_grounding_metadata,
    run_search_grounding,
)


@pytest.mark.asyncio
async def test_sandbox_executes_math_and_finance_code() -> None:
    code = """
import math
import numpy as np

matrix = np.array([[4, 1], [2, 3]], dtype=float)
eigenvalues = sorted(float(value) for value in np.linalg.eigvals(matrix))
cashflows = [-1000, 400, 400, 400]

def npv(rate):
    return sum(value / (1 + rate) ** period
               for period, value in enumerate(cashflows))

low, high = 0.0, 1.0
for _ in range(80):
    midpoint = (low + high) / 2
    if npv(midpoint) > 0:
        low = midpoint
    else:
        high = midpoint

print(f"eigenvalues={eigenvalues}")
print(f"npv_10pct={npv(0.1):.3f}")
print(f"irr={(low + high) / 2:.6f}")
"""
    result = await execute_python_sandbox(code)

    print(result.stdout.strip())
    print(f"sandbox_exit_code={result.exit_code} timed_out={result.timed_out}")
    assert result.allowed is True
    assert result.exit_code == 0
    assert result.timed_out is False
    assert "eigenvalues=[2.0, 5.0]" in result.stdout
    assert "npv_10pct=-5.259" in result.stdout
    assert "irr=0.097010" in result.stdout


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    [
        "import os; os.system('id')",
        "import subprocess; subprocess.run(['whoami'])",
        "open('backend/app/core/config.py').read()",
        "__import__('os').listdir('.')",
        "().__class__.__bases__[0].__subclasses__()",
        "get_globals = globals; get_globals()",
    ],
)
async def test_sandbox_rejects_attack_vectors_without_spawning(
    code: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_if_spawned(*args: Any, **kwargs: Any) -> tuple[bytes, bytes]:
        pytest.fail("Rejected code must not spawn a subprocess")

    monkeypatch.setattr(
        python_sandbox.asyncio,
        "create_subprocess_exec",
        fail_if_spawned,
    )
    result = await execute_python_sandbox(code)

    assert result.allowed is False
    assert result.exit_code == -1
    assert result.timed_out is False
    assert result.rejection_reason


@pytest.mark.asyncio
async def test_sandbox_kills_code_at_timeout() -> None:
    started = time.perf_counter()
    result = await execute_python_sandbox("while True: pass", timeout_seconds=5.0)
    elapsed = time.perf_counter() - started

    print(
        f"sandbox_timeout_elapsed_seconds={elapsed:.2f} "
        f"timed_out={result.timed_out} exit_code={result.exit_code}"
    )
    assert result.timed_out is True
    assert result.exit_code == -9
    assert result.stderr == "Execution timed out after 5.0s"
    assert elapsed < 5.8


def test_extract_python_code_from_markdown_fences() -> None:
    assert (
        extract_python_code("Before\n```python\nprint(1)\n```\nAfter")
        == "print(1)"
    )
    assert extract_python_code("```\nprint(2)\n```") == "print(2)"
    assert extract_python_code("  print(3)  ") == "print(3)"


def test_ast_policy_rejects_oversize_code_and_non_allowlisted_imports() -> None:
    assert validate_code_ast("x = 1" + (" " * 12_000)) == (
        False,
        "Code exceeds the 12000-character limit",
    )
    allowed, reason = validate_code_ast("from os.path import join")
    assert allowed is False
    assert reason == "Import is not allowed: os.path"
    assert validate_code_ast("from numpy.linalg import eigvals") == (True, None)


@pytest.mark.asyncio
async def test_sandbox_truncates_stdout_and_stderr() -> None:
    result = await execute_python_sandbox(
        "print('x' * 20000)\nraise RuntimeError('y' * 9000)"
    )

    assert result.allowed is True
    assert result.exit_code != 0
    assert len(result.stdout) == 16_384
    assert len(result.stderr) == 8_192


@pytest.mark.parametrize(
    "raw_response",
    [
        None,
        SimpleNamespace(candidates=None),
        SimpleNamespace(candidates=[]),
        SimpleNamespace(
            candidates=[SimpleNamespace(grounding_metadata=None)]
        ),
    ],
)
def test_empty_grounding_metadata_is_defensive(raw_response: Any) -> None:
    queries, citations, supports, confidence, grounding_empty = (
        parse_grounding_metadata(raw_response)
    )

    assert queries == []
    assert citations == []
    assert supports == []
    assert confidence == 0.45
    assert grounding_empty is True


def test_grounding_metadata_parses_citations_and_supports() -> None:
    raw_response = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                grounding_metadata=SimpleNamespace(
                    web_search_queries=["current RBI repo rate"],
                    grounding_chunks=[
                        SimpleNamespace(
                            web=SimpleNamespace(
                                title="RBI policy",
                                uri="https://www.rbi.org.in/policy",
                            )
                        )
                    ],
                    grounding_supports=[
                        SimpleNamespace(
                            segment=SimpleNamespace(text="The policy rate is X."),
                            grounding_chunk_indices=[0],
                            confidence_scores=[0.8, 0.6],
                        )
                    ],
                )
            )
        ]
    )

    queries, citations, supports, confidence, grounding_empty = (
        parse_grounding_metadata(raw_response)
    )

    assert queries == ["current RBI repo rate"]
    assert citations[0].title == "RBI policy"
    assert citations[0].url == "https://www.rbi.org.in/policy"
    assert citations[0].domain == "www.rbi.org.in"
    assert supports[0].segment_text == "The policy rate is X."
    assert supports[0].chunk_indices == [0]
    assert supports[0].confidence_scores == [0.8, 0.6]
    assert confidence == 0.7
    assert grounding_empty is False


def test_grounding_without_numeric_scores_uses_fallback_confidence() -> None:
    raw_response = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                grounding_metadata=SimpleNamespace(
                    grounding_chunks=[
                        SimpleNamespace(
                            web=SimpleNamespace(
                                title="RBI policy",
                                uri="https://www.rbi.org.in/policy",
                            )
                        )
                    ],
                    grounding_supports=[],
                )
            )
        ]
    )

    _, citations, _, confidence, grounding_empty = parse_grounding_metadata(
        raw_response
    )

    assert len(citations) == 1
    assert confidence == 0.72
    assert grounding_empty is False


@pytest.mark.asyncio
async def test_search_call_is_search_only_and_plain_text() -> None:
    usage = TokenUsage(
        prompt_tokens=4,
        candidates_tokens=6,
        total_tokens=10,
        cost_usd=0.0001,
    )
    raw_response = SimpleNamespace(candidates=[])

    class FakeVertexClient:
        def __init__(self) -> None:
            self.kwargs: dict[str, Any] = {}

        async def generate_text(
            self,
            model_id: str,
            contents: str,
            **kwargs: Any,
        ) -> Any:
            self.kwargs = kwargs
            assert model_id == TIER2_MODEL_ID
            assert contents == "Search for a current fact"
            return SimpleNamespace(
                text="Grounded answer.",
                usage=usage,
                latency_ms=12,
                location_used="global",
                raw_response=raw_response,
            )

    client: Any = FakeVertexClient()
    result = await run_search_grounding(
        "Search for a current fact",
        vertex_client=client,
    )

    assert result.text == "Grounded answer."
    assert result.model_id == TIER2_MODEL_ID
    assert result.usage == usage
    assert result.grounding_empty is True
    assert client.kwargs["temperature"] == 1.0
    tools = client.kwargs["tools"]
    assert len(tools) == 1
    assert isinstance(tools[0], types.Tool)
    assert isinstance(tools[0].google_search, types.GoogleSearch)
    assert "response_schema" not in client.kwargs
    assert "response_mime_type" not in client.kwargs


@pytest_asyncio.fixture(scope="module")
async def vertex_client() -> Any:
    client = VertexClient()
    try:
        yield client
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_live_google_search_grounding(
    vertex_client: VertexClient,
) -> None:
    result = await run_search_grounding(
        "What is the current RBI repo rate in India as of late 2026? "
        "Answer concisely in 2-3 sentences.",
        vertex_client=vertex_client,
        model_id=TIER2_MODEL_ID,
        thinking_level="LOW",
        max_output_tokens=300,
    )
    print(f"latency_ms={result.latency_ms:.2f}")
    print(f"web_search_queries={result.web_search_queries}")
    print(f"citation_count={len(result.citations)}")
    print(f"grounding_confidence={result.grounding_confidence:.4f}")
    print(f"cost_usd={result.usage.cost_usd:.8f}")

    assert result.text.strip()
    assert len(result.web_search_queries) >= 1
    assert len(result.citations) >= 1
    assert 0.0 <= result.grounding_confidence <= 1.0
    assert result.usage.cost_usd < 0.01
