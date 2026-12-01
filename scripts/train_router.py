from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import pickle
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastembed import TextEmbedding
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
FEATURE_NAMES = (
    "HAS_IMAGE",
    "HAS_AUDIO",
    "HAS_PDF",
    "HAS_CODE",
    "HAS_MATH",
    "HAS_URL",
    "NEEDS_FRESHNESS",
    "HIGH_RISK_DOMAIN",
    "IS_SHORT",
    "MULTI_STEP_COUNT",
    "CHAR_LEN_NORM",
    "CORPUS_KEYWORD_HIT",
)
HEAD_NAMES = (
    "reasoning",
    "coding",
    "tool_use",
    "multimodal",
    "needs_rag",
    "needs_verification",
)
SCORE_COLUMNS = (
    "gpt-3.5-turbo-1106",
    "gpt-4-1106-preview",
)
LLMROUTERBENCH_FILES = (
    ".gitattributes",
    "LICENSE",
    "bench-release.tar.gz",
    "download.md",
)
LLMROUTERBENCH_ARCHIVE_BYTES = 1_283_503_080

_CODE_RE = re.compile(
    r"```|\b(?:def|class|function|sql|regex|stack[ -]trace|traceback|"
    r"algorithm|coding|code|python|javascript|typescript|debug(?:ging)?|"
    r"compile|program(?:ming)?)\b",
    re.IGNORECASE,
)
_MATH_RE = re.compile(
    r"\\\(|\\\[|\\begin\{|\\frac|\\sum|\\int|\$[^$]+\$|"
    r"\b(?:equation|integral|eigenvalues?|irr|npv|proof|matrix|"
    r"probability|derivative|arithmetic|calculate|compute|solve|"
    r"statistics|variance|standard deviation|square root)\b|"
    r"(?<!\w)\d+\s*(?:\+|-|\*|/|×|÷|=)\s*\d+",
    re.IGNORECASE,
)
_FRESHNESS_RE = re.compile(
    r"\b(?:today|latest|current|currently|2026|price now|recent news|"
    r"who won|live rate|newest|as of now|this week|this month)\b",
    re.IGNORECASE,
)
_RISK_RE = re.compile(
    r"\b(?:legal|lawyer|medical|medicine|diagnosis|dosage|clinical|"
    r"financial compliance|compliance|security|audit|architecture proof|"
    r"prove the architecture|contract|liability|regulatory|policy risk|"
    r"investment advice|tax advice|privacy breach|high.stakes)\b",
    re.IGNORECASE,
)
_CORPUS_RE = re.compile(
    r"\b(?:vertex\s+ai|cloud\s+run|rbi|sebi|distributed systems postmortem|"
    r"hydra|routerbench|llm routing notes|routing architecture|"
    r"internal knowledge corpus)\b",
    re.IGNORECASE,
)
_STEP_RE = re.compile(
    r"\?|(?:^|\n)\s*\d+[.)]\s+|\b(?:first|second|third|finally|then|next|"
    r"step\s+\d+)\b",
    re.IGNORECASE | re.MULTILINE,
)

_ALLOWED_PICKLE_GLOBALS = {
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "slice"),
    ("numpy.core.numeric", "_frombuffer"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
}


class _RouterBenchUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(f"disallowed pickle global: {module}.{name}")
        return getattr(importlib.import_module(module), name)


def _prompt_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "\n".join(str(part) for part in value if part is not None)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def extract_layer1_features(
    prompt: str,
    *,
    has_image: bool = False,
    has_audio: bool = False,
    has_pdf: bool = False,
) -> np.ndarray:
    code = bool(_CODE_RE.search(prompt))
    math_signal = bool(_MATH_RE.search(prompt))
    freshness = bool(_FRESHNESS_RE.search(prompt))
    risk = bool(_RISK_RE.search(prompt))
    media = has_image or has_audio or has_pdf
    word_count = len(re.findall(r"\b[\w'-]+\b", prompt))
    steps = len(_STEP_RE.findall(prompt))
    features = np.asarray(
        [
            float(has_image),
            float(has_audio),
            float(has_pdf),
            float(code),
            float(math_signal),
            float(bool(re.search(r"https?://\S+", prompt, re.IGNORECASE))),
            float(freshness),
            float(risk),
            float(
                word_count <= 14
                and not (code or math_signal or media or freshness or risk)
            ),
            min(1.0, steps / 4.0),
            min(1.0, len(prompt) / 1500.0),
            float(bool(_CORPUS_RE.search(prompt))),
        ],
        dtype=np.float32,
    )
    if features.shape != (12,) or np.any(features < 0.0) or np.any(features > 1.0):
        raise ValueError("Layer-1 feature vector violated its 12-value bounds")
    return features


def _synthetic_record(
    record_id: str,
    pathway: str,
    prompt: str,
    *,
    reasoning: int = 0,
    coding: int = 0,
    tool_use: int = 0,
    multimodal: int = 0,
    needs_rag: int = 0,
    needs_verification: int = 0,
    has_image: bool = False,
    has_audio: bool = False,
    has_pdf: bool = False,
) -> dict[str, Any]:
    return {
        "id": record_id,
        "pathway": pathway,
        "prompt": prompt,
        "reasoning": reasoning,
        "coding": coding,
        "tool_use": tool_use,
        "multimodal": multimodal,
        "needs_rag": needs_rag,
        "needs_verification": needs_verification,
        "has_image": has_image,
        "has_audio": has_audio,
        "has_pdf": has_pdf,
    }


def generate_synthetic_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    easy_topics = (
        "a bicycle bell",
        "a kitchen timer",
        "a paper bookmark",
        "a houseplant",
        "a raincoat",
        "a bus ticket",
    )
    easy_templates = (
        "What is {topic}?",
        "Give one simple fact about {topic}.",
        "Describe {topic} in a short sentence.",
        "Why might someone use {topic}?",
        "Name one everyday benefit of {topic}.",
        "Suggest a friendly way to introduce {topic}.",
        "Summarize {topic} for a beginner.",
        "What is a common feature of {topic}?",
        "Offer one practical tip about {topic}.",
        "Give a brief example involving {topic}.",
    )
    for topic_index, topic in enumerate(easy_topics):
        for template_index, template in enumerate(easy_templates):
            records.append(
                _synthetic_record(
                    f"easy-{topic_index:02d}-{template_index:02d}",
                    "easy_direct",
                    template.format(topic=topic),
                )
            )

    corpus_topics = (
        "Vertex AI endpoint operations",
        "Cloud Run deployment logs",
        "RBI digital lending guidance",
        "SEBI disclosure policy",
        "a distributed systems postmortem",
        "HyDRA routing architecture",
    )
    corpus_templates = (
        "Use the internal knowledge corpus to summarize the approved guidance for {topic}.",
        "Find the relevant corpus notes and explain the documented boundaries for {topic}.",
        "Compare our internal notes on {topic} and identify the established recommendation.",
        "From the project corpus, list the evidence needed to review {topic}.",
        "Summarize the known failure modes and mitigations for {topic} from our notes.",
        "Retrieve the policy context for {topic} and prepare a concise briefing.",
        "According to our LLM routing notes, explain the trade-offs in {topic}.",
        "Find the source section covering {topic} and extract its key actions.",
        "Use stored operational references to answer a question about {topic}.",
        "Cross-reference the internal documents and outline the rationale for {topic}.",
    )
    for topic_index, topic in enumerate(corpus_topics):
        for template_index, template in enumerate(corpus_templates):
            records.append(
                _synthetic_record(
                    f"rag-{topic_index:02d}-{template_index:02d}",
                    "hybrid_rag",
                    template.format(topic=topic),
                    needs_rag=1,
                )
            )

    computation_topics = (
        "the eigenvalues of a 2 by 2 matrix",
        "the IRR and NPV for a cash-flow series",
        "a probability simulation with a fixed seed",
        "the shortest path in a weighted graph",
        "a matrix multiplication with supplied values",
    )
    computation_templates = (
        "Compute {task} and show the key intermediate steps.",
        "Write Python code to calculate {task} from the supplied data.",
        "Simulate {task} with a reproducible random seed and summarize the result.",
        "Debug this algorithm for {task} and explain the correction.",
        "Calculate {task} and include a short correctness check.",
        "Use a small Python program to verify {task}.",
        "Explain the assumptions before solving {task}.",
        "Return a Python function that evaluates {task}.",
        "Compare two approaches for {task} and justify the result.",
        "Test an implementation of {task} against a simple example.",
    )
    for topic_index, task in enumerate(computation_topics):
        for template_index, template in enumerate(computation_templates):
            prompt = template.format(task=task)
            coding = int(
                any(
                    keyword in prompt.lower()
                    for keyword in ("python", "algorithm", "implementation")
                )
            )
            records.append(
                _synthetic_record(
                    f"python-{topic_index:02d}-{template_index:02d}",
                    "python_sandbox",
                    prompt,
                    reasoning=1,
                    coding=coding,
                    tool_use=1,
                )
            )

    freshness_topics = (
        "Gemini model pricing",
        "Cloud Run regional availability",
        "the RBI repo rate",
        "the latest Python release",
        "major AI model launches",
    )
    freshness_templates = (
        "Find the latest 2026 information about {topic} and cite its publication date.",
        "Check today's {topic} and report the current value from a live source.",
        "Search recent news about {topic} and summarize the newest confirmed development.",
        "Who won the latest update in {topic}? Verify the result with a current source.",
        "Compare today's {topic} with the recent trend using live information.",
        "Look up current details for {topic}; distinguish confirmed facts from estimates.",
        "Find the newest release notes for {topic} and summarize what changed.",
        "Report the price now for {topic} and state when the source was checked.",
    )
    for topic_index, topic in enumerate(freshness_topics):
        for template_index, template in enumerate(freshness_templates):
            records.append(
                _synthetic_record(
                    f"freshness-{topic_index:02d}-{template_index:02d}",
                    "live_freshness_search",
                    template.format(topic=topic),
                    tool_use=1,
                )
            )

    image_topics = (
        "sales chart",
        "invoice",
        "network diagram",
        "dashboard screenshot",
        "handwritten form",
    )
    image_templates = (
        "Inspect the attached image of the {item} and summarize its main details.",
        "Read the axes in the attached {item} and explain the visible trend.",
        "Review the supplied {item} image and identify any obvious discrepancy.",
        "Describe the layout and key labels in the attached {item}.",
        "Extract the important values shown in this {item} image.",
        "Compare the visible entries in the attached {item} and state the difference.",
    )
    for topic_index, item in enumerate(image_topics):
        for template_index, template in enumerate(image_templates):
            records.append(
                _synthetic_record(
                    f"image-{topic_index:02d}-{template_index:02d}",
                    "native_multimodal",
                    template.format(item=item),
                    multimodal=1,
                    has_image=True,
                )
            )

    audio_topics = (
        "the delivery date",
        "the support request",
        "the meeting decision",
        "the travel arrangement",
        "the product feedback",
    )
    audio_templates = (
        "Transcribe the attached audio and summarize the speaker's request about {topic}.",
        "Listen to the voice note and identify the key decision regarding {topic}.",
        "Convert the supplied recording about {topic} into a concise action list.",
        "Transcribe the audio and explain the speaker's intent concerning {topic}.",
    )
    for topic_index, topic in enumerate(audio_topics):
        for template_index, template in enumerate(audio_templates):
            records.append(
                _synthetic_record(
                    f"audio-{topic_index:02d}-{template_index:02d}",
                    "native_multimodal",
                    template.format(topic=topic),
                    multimodal=1,
                    has_audio=True,
                )
            )

    high_risk_topics = (
        "a medical dosage recommendation",
        "a legal contract clause with liability",
        "a financial compliance report",
        "a security audit finding",
        "an architecture proof about fault tolerance",
    )
    high_risk_templates = (
        "Check this {case} for hidden assumptions and explain what must be verified.",
        "Assess whether the conclusion about {case} follows from the stated evidence.",
        "Identify an adversarial trap in this {case} and justify your reasoning.",
        "Review the risks in {case} before anyone relies on the conclusion.",
        "Test the claim about {case} against a counterexample and explain the result.",
        "Separate verified facts from unsupported claims in this {case}.",
        "Give a careful step-by-step analysis of {case} and flag uncertainty.",
        "Determine whether independent expert review is needed for {case}.",
    )
    for topic_index, case in enumerate(high_risk_topics):
        for template_index, template in enumerate(high_risk_templates):
            records.append(
                _synthetic_record(
                    f"high-risk-{topic_index:02d}-{template_index:02d}",
                    "high_stakes_adversarial",
                    template.format(case=case),
                    reasoning=1,
                    needs_verification=1,
                )
            )

    if len(records) != 300 or len({record["prompt"] for record in records}) != 300:
        raise ValueError("Synthetic generation must produce 300 unique prompts")
    for record in records:
        if any(record[head] not in {0, 1} for head in HEAD_NAMES):
            raise ValueError(f"Synthetic labels must be binary: {record['id']}")
    return records


def _write_synthetic_records(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_routerbench(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}; download with hf_hub_download into data/raw first"
        )
    with path.open("rb") as stream:
        frame = _RouterBenchUnpickler(stream).load()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("routerbench_0shot.pkl did not contain a pandas DataFrame")
    required = {"prompt", "eval_name", *SCORE_COLUMNS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"RouterBench is missing required columns: {sorted(missing)}")
    response_columns = [
        column
        for column in frame.columns
        if str(column).endswith("|model_response")
    ]
    frame.drop(columns=response_columns, inplace=True)
    return frame


def _allocate_stratified_counts(counts: list[int], target: int) -> list[int]:
    if target > sum(counts) or target < len(counts):
        raise ValueError("Requested stratified sample cannot represent every stratum")
    allocated = [1] * len(counts)
    remaining = target - len(counts)
    capacities = np.asarray(counts, dtype=np.int64) - 1
    exact = remaining * capacities / capacities.sum()
    floors = np.floor(exact).astype(np.int64)
    allocated = [base + int(extra) for base, extra in zip(allocated, floors)]
    left = target - sum(allocated)
    order = sorted(
        range(len(counts)),
        key=lambda index: (-(exact[index] - floors[index]), index),
    )
    for index in order:
        if left == 0:
            break
        if allocated[index] < counts[index]:
            allocated[index] += 1
            left -= 1
    if left:
        raise RuntimeError("Could not allocate the requested stratified sample")
    return allocated


def _stratified_routerbench_sample(
    frame: pd.DataFrame, max_samples: int, seed: int
) -> pd.DataFrame:
    groups = list(frame.groupby("eval_name", sort=True, dropna=False))
    target = min(max_samples, len(frame))
    quotas = _allocate_stratified_counts(
        [len(group) for _, group in groups], target
    )
    selected = [
        group.sample(n=quota, random_state=seed + index)
        for index, ((_, group), quota) in enumerate(zip(groups, quotas))
    ]
    return (
        pd.concat(selected, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def _routerbench_labels(row: pd.Series, prompt: str) -> dict[str, int]:
    eval_name = str(row["eval_name"]).lower()
    cheap_score = _number(row[SCORE_COLUMNS[0]])
    strong_score = _number(row[SCORE_COLUMNS[1]])
    if not math.isfinite(cheap_score) or not math.isfinite(strong_score):
        raise ValueError("RouterBench cheap/strong score columns must be numeric")

    hard_benchmark = (
        eval_name in {"grade-school-math", "arc-challenge", "mtbench", "mtbench-math"}
        or eval_name.startswith("mmlu-")
    )
    math_benchmark = (
        "grade-school-math" in eval_name
        or "mathematics" in eval_name
        or "math" in eval_name
        or "statistics" in eval_name
        or "algebra" in eval_name
        or "econometrics" in eval_name
    )
    code_prompt = bool(_CODE_RE.search(prompt)) or any(
        marker in eval_name for marker in ("mbpp", "humaneval", "human-eval")
    )
    retrieval_style = any(
        marker in eval_name for marker in ("retrieval", "search", "knowledge-base")
    ) or bool(
        re.search(
            r"\b(?:retrieve|retrieval|knowledge base|search these documents|"
            r"answer from the provided documents)\b",
            prompt,
            re.IGNORECASE,
        )
    )
    return {
        "reasoning": int(hard_benchmark or strong_score - cheap_score >= 0.25),
        "coding": int(code_prompt),
        "tool_use": int(math_benchmark),
        "multimodal": 0,
        "needs_rag": int(retrieval_style),
        "needs_verification": int(cheap_score < 0.5 and strong_score >= 0.5),
    }


def _label_signature(labels: np.ndarray) -> list[str]:
    signatures = ["".join(str(int(value)) for value in row) for row in labels]
    counts = Counter(signatures)
    return [
        signature if counts[signature] >= 5 else "rare"
        for signature in signatures
    ]


def _embed_prompts(prompts: list[str], cache_dir: Path) -> np.ndarray:
    embedder = TextEmbedding(
        model_name=EMBEDDING_MODEL,
        cache_dir=str(cache_dir),
    )
    print(f"Embedding {len(prompts)} prompts locally on CPU.", flush=True)
    vectors = np.asarray(
        list(embedder.embed(prompts, batch_size=128)),
        dtype=np.float32,
    )
    if vectors.shape != (len(prompts), EMBEDDING_DIM):
        raise ValueError(
            f"Expected embeddings {(len(prompts), EMBEDDING_DIM)}, got {vectors.shape}"
        )
    return vectors


def _model_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"sample_id", "prompt", "eval_name", "oracle_model_to_route_to"}
    return [
        str(column)
        for column in frame.columns
        if column not in excluded
        and not str(column).endswith("|model_response")
        and not str(column).endswith("|total_cost")
        and f"{column}|total_cost" in frame.columns
    ]


def _metric_record(
    scores: np.ndarray,
    costs: np.ndarray,
    indices: np.ndarray,
    cheapest_accuracy: float,
    strongest_cost: float,
    oracle_accuracy: float,
) -> dict[str, float]:
    accuracy = float(np.mean(scores[np.arange(len(indices)), indices]))
    cost = float(np.mean(costs[np.arange(len(indices)), indices]))
    return {
        "avg_acc": accuracy,
        "avg_cost": cost,
        "cost_save_pct": 100.0 * (strongest_cost - cost) / strongest_cost,
        "perf_gain_pct": 100.0 * (accuracy - cheapest_accuracy) / cheapest_accuracy,
        "gap_to_oracle": oracle_accuracy - accuracy,
    }


def _offline_pareto(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    test_router_probabilities: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    models = _model_columns(train_frame)
    if len(models) < 3:
        raise ValueError("RouterBench must provide at least three model outcomes")
    train_scores = np.column_stack(
        [pd.to_numeric(train_frame[model], errors="coerce").to_numpy() for model in models]
    )
    train_costs = np.column_stack(
        [
            pd.to_numeric(train_frame[f"{model}|total_cost"], errors="coerce").to_numpy()
            for model in models
        ]
    )
    if not np.isfinite(train_scores).all() or not np.isfinite(train_costs).all():
        raise ValueError("Training model scores and costs must be finite")

    mean_scores = train_scores.mean(axis=0)
    mean_costs = train_costs.mean(axis=0)
    cheapest_index = int(np.argmin(mean_costs))
    strongest_index = int(np.argmax(mean_scores))
    cost_order = np.argsort(mean_costs)
    middle_index = int(cost_order[len(cost_order) // 2])

    scores = np.column_stack(
        [pd.to_numeric(test_frame[model], errors="coerce").to_numpy() for model in models]
    )
    costs = np.column_stack(
        [
            pd.to_numeric(test_frame[f"{model}|total_cost"], errors="coerce").to_numpy()
            for model in models
        ]
    )
    if not np.isfinite(scores).all() or not np.isfinite(costs).all():
        raise ValueError("Test model scores and costs must be finite")

    best_scores = scores.max(axis=1)
    best_ties = scores == best_scores[:, None]
    oracle_indices = np.where(best_ties, costs, np.inf).argmin(axis=1)
    random_indices = np.random.default_rng(seed).integers(0, len(models), len(scores))
    cheapest_accuracy = float(np.mean(scores[:, cheapest_index]))
    strongest_cost = float(np.mean(costs[:, strongest_index]))
    oracle_accuracy = float(np.mean(best_scores))

    baseline_indices = {
        "Random": random_indices,
        "Cheapest Single": np.full(len(scores), cheapest_index),
        "Strongest Single": np.full(len(scores), strongest_index),
        "Oracle": oracle_indices,
    }
    tolerance_thresholds = {
        "Eco": (0.82, 0.60),
        "Bal": (0.65, 0.45),
        "Perf": (0.48, 0.28),
    }
    demand = np.max(test_router_probabilities, axis=1)
    results: dict[str, Any] = {
        "reference_models": {
            "cheapest_single": models[cheapest_index],
            "middle_cost": models[middle_index],
            "strongest_single": models[strongest_index],
        },
        "metric_definitions": {
            "cost_save_pct": "relative to Strongest Single average cost",
            "perf_gain_pct": "relative to Cheapest Single average accuracy",
            "gap_to_oracle": "Oracle average accuracy minus strategy average accuracy",
        },
        "presets": {},
    }
    for preset, (strong_threshold, middle_threshold) in tolerance_thresholds.items():
        router_indices = np.where(
            demand >= strong_threshold,
            strongest_index,
            np.where(demand >= middle_threshold, middle_index, cheapest_index),
        )
        selections = {
            **baseline_indices,
            "Capability Router": router_indices,
        }
        results["presets"][preset] = {
            "routing_thresholds": {
                "strong": strong_threshold,
                "middle": middle_threshold,
            },
            "strategies": {
                name: _metric_record(
                    scores,
                    costs,
                    indices,
                    cheapest_accuracy,
                    strongest_cost,
                    oracle_accuracy,
                )
                for name, indices in selections.items()
            },
        }
    return results


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train(max_samples: int, seed: int) -> dict[str, Any]:
    if not 6_000 <= max_samples <= 8_000:
        raise ValueError("--max-samples must be between 6000 and 8000")
    settings = get_settings()
    raw_path = ROOT / "data" / "raw" / "routerbench_0shot.pkl"
    routerbench = _load_routerbench(raw_path)
    source_rows = len(routerbench)
    sample = _stratified_routerbench_sample(routerbench, max_samples, seed)
    del routerbench
    gc.collect()
    synthetic = generate_synthetic_records()
    synthetic_path = ROOT / "data" / "synthetic_router_aug.jsonl"
    _write_synthetic_records(synthetic, synthetic_path)

    router_prompts = [_prompt_text(value) for value in sample["prompt"]]
    router_labels = np.asarray(
        [
            [
                _routerbench_labels(row, prompt)[head]
                for head in HEAD_NAMES
            ]
            for (_, row), prompt in zip(sample.iterrows(), router_prompts)
        ],
        dtype=np.uint8,
    )
    synthetic_prompts = [record["prompt"] for record in synthetic]
    synthetic_labels = np.asarray(
        [[record[head] for head in HEAD_NAMES] for record in synthetic],
        dtype=np.uint8,
    )
    router_features = np.vstack(
        [extract_layer1_features(prompt) for prompt in router_prompts]
    )
    synthetic_features = np.vstack(
        [
            extract_layer1_features(
                record["prompt"],
                has_image=record["has_image"],
                has_audio=record["has_audio"],
                has_pdf=record["has_pdf"],
            )
            for record in synthetic
        ]
    )
    settings.fastembed_cache_dir.mkdir(parents=True, exist_ok=True)
    embeddings = _embed_prompts(
        router_prompts + synthetic_prompts,
        settings.fastembed_cache_dir,
    )
    router_embeddings = embeddings[: len(router_prompts)]
    synthetic_embeddings = embeddings[len(router_prompts) :]
    router_x = np.concatenate((router_embeddings, router_features), axis=1)
    synthetic_x = np.concatenate((synthetic_embeddings, synthetic_features), axis=1)
    if router_x.shape[1] != 396 or synthetic_x.shape[1] != 396:
        raise ValueError("Combined feature vectors must have exactly 396 dimensions")

    router_signatures = _label_signature(router_labels)
    router_train_indices, router_test_indices = train_test_split(
        np.arange(len(router_prompts)),
        test_size=0.20,
        random_state=seed,
        stratify=router_signatures,
    )
    pathways = np.asarray([record["pathway"] for record in synthetic])
    synthetic_train_indices, synthetic_test_indices = train_test_split(
        np.arange(len(synthetic)),
        test_size=0.20,
        random_state=seed,
        stratify=pathways,
    )

    all_x = np.concatenate((router_x, synthetic_x), axis=0).astype(np.float32)
    all_y = np.concatenate((router_labels, synthetic_labels), axis=0).astype(np.uint8)
    synthetic_offset = len(router_prompts)
    train_indices = np.concatenate(
        (router_train_indices, synthetic_offset + synthetic_train_indices)
    )
    test_indices = np.concatenate(
        (router_test_indices, synthetic_offset + synthetic_test_indices)
    )
    x_train = all_x[train_indices]
    x_test = all_x[test_indices]
    y_train = all_y[train_indices]
    y_test = all_y[test_indices]

    scaler = StandardScaler()
    scaler.fit(x_train)
    scaler_mean = scaler.mean_.astype(np.float32)
    scaler_std = scaler.scale_.astype(np.float32)
    scaler_std[scaler_std == 0.0] = 1.0
    x_train_scaled = ((x_train - scaler_mean) / scaler_std).astype(np.float32)
    x_test_scaled = ((x_test - scaler_mean) / scaler_std).astype(np.float32)

    estimators: list[LogisticRegression] = []
    for head_index, head in enumerate(HEAD_NAMES):
        if np.unique(y_train[:, head_index]).size != 2:
            raise ValueError(f"Training split for {head} does not contain both classes")
        estimator = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        estimator.fit(x_train_scaled, y_train[:, head_index])
        estimators.append(estimator)

    weights = np.column_stack([estimator.coef_[0] for estimator in estimators]).astype(
        np.float32
    )
    biases = np.asarray(
        [estimator.intercept_[0] for estimator in estimators],
        dtype=np.float32,
    )
    logits = x_test_scaled @ weights + biases
    numpy_probabilities = 1.0 / (1.0 + np.exp(-logits))
    sklearn_probabilities = np.column_stack(
        [estimator.predict_proba(x_test_scaled)[:, 1] for estimator in estimators]
    )
    max_abs_diff = float(np.max(np.abs(numpy_probabilities - sklearn_probabilities)))
    if max_abs_diff >= 1e-5:
        raise AssertionError(
            f"NumPy sigmoid differs from scikit-learn by {max_abs_diff}"
        )

    per_head_metrics: dict[str, dict[str, float]] = {}
    for index, head in enumerate(HEAD_NAMES):
        per_head_metrics[head] = {
            "auroc": float(roc_auc_score(y_test[:, index], numpy_probabilities[:, index])),
            "f1": float(
                f1_score(
                    y_test[:, index],
                    numpy_probabilities[:, index] >= 0.5,
                    zero_division=0,
                )
            ),
        }
    macro_auroc = float(
        np.mean([metrics["auroc"] for metrics in per_head_metrics.values()])
    )

    router_test_local = np.asarray(router_test_indices, dtype=np.int64)
    test_router_probabilities = numpy_probabilities[:0]
    # RouterBench test rows precede the synthetic test rows in test_indices.
    router_test_global = set(int(index) for index in router_test_indices)
    router_test_positions = [
        position
        for position, global_index in enumerate(test_indices)
        if int(global_index) in router_test_global
    ]
    test_router_probabilities = numpy_probabilities[router_test_positions]
    router_train_frame = sample.iloc[router_train_local := np.asarray(
        router_train_indices, dtype=np.int64
    )]
    router_test_frame = sample.iloc[router_test_local]
    offline_pareto = _offline_pareto(
        router_train_frame,
        router_test_frame,
        test_router_probabilities,
        seed,
    )

    weights_path = ROOT / "data" / "artifacts" / "router_weights.npz"
    manifest_path = ROOT / "data" / "artifacts" / "manifest.json"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        weights_path,
        W=weights,
        b=biases,
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
    )
    expected_artifact_dtypes = {
        "W": np.dtype(np.float32),
        "b": np.dtype(np.float32),
        "scaler_mean": np.dtype(np.float32),
        "scaler_std": np.dtype(np.float32),
    }
    with np.load(weights_path) as artifact:
        if set(artifact.files) != set(expected_artifact_dtypes):
            raise ValueError("Weights artifact contains unexpected arrays")
        for name, expected_dtype in expected_artifact_dtypes.items():
            if artifact[name].dtype != expected_dtype:
                raise ValueError(f"{name} must be stored as float32")
    if weights.shape != (396, 6) or biases.shape != (6,):
        raise ValueError("Exported weight shapes do not match the fixed contract")

    head_rates = {
        "train": {
            head: float(y_train[:, index].mean())
            for index, head in enumerate(HEAD_NAMES)
        },
        "test": {
            head: float(y_test[:, index].mean())
            for index, head in enumerate(HEAD_NAMES)
        },
    }
    source_digest = _sha256(raw_path)
    manifest = {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "layer1_feature_names": list(FEATURE_NAMES),
        "head_names": list(HEAD_NAMES),
        "seed": seed,
        "dataset_sources": {
            "routerbench": {
                "repo_id": "withmartian/routerbench",
                "file": "data/raw/routerbench_0shot.pkl",
                "sha256": source_digest,
                "source_rows": int(source_rows),
                "sampled_rows": int(len(sample)),
                "stratified_by": "eval_name",
                "score_columns": list(SCORE_COLUMNS),
            },
            "synthetic": {
                "file": "data/synthetic_router_aug.jsonl",
                "records": len(synthetic),
                "pathway_counts": dict(Counter(record["pathway"] for record in synthetic)),
            },
            "llmrouterbench_optional": {
                "repo_id": "NPULH/LLMRouterBench",
                "files": list(LLMROUTERBENCH_FILES),
                "archive_bytes": LLMROUTERBENCH_ARCHIVE_BYTES,
                "downloaded": False,
                "reason": "The release is a 1.28 GB archive, not a compact summary under 150 MB.",
            },
        },
        "sample_counts": {
            "routerbench_sampled": int(len(sample)),
            "routerbench_train": int(len(router_train_indices)),
            "routerbench_test": int(len(router_test_indices)),
            "synthetic_total": len(synthetic),
            "synthetic_train": int(len(synthetic_train_indices)),
            "synthetic_test": int(len(synthetic_test_indices)),
            "train": int(len(train_indices)),
            "test": int(len(test_indices)),
            "stratification": {
                "routerbench": "multi-head label signature; signatures below 5 merged as rare",
                "synthetic": "pathway",
            },
            "per_head_positive_rates": head_rates,
        },
        "metrics": {
            "per_head": per_head_metrics,
            "macro_auroc": macro_auroc,
            "numpy_vs_sklearn_max_abs_diff": max_abs_diff,
        },
        "offline_pareto": offline_pareto,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"trained rows={len(train_indices)} test_rows={len(test_indices)} "
        f"routerbench_test_rows={len(router_test_indices)} "
        f"synthetic={len(synthetic)}"
    )
    print(f"numpy_vs_sklearn_max_abs_diff: {max_abs_diff:.8g}")
    print(f"macro_auroc: {macro_auroc:.6f}")
    if macro_auroc < 0.78:
        print("WARNING: macro AUROC is below the checkpoint threshold 0.78")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the offline NeuroRoute router.")
    parser.add_argument("--max-samples", type=int, default=8_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args.max_samples, args.seed)


if __name__ == "__main__":
    main()
