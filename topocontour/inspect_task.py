"""Inspect AI evaluation task and deterministic scorer for TopoContour-Bench.

Usage (requires `inspect-ai`):
  inspect eval topocontour/inspect_task.py --model openai/gpt-4o \
    -T parquet=dataset_v1/hf_dataset/data/test-*.parquet -T max_tokens=8192
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .eval_cli import COT_SUFFIX, DEFAULT_MAX_TOKENS, _encode_png_b64, load_records_from_parquet, validate_max_tokens
from .verify import score_item, split_think_trace

DEFAULT_PARQUET = Path(__file__).resolve().parents[1] / "dataset_v1/hf_dataset/data/test-*.parquet"


def build_sample_payload(rec: dict[str, Any], png_bytes: bytes) -> dict[str, Any]:
    """Build a provider-agnostic lossless-PNG Inspect sample payload."""
    b64_png = _encode_png_b64(png_bytes)
    return {
        "id": rec["item_id"],
        "data_uri": f"data:image/png;base64,{b64_png}",
        "prompt": rec["question"] + COT_SUFFIX,
        "target": str(rec["ground_truth"]),
        "metadata": {
            "item_id": rec["item_id"],
            "crop_id": rec["crop_id"],
            "split": rec["split"],
            "state": rec["state"],
            "task_family": rec["task_family"],
            "contour_interval_ft": float(rec["contour_interval_ft"]),
            "answer_type": rec["answer_type"],
            "choices": list(rec["choices"]),
            "ground_truth": rec["ground_truth"],
        },
    }


def score_completion(metadata: dict[str, Any], completion: str, strict_cot: bool = True) -> dict[str, Any]:
    """Score a raw model completion using split_think_trace + topocontour.verify.score_item."""
    reasoning_trace, answer_text = split_think_trace(completion or "")
    res = score_item(metadata, answer_text, strict_cot=strict_cot)
    return {
        **res,
        "answer_text": answer_text,
        "reasoning_trace": reasoning_trace,
    }


def _select_limit_per_family(records: list[dict[str, Any]], limit_per_family: int) -> list[dict[str, Any]]:
    if limit_per_family <= 0:
        return records
    out: list[dict[str, Any]] = []
    for fam in sorted({r["task_family"] for r in records}):
        h_rows = [r for r in records if r["task_family"] == fam and r["split"] == "historical_unshaded"]
        m_rows = [r for r in records if r["task_family"] == fam and r["split"] == "modern_shaded"]
        nh = int(round(limit_per_family * 0.6))
        nm = limit_per_family - nh
        out.extend(h_rows[:nh] + m_rows[:nm])
    return out


try:
    from inspect_ai import Task, task as _inspect_task
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import ChatMessageUser, ContentImage, ContentText, GenerateConfig
    from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer as _inspect_scorer, stderr
    from inspect_ai.solver import TaskState, generate

    @_inspect_scorer(metrics=[accuracy(), stderr()])
    def topocontour_scorer(strict_cot: bool = True):
        async def score(state: TaskState, target: Target) -> Score:
            completion = state.output.completion if state.output else ""
            res = score_completion(state.metadata, completion, strict_cot=strict_cot)
            return Score(
                value=CORRECT if res["correct"] else INCORRECT,
                answer=str(res["parsed"]) if res["parsed"] is not None else "",
                explanation=res["answer_text"][:500],
                metadata={
                    "task_family": state.metadata["task_family"],
                    "split": state.metadata["split"],
                    "err_ft": res.get("err_ft"),
                    "err_ci": res.get("err_ci"),
                    "has_final_answer": res["has_final_answer"],
                    "reasoning_chars": len(res["reasoning_trace"]),
                },
            )

        return score

    @_inspect_task
    def topocontour_bench(
        parquet: str = str(DEFAULT_PARQUET),
        limit_per_family: int = 0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        strict_cot: bool = True,
    ) -> Task:
        max_tokens = validate_max_tokens(max_tokens)
        records, img_bytes = load_records_from_parquet(Path(parquet))
        records = _select_limit_per_family(records, limit_per_family)
        samples: list[Sample] = []
        for rec in records:
            p = build_sample_payload(rec, img_bytes[rec["item_id"]])
            samples.append(
                Sample(
                    id=p["id"],
                    input=[
                        ChatMessageUser(
                            content=[
                                ContentImage(image=p["data_uri"], detail="high"),
                                ContentText(text=p["prompt"]),
                            ]
                        )
                    ],
                    target=p["target"],
                    metadata=p["metadata"],
                )
            )
        return Task(
            dataset=MemoryDataset(samples, name="topocontour-bench"),
            solver=[generate()],
            scorer=topocontour_scorer(strict_cot=strict_cot),
            config=GenerateConfig(temperature=0.0, max_tokens=max_tokens),
        )

except ImportError:

    def topocontour_bench(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        raise ImportError("inspect-ai is required for topocontour_bench(). Install with: uv pip install inspect-ai")
