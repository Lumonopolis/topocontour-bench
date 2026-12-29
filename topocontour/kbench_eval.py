#!/usr/bin/env python3
"""Kaggle Benchmarks SDK (`kaggle_benchmarks==0.6.3+`) adapter for TopoContour-Bench.

Standalone for Kaggle managed CPU cloud runners (`kaggle benchmarks tasks push/run`):
zero `pyarrow`/geospatial build dependencies when reading a stdlib `.zip` bundle
(`zipfile` + `json` + raw lossless PNG bytes), Parquet support for local runs,
`extra_api_params={"max_tokens": 16384}`, top-level `temperature=0`, explicit `<think>`
trace isolation, and deterministic DEM verification.

Build a local stdlib ZIP bundle (uses local pyarrow once):
  python3 -m topocontour.kbench_eval --export-zip _kbench_bundles/pilot5.zip --total-limit 5

CPU-only smoke check with zero pyarrow (zero network, zero quota):
  python3 -m topocontour.kbench_eval --data _kbench_bundles/pilot5.zip --dry-run
"""

# Omit `from __future__ import annotations`: kaggle-benchmarks 0.6.x inspects raw return annotations (`-> bool`).

import argparse
import base64
import glob as _glob
import inspect
import json
from pathlib import Path
from typing import Any
import zipfile

from .verify import aggregate_results, score_item, split_think_trace

COT_SUFFIX = " Think briefly if needed, then end with 'Final answer: <answer>'."
KBENCH_DEFAULT_MAX_TOKENS = 16384
MIN_MAX_TOKENS = 4096
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

DEFAULT_PARQUET = Path(__file__).resolve().parents[1] / "dataset_v1/hf_dataset/data/test-*.parquet"


def validate_max_tokens(max_tokens: int) -> int:
    if int(max_tokens) < MIN_MAX_TOKENS:
        raise ValueError(f"max_tokens={max_tokens} is below minimum {MIN_MAX_TOKENS} (default {KBENCH_DEFAULT_MAX_TOKENS}).")
    return int(max_tokens)


def encode_png_b64(png_bytes: bytes) -> str:
    if not png_bytes.startswith(PNG_SIGNATURE):
        raise ValueError("Expected lossless PNG bytes; lossy image re-encoding is prohibited.")
    return base64.b64encode(png_bytes).decode("ascii")


def load_records_from_zip(zip_path: Path | str) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    """Load TopoContour-Bench records and lossless PNG bytes from a stdlib ZIP bundle (zero pyarrow)."""
    zp = Path(zip_path)
    if not zp.is_file():
        raise FileNotFoundError(f"ZIP bundle not found: {zp}")
    records: list[dict[str, Any]] = []
    img_bytes: dict[str, bytes] = {}
    with zipfile.ZipFile(zp, "r") as zf:
        raw_lines = zf.read("records.jsonl").decode("utf-8").splitlines()
        for ln in raw_lines:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            iid = rec["item_id"]
            png_b = zf.read(f"images/{iid}.png")
            if not png_b.startswith(PNG_SIGNATURE):
                raise ValueError(f"Non-PNG bytes in ZIP bundle for {iid}")
            img_bytes[iid] = png_b
            records.append(rec)
    return records, img_bytes


def load_records_from_parquet(parquet_path: Path | str) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    """Load TopoContour-Bench Parquet shards lazily via pyarrow (local runs only)."""
    import pyarrow.parquet as pq

    p_str = str(parquet_path)
    if any(ch in p_str for ch in "*?["):
        paths = [Path(p) for p in sorted(_glob.glob(p_str))]
    elif Path(p_str).is_dir():
        paths = sorted(Path(p_str).glob("*.parquet"))
    else:
        paths = [Path(p_str)]
    if not paths:
        raise FileNotFoundError(f"No parquet files found for {parquet_path}")

    records: list[dict[str, Any]] = []
    img_bytes: dict[str, bytes] = {}
    for p in paths:
        for row in pq.read_table(p).to_pylist():
            iid = row["item_id"]
            img_bytes[iid] = row["image"]["bytes"]
            records.append(
                {
                    "item_id": iid,
                    "crop_id": row["crop_id"],
                    "split": row["split"],
                    "state": row["state"],
                    "task_family": row["task_family"],
                    "contour_interval_ft": float(row["contour_interval_ft"]),
                    "px_m": float(row["px_m"]),
                    "question": row["question"],
                    "answer_type": row["answer_type"],
                    "choices": list(row["choices"]),
                    "ground_truth": float(row["ground_truth"]) if row["answer_type"] == "numeric" else row["ground_truth"],
                    "paired_source_id": row.get("paired_source_id", ""),
                }
            )
    return records, img_bytes


def load_records(source_path: Path | str) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    """Auto-dispatch stdlib `.zip` bundle (zero pyarrow) or local `.parquet` shards."""
    if str(source_path).lower().endswith(".zip"):
        return load_records_from_zip(source_path)
    return load_records_from_parquet(source_path)


def _select_stratified(records: list[dict[str, Any]], limit_per_family: int = 0, total_limit: int = 0) -> list[dict[str, Any]]:
    selected = records
    if limit_per_family > 0:
        out: list[dict[str, Any]] = []
        for fam in sorted({r["task_family"] for r in records}):
            h_rows = [r for r in records if r["task_family"] == fam and r["split"] == "historical_unshaded"]
            m_rows = [r for r in records if r["task_family"] == fam and r["split"] == "modern_shaded"]
            nh = int(round(limit_per_family * 0.6))
            out.extend(h_rows[:nh] + m_rows[: limit_per_family - nh])
        selected = out
    if total_limit > 0 and len(selected) > total_limit:
        # Round-robin across task families so small bundles like pilot5 span distinct families
        fams = sorted({r["task_family"] for r in selected})
        buckets = {f: [r for r in selected if r["task_family"] == f] for f in fams}
        picked: list[dict[str, Any]] = []
        idx = 0
        while len(picked) < total_limit:
            progressed = False
            for f in fams:
                if len(picked) >= total_limit:
                    break
                if idx < len(buckets[f]):
                    picked.append(buckets[f][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        selected = picked
    return selected


def export_zip_bundle(
    source_path: Path | str,
    out_zip: Path | str,
    limit_per_family: int = 0,
    total_limit: int = 0,
) -> Path:
    """Export a stratified, zero-pyarrow stdlib ZIP bundle (`records.jsonl` + lossless `images/*.png`)."""
    records, img_bytes = load_records(source_path)
    selected = _select_stratified(records, limit_per_family=limit_per_family, total_limit=total_limit)
    zp = Path(out_zip)
    zp.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("records.jsonl", "\n".join(json.dumps(r) for r in selected) + "\n")
        for r in selected:
            iid = r["item_id"]
            png_b = img_bytes[iid]
            if not png_b.startswith(PNG_SIGNATURE):
                raise ValueError(f"Refusing to pack non-PNG image for {iid}")
            zf.writestr(f"images/{iid}.png", png_b)
    return zp


def prepare_kbench_item(rec: dict[str, Any], png_bytes: bytes) -> dict[str, Any]:
    """Prepare one lossless-PNG TopoContour-Bench record for `kaggle_benchmarks`."""
    return {
        "item_id": rec["item_id"],
        "task_family": rec["task_family"],
        "split": rec["split"],
        "contour_interval_ft": float(rec["contour_interval_ft"]),
        "answer_type": rec["answer_type"],
        "choices": list(rec["choices"]),
        "ground_truth": rec["ground_truth"],
        "prompt": rec["question"] + COT_SUFFIX,
        "image_b64_png": encode_png_b64(png_bytes),
    }


def build_kbench_records(
    parquet_path: str | Path = DEFAULT_PARQUET,
    limit_per_family: int = 20,
    total_limit: int = 0,
) -> list[dict[str, Any]]:
    records, img_bytes = load_records(parquet_path)
    records = _select_stratified(records, limit_per_family=limit_per_family, total_limit=total_limit)

    rows: list[dict[str, Any]] = []
    for rec in records:
        item = prepare_kbench_item(rec, img_bytes[rec["item_id"]])
        rows.append(
            {
                "item_id": item["item_id"],
                "task_family": item["task_family"],
                "split": item["split"],
                "image_b64": item["image_b64_png"],
                "image_format": "png",
                "prompt": item["prompt"],
                "record_json": json.dumps(rec),
            }
        )
    return rows


def evaluate_response(item: dict[str, Any], response_text: str, strict_cot: bool = True) -> dict[str, Any]:
    """Split thinking traces and score a raw Kaggle LLM response deterministically."""
    reasoning_trace, answer_text = split_think_trace(response_text or "")
    res = score_item(item, answer_text, strict_cot=strict_cot)
    return {**res, "answer_text": answer_text, "reasoning_trace": reasoning_trace}


def _extract_response_text(resp: Any) -> str:
    if isinstance(resp, str):
        return resp
    if hasattr(resp, "text") and resp.text is not None:
        return str(resp.text)
    if hasattr(resp, "content") and resp.content is not None:
        return str(resp.content)
    return str(resp)


def _prompt_with_budget(
    llm: Any,
    prompt: str,
    img_obj: Any,
    max_tokens: int = KBENCH_DEFAULT_MAX_TOKENS,
    reasoning: str | None = None,
) -> str:
    """Invoke kbench 0.6.3+ llm.prompt with lossless image, extra_api_params={'max_tokens': 16384}, and top-level temperature=0."""
    max_tokens = validate_max_tokens(max_tokens)
    sig = inspect.signature(llm.prompt)
    kwargs: dict[str, Any] = {}
    if "image" in sig.parameters:
        kwargs["image"] = img_obj
    if "temperature" in sig.parameters:
        kwargs["temperature"] = 0
    if "reasoning" in sig.parameters and reasoning is not None:
        kwargs["reasoning"] = reasoning
    if "extra_api_params" in sig.parameters:
        kwargs["extra_api_params"] = {"max_tokens": max_tokens}
    elif "max_tokens" in sig.parameters:
        kwargs["max_tokens"] = max_tokens
    return _extract_response_text(llm.prompt(prompt, **kwargs))


try:
    import kaggle_benchmarks as kbench
    from kaggle_benchmarks.content_types import images as kb_images

    @kbench.task(name="topocontour_bench_item")
    def topocontour_item_task(
        llm: Any,
        item_id: str,
        image_b64: str,
        image_format: str,
        prompt: str,
        record_json: str,
        max_tokens: int = KBENCH_DEFAULT_MAX_TOKENS,
        strict_cot: bool = True,
    ) -> bool:
        """Evaluate one TopoContour-Bench map tile with lossless PNG bytes and exact DEM verification."""
        img_obj = kb_images.from_base64(image_b64, format=image_format)
        with kbench.chats.new(f"topocontour_{item_id}"):
            if "image" not in inspect.signature(llm.prompt).parameters:
                kbench.user.send(img_obj)
            response_text = _prompt_with_budget(llm, prompt, img_obj=img_obj, max_tokens=max_tokens)
        rec = json.loads(record_json)
        scored = evaluate_response(rec, response_text, strict_cot=strict_cot)
        kbench.assertions.assert_true(
            bool(scored["correct"]),
            expectation=f"{item_id} ({rec['task_family']}) expected {rec['ground_truth']}, parsed {scored['parsed']}",
        )
        return bool(scored["correct"])

    @kbench.task(name="topocontour_bench_suite")
    def topocontour_suite_task(
        llm: Any,
        data_path: str = str(DEFAULT_PARQUET),
        limit_per_family: int = 20,
        max_tokens: int = KBENCH_DEFAULT_MAX_TOKENS,
        strict_cot: bool = True,
    ) -> dict:
        max_tokens = validate_max_tokens(max_tokens)
        rows = build_kbench_records(parquet_path=data_path, limit_per_family=limit_per_family)
        records = [json.loads(r["record_json"]) for r in rows]
        preds: dict[str, str] = {}
        for row in rows:
            img_obj = kb_images.from_base64(row["image_b64"], format=row["image_format"])
            with kbench.chats.new(f"topocontour_{row['item_id']}"):
                if "image" not in inspect.signature(llm.prompt).parameters:
                    kbench.user.send(img_obj)
                response_text = _prompt_with_budget(llm, row["prompt"], img_obj=img_obj, max_tokens=max_tokens)
            _, answer_text = split_think_trace(response_text)
            preds[row["item_id"]] = answer_text

        report = aggregate_results(records, preds, strict_cot=strict_cot)
        report["image_format"] = "png_lossless"
        report["max_tokens"] = max_tokens
        return {k: v for k, v in report.items() if k != "per_item"}

except ImportError:
    kbench = None

    def topocontour_item_task(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        raise ImportError("kaggle-benchmarks>=0.6.3 is required. Install or run inside Kaggle Benchmarks.")

    def topocontour_suite_task(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        raise ImportError("kaggle-benchmarks>=0.6.3 is required. Install or run inside Kaggle Benchmarks.")


def _run_dry_run(rows: list[dict[str, Any]], max_tokens: int) -> None:
    validate_max_tokens(max_tokens)
    records = [json.loads(r["record_json"]) for r in rows]
    oracle_preds: dict[str, str] = {}
    trunc_preds: dict[str, str] = {}
    for r, rec in zip(rows, records):
        assert r["image_format"] == "png"
        assert base64.b64decode(r["image_b64"][:24]).startswith(PNG_SIGNATURE)
        gt = rec["ground_truth"]
        raw = f"<think>Draft Final answer: wrong</think>\nFinal answer: {gt}"
        res = evaluate_response(rec, raw, strict_cot=True)
        assert res["correct"] is True and "Draft" in res["reasoning_trace"]
        oracle_preds[rec["item_id"]] = res["answer_text"]
        res_tr = evaluate_response(rec, f"<think>Truncated mid-thought Final answer: {gt}", strict_cot=True)
        assert res_tr["correct"] is False and res_tr["parsed"] is None
        trunc_preds[rec["item_id"]] = res_tr["answer_text"]

    rep_or = aggregate_results(records, oracle_preds, strict_cot=True)
    rep_tr = aggregate_results(records, trunc_preds, strict_cot=True)
    assert rep_or["macro_accuracy"] == 1.0 and rep_tr["overall_parse_rate"] == 0.0
    print(
        f"KBENCH DRY-RUN PASSED (TopoContour-Bench): {len(rows)} items, lossless PNG verified, "
        f"max_tokens={max_tokens}, oracle={rep_or['macro_accuracy']*100:.1f}%, unclosed_think_parse={rep_tr['overall_parse_rate']*100:.1f}%."
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kaggle Benchmarks 0.6.3+ private runner for TopoContour-Bench")
    ap.add_argument("--data", "--parquet", dest="data", default=str(DEFAULT_PARQUET), help="Stdlib .zip bundle (cloud) or local .parquet path")
    ap.add_argument("--export-zip", default="", help="Export a zero-pyarrow stdlib .zip bundle and exit")
    ap.add_argument("--limit-per-family", type=int, default=0)
    ap.add_argument("--total-limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=KBENCH_DEFAULT_MAX_TOKENS)
    ap.add_argument("--models", nargs="+", default=[], help="Kaggle Benchmarks LLM keys (defaults to kbench.llm)")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only verification with zero quota spend")
    args = ap.parse_args(argv)

    if args.export_zip:
        out_p = export_zip_bundle(args.data, args.export_zip, limit_per_family=args.limit_per_family, total_limit=args.total_limit)
        print(f"Exported stdlib ZIP bundle: {out_p} ({out_p.stat().st_size / (1024*1024):.2f} MiB)")
        return 0

    rows = build_kbench_records(parquet_path=args.data, limit_per_family=args.limit_per_family, total_limit=args.total_limit)
    if args.dry_run:
        _run_dry_run(rows, max_tokens=args.max_tokens)
        return 0

    if kbench is None:
        raise SystemExit("kaggle-benchmarks>=0.6.3 is not installed.")

    import pandas as pd

    df = pd.DataFrame(rows)[["item_id", "image_b64", "image_format", "prompt", "record_json"]]
    llm_list = [kbench.llms[m] for m in args.models] if args.models else [kbench.llm]
    results = topocontour_item_task.evaluate(llm=llm_list, evaluation_data=df, on_failure="continue")
    res_df = results.as_dataframe() if hasattr(results, "as_dataframe") else results.completed_runs.as_dataframe()
    print(res_df.groupby("llm")["result"].mean() if "llm" in res_df.columns else res_df["result"].mean())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
