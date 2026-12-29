"""Apache-2.0 reproducible evaluation CLI (topocontour-eval) for VLMs and deterministic baselines."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
from pathlib import Path
import time
import urllib.request
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .baselines import run_chance_baseline, run_ocr_nearest_label_baseline, run_shortest_2d_decoy_baseline
from .verify import aggregate_results, split_think_trace

COT_SUFFIX = " Think briefly if needed, then end with 'Final answer: <answer>'."
DEFAULT_MAX_TOKENS = 8192
MIN_MAX_TOKENS = 4096
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def validate_max_tokens(max_tokens: int) -> int:
    if int(max_tokens) < MIN_MAX_TOKENS:
        raise ValueError(
            f"max_tokens={max_tokens} is below minimum {MIN_MAX_TOKENS}; "
            f"thinking/CoT VLMs truncate prematurely below {MIN_MAX_TOKENS} tokens (default {DEFAULT_MAX_TOKENS})."
        )
    return int(max_tokens)


def load_records_from_parquet(parquet_path: Path) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    import glob as _glob

    p_str = str(parquet_path)
    if any(ch in p_str for ch in "*?["):
        paths = [Path(p) for p in sorted(_glob.glob(p_str))]
    elif parquet_path.is_dir():
        paths = sorted(parquet_path.glob("*.parquet"))
    else:
        paths = [parquet_path]
    if not paths:
        raise FileNotFoundError(f"No parquet files found for {parquet_path}")

    records: list[dict[str, Any]] = []
    img_bytes: dict[str, bytes] = {}
    for p in paths:
        table = pq.read_table(p)
        for row in table.to_pylist():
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
                    "overlays": json.loads(row["overlays_json"]),
                    "diagnostics": json.loads(row["diagnostics_json"]),
                    "paired_source_id": row.get("paired_source_id", ""),
                }
            )
    return records, img_bytes


def _encode_png_b64(png_bytes: bytes) -> str:
    if not png_bytes.startswith(PNG_SIGNATURE):
        raise ValueError("Expected lossless PNG bytes; lossy image re-encoding is prohibited.")
    return base64.b64encode(png_bytes).decode("ascii")


def _extract_message_parts(msg: dict[str, Any]) -> tuple[str, str]:
    content = (msg.get("content") or "").strip()
    api_reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    inline_think, clean_answer = split_think_trace(content)
    reasoning_trace = "\n\n".join(p for p in (api_reasoning, inline_think) if p).strip()
    return clean_answer, reasoning_trace


def _query_openai_compat(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    b64_png: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> tuple[str, str, str]:
    max_tokens = validate_max_tokens(max_tokens)
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
    ).encode("utf-8")
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                d = json.loads(resp.read().decode("utf-8"))
                ch = d["choices"][0]
                msg = ch["message"]
                answer_text, reasoning_trace = _extract_message_parts(msg)
                finish_reason = str(ch.get("finish_reason") or "unknown")
                return answer_text, reasoning_trace, finish_reason
        except Exception as e:
            if attempt == 3:
                return f"__ERR__: {e}", "", "error"
            time.sleep(2.0 * (attempt + 1))
    return "", "", "error"


def eval_vlm(
    parquet_path: Path,
    model: str,
    out_path: Path,
    base_url: str = "https://router.huggingface.co/v1",
    api_key: str = "",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    workers: int = 6,
    limit_per_family: int = 0,
    paired_parquet: Path | None = None,
) -> dict[str, Any]:
    max_tokens = validate_max_tokens(max_tokens)
    if not api_key:
        hf_tok = Path.home() / ".cache/huggingface/token"
        api_key = os.environ.get("HF_TOKEN") or os.environ.get("OPENAI_API_KEY") or (hf_tok.read_text().strip() if hf_tok.exists() else "")
    if not api_key:
        raise RuntimeError("No API key found (set --api-key, HF_TOKEN, or OPENAI_API_KEY).")

    records, img_bytes = load_records_from_parquet(parquet_path)
    if limit_per_family > 0:
        def _stratified_take(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
            if len(pool) <= k:
                return list(pool)
            if pool[0]["answer_type"] == "choice":
                from collections import defaultdict
                by_gt: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for r in pool:
                    by_gt[str(r["ground_truth"])].append(r)
                keys = sorted(by_gt.keys())
                out: list[dict[str, Any]] = []
                idx_map = {key: 0 for key in keys}
                while len(out) < k:
                    progressed = False
                    for key in keys:
                        if len(out) >= k:
                            break
                        if idx_map[key] < len(by_gt[key]):
                            out.append(by_gt[key][idx_map[key]])
                            idx_map[key] += 1
                            progressed = True
                    if not progressed:
                        break
                return out
            idxs = np.linspace(0, len(pool) - 1, k, dtype=int)
            return [pool[int(i)] for i in idxs]

        selected: list[dict[str, Any]] = []
        fams = sorted({r["task_family"] for r in records})
        for fam in fams:
            h_rows = [r for r in records if r["task_family"] == fam and r["split"] == "historical_unshaded"]
            m_rows = [r for r in records if r["task_family"] == fam and r["split"] == "modern_shaded"]
            nh = int(round(limit_per_family * 0.6))
            nm = limit_per_family - nh
            selected.extend(_stratified_take(h_rows, nh) + _stratified_take(m_rows, nm))
        records = selected

    paired_records: list[dict[str, Any]] = []
    if paired_parquet and paired_parquet.exists():
        p_recs, p_bytes = load_records_from_parquet(paired_parquet)
        core_ids = {r["item_id"] for r in records}
        paired_records = [r for r in p_recs if r["paired_source_id"] in core_ids]
        img_bytes.update({r["item_id"]: p_bytes[r["item_id"]] for r in paired_records})

    eval_list = records + paired_records
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out_path.with_suffix(".partial.json")
    raw_preds: dict[str, str] = {}
    reasoning_traces: dict[str, str] = {}
    finish_reasons: dict[str, str] = {}
    for cand in (out_path, partial_path):
        if cand.exists():
            try:
                prev = json.loads(cand.read_text())
                if isinstance(prev, dict) and prev.get("superseded"):
                    continue
                prev_raw = prev.get("raw_preds", prev) if isinstance(prev, dict) else {}
                prev_rt = prev.get("reasoning_traces", {}) if isinstance(prev, dict) else {}
                prev_fr = prev.get("finish_reasons", {}) if isinstance(prev, dict) else {}
                for k, v in prev_raw.items():
                    if isinstance(v, str) and v and not v.startswith("__ERR__"):
                        raw_preds[k] = v
                        if k in prev_rt:
                            reasoning_traces[k] = prev_rt[k]
                        if k in prev_fr:
                            finish_reasons[k] = prev_fr[k]
            except Exception:
                pass

    pending = [r for r in eval_list if r["item_id"] not in raw_preds]
    print(
        f"Evaluating {model} on {len(records)} core + {len(paired_records)} paired toponym_masked = {len(eval_list)} items "
        f"(cached={len(eval_list)-len(pending)}, pending={len(pending)}, max_tokens={max_tokens}, lossless_png=True)...",
        flush=True,
    )

    b64_map = {r["item_id"]: _encode_png_b64(img_bytes[r["item_id"]]) for r in pending}
    t0 = time.time()
    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(_query_openai_compat, base_url, api_key, model, r["question"] + COT_SUFFIX, b64_map[r["item_id"]], max_tokens): r["item_id"]
                for r in pending
            }
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                iid = futs[fut]
                ans_txt, trace_txt, fr = fut.result()
                raw_preds[iid] = ans_txt
                if trace_txt:
                    reasoning_traces[iid] = trace_txt
                finish_reasons[iid] = fr
                if idx % 50 == 0 or idx == len(pending):
                    partial_path.write_text(
                        json.dumps(
                            {
                                "model": model,
                                "raw_preds": raw_preds,
                                "reasoning_traces": reasoning_traces,
                                "finish_reasons": finish_reasons,
                            }
                        )
                    )
                    print(f"  [{model}] {idx}/{len(pending)} pending done ({time.time()-t0:.1f}s)", flush=True)

    elapsed = round(time.time() - t0, 1)
    api_errs = sum(1 for r in eval_list if raw_preds.get(r["item_id"], "").startswith("__ERR__"))
    len_trunc = sum(1 for r in records if finish_reasons.get(r["item_id"]) == "length")
    clean = {k: ("" if v.startswith("__ERR__") else v) for k, v in raw_preds.items()}

    core_rep = aggregate_results(records, clean, strict_cot=True)
    core_rep["model"] = model
    core_rep["elapsed_s"] = elapsed
    core_rep["api_errors"] = api_errs
    core_rep["finish_length_count"] = len_trunc
    core_rep["max_tokens"] = max_tokens
    core_rep["image_format"] = "png_lossless"
    core_rep["harness_standard"] = "lossless_png_split_think_8192"

    if paired_records:
        tm_rep = aggregate_results(paired_records, clean)
        src_ids = {r["paired_source_id"] for r in paired_records}
        unmasked_subset = [r for r in records if r["item_id"] in src_ids]
        unmasked_rep = aggregate_results(unmasked_subset, clean)
        un_map = {r["item_id"]: (1.0 if r["correct"] else 0.0) for r in unmasked_rep["per_item"]}
        mk_map = {r["paired_source_id"]: (1.0 if next(x for x in tm_rep["per_item"] if x["item_id"] == r["item_id"])["correct"] else 0.0) for r in paired_records}
        diffs = np.array([mk_map[sid] - un_map[sid] for sid in sorted(src_ids) if sid in un_map and sid in mk_map], dtype=np.float64)
        rng = np.random.default_rng(42)
        d_boots = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(1000)] if len(diffs) else [0.0]
        core_rep["toponym_control"] = {
            "n_paired": len(diffs),
            "unmasked_hist_acc": unmasked_rep["micro_accuracy"],
            "masked_hist_acc": tm_rep["micro_accuracy"],
            "delta_masked_minus_unmasked": round(float(np.mean(diffs)), 4) if len(diffs) else 0.0,
            "delta_ci95": [round(float(np.percentile(d_boots, 2.5)), 4), round(float(np.percentile(d_boots, 97.5)), 4)],
            "by_family_masked": {k: v["accuracy"] for k, v in tm_rep["by_family"].items()},
        }

    out_path.write_text(
        json.dumps(
            {
                "summary": {k: v for k, v in core_rep.items() if k != "per_item"},
                "report": core_rep,
                "raw_preds": raw_preds,
                "reasoning_traces": reasoning_traces,
                "finish_reasons": finish_reasons,
            },
            indent=2,
        )
    )
    if partial_path.exists() and api_errs == 0:
        partial_path.unlink()
    print(f"\n=== {model} SUMMARY ({elapsed}s, errs={api_errs}) ===")
    print(json.dumps({k: v for k, v in core_rep.items() if k != "per_item"}, indent=2), flush=True)
    return core_rep


def summarize_results_dir(results_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(results_dir.glob("*.json")):
        if p.name.endswith(".partial.json") or "baselines" in p.name:
            continue
        d = json.loads(p.read_text())
        s = d.get("summary", d)
        if d.get("superseded") or s.get("superseded"):
            continue
        if "by_family" not in s:
            continue
        rows.append(s)
    rows.sort(key=lambda r: r["macro_accuracy"], reverse=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(prog="topocontour-eval")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_vlm = sub.add_parser("vlm", help="Evaluate any OpenAI-compatible VLM on TopoContour-Bench Parquet")
    p_vlm.add_argument("--parquet", type=Path, required=True)
    p_vlm.add_argument("--paired-parquet", type=Path, default=None)
    p_vlm.add_argument("--model", type=str, required=True)
    p_vlm.add_argument("--base-url", type=str, default="https://router.huggingface.co/v1")
    p_vlm.add_argument("--api-key", type=str, default="")
    p_vlm.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p_vlm.add_argument("--workers", type=int, default=6)
    p_vlm.add_argument("--limit-per-family", type=int, default=0)
    p_vlm.add_argument("--out", type=Path, required=True)

    p_base = sub.add_parser("baselines", help="Run deterministic chance, shortest-2D, and OCR+IDW baselines")
    p_base.add_argument("--manifest", type=Path, required=True)
    p_base.add_argument("--img-root", type=Path, required=True)
    p_base.add_argument("--out", type=Path, required=True)

    p_sum = sub.add_parser("summarize", help="Aggregate non-superseded JSON eval files into a Markdown leaderboard table")
    p_sum.add_argument("--results-dir", type=Path, required=True)

    p_res = sub.add_parser("rescore", help="Strictly re-score non-superseded VLM JSON files without re-calling APIs")
    p_res.add_argument("--results-dir", type=Path, required=True)
    p_res.add_argument("--exclude-ids-json", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "vlm":
        eval_vlm(
            parquet_path=args.parquet,
            model=args.model,
            out_path=args.out,
            base_url=args.base_url,
            api_key=args.api_key,
            max_tokens=args.max_tokens,
            workers=args.workers,
            limit_per_family=args.limit_per_family,
            paired_parquet=args.paired_parquet,
        )
    elif args.cmd == "baselines":
        records = [json.loads(ln) for ln in args.manifest.read_text().splitlines() if ln.strip()]
        rep = {
            "chance": aggregate_results(records, run_chance_baseline(records)),
            "shortest_2d_on_min_ascent": aggregate_results(
                [r for r in records if r["task_family"] == "min_ascent_route"],
                run_shortest_2d_decoy_baseline(records),
            ),
            "ocr_nearest_label": aggregate_results(records, run_ocr_nearest_label_baseline(records, args.img_root)),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2))
        for k, v in rep.items():
            print(f"{k:28s}: macro={v['macro_accuracy']*100:.1f}% micro={v['micro_accuracy']*100:.1f}% CI95={v['micro_ci95']}")
    elif args.cmd == "rescore":
        excluded: set[str] = set()
        if args.exclude_ids_json and args.exclude_ids_json.exists():
            ex_d = json.loads(args.exclude_ids_json.read_text())
            excluded = set(ex_d.get("replaced_core_ids", []))
        for p in sorted(args.results_dir.glob("*.json")):
            if p.name.endswith(".partial.json") or "baselines" in p.name:
                continue
            d = json.loads(p.read_text())
            if d.get("superseded") or d.get("summary", {}).get("superseded"):
                continue
            raw_preds = d.get("raw_preds", {})
            old_rep = d.get("report", {})
            per = old_rep.get("per_item", [])
            if not per:
                continue
            clean = {k: ("" if str(v).startswith("__ERR__") else str(v)) for k, v in raw_preds.items()}
            manifest_path = args.results_dir.parent / "test_manifest.jsonl"
            m_map = {r["item_id"]: r for r in (json.loads(ln) for ln in manifest_path.read_text().splitlines() if ln.strip())}
            items = []
            for row in per:
                iid = row["item_id"]
                if iid in excluded:
                    continue
                m = m_map.get(iid)
                if m is None:
                    continue
                items.append(
                    {
                        "item_id": iid,
                        "task_family": row["task_family"],
                        "split": row["split"],
                        "contour_interval_ft": float(m["contour_interval_ft"]),
                        "answer_type": m["answer_type"],
                        "choices": m["choices"],
                        "ground_truth": float(row["ground_truth"]) if m["answer_type"] == "numeric" else row["ground_truth"],
                    }
                )
            new_rep = aggregate_results(items, clean, strict_cot=True)
            for meta_k in ("model", "elapsed_s", "api_errors", "max_tokens", "image_format", "harness_standard", "toponym_control"):
                if meta_k in old_rep:
                    new_rep[meta_k] = old_rep[meta_k]
            new_rep["excluded_v1_1_items"] = len(per) - len(items)
            tm_manifest = args.results_dir.parent / "toponym_masked_manifest.jsonl"
            if tm_manifest.exists() and "toponym_control" in old_rep:
                tm_all = [json.loads(ln) for ln in tm_manifest.read_text().splitlines() if ln.strip()]
                eval_core_ids = {it["item_id"] for it in items}
                tm_sub = [r for r in tm_all if r["paired_source_id"] in eval_core_ids and r["item_id"] in clean]
                if tm_sub:
                    tm_items = [
                        {
                            "item_id": r["item_id"],
                            "task_family": r["task_family"],
                            "split": r["split"],
                            "contour_interval_ft": float(r["contour_interval_ft"]),
                            "answer_type": r["answer_type"],
                            "choices": r["choices"],
                            "ground_truth": float(r["ground_truth"]) if r["answer_type"] == "numeric" else r["ground_truth"],
                            "paired_source_id": r["paired_source_id"],
                        }
                        for r in tm_sub
                    ]
                    tm_rep = aggregate_results(tm_items, clean, strict_cot=True)
                    src_ids = {r["paired_source_id"] for r in tm_items}
                    un_rep = aggregate_results([it for it in items if it["item_id"] in src_ids], clean, strict_cot=True)
                    un_map = {r["item_id"]: (1.0 if r["correct"] else 0.0) for r in un_rep["per_item"]}
                    mk_map = {r["paired_source_id"]: (1.0 if next(x for x in tm_rep["per_item"] if x["item_id"] == r["item_id"])["correct"] else 0.0) for r in tm_items}
                    diffs = np.array([mk_map[sid] - un_map[sid] for sid in sorted(src_ids) if sid in un_map and sid in mk_map], dtype=np.float64)
                    rng = np.random.default_rng(42)
                    d_boots = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(1000)] if len(diffs) else [0.0]
                    new_rep["toponym_control"] = {
                        "n_paired": len(diffs),
                        "unmasked_hist_acc": un_rep["micro_accuracy"],
                        "masked_hist_acc": tm_rep["micro_accuracy"],
                        "delta_masked_minus_unmasked": round(float(np.mean(diffs)), 4) if len(diffs) else 0.0,
                        "delta_ci95": [round(float(np.percentile(d_boots, 2.5)), 4), round(float(np.percentile(d_boots, 97.5)), 4)],
                        "by_family_masked": {k: v["accuracy"] for k, v in tm_rep["by_family"].items()},
                    }
            d["summary"] = {k: v for k, v in new_rep.items() if k != "per_item"}
            d["report"] = new_rep
            p.write_text(json.dumps(d, indent=2))
            print(f"Rescored {p.name}: n={new_rep['n_total']} strict_macro={new_rep['macro_accuracy']*100:.1f}% comp_macro={new_rep['completed_macro_accuracy']*100:.1f}% parse={new_rep['overall_parse_rate']*100:.1f}%")
    elif args.cmd == "summarize":
        rows = summarize_results_dir(args.results_dir)
        if not rows:
            print("No active (non-superseded) VLM evaluation results found.")
            return
        print("| Model | Strict Macro (95% CI) | Completed Macro | Parse / FA | `point_elev` (±1 CI / MedAE / MAE) | `rel_slope` | `landform` | `water_flow` | `los` | `min_ascent` (R1%) | Mod / Hist (Δ) | Toponym Δ |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in rows:
            bf = s["by_family"]
            bs = s["by_split"]
            pe = bf["point_elevation"]
            mar = bf["min_ascent_route"]
            mod_a = bs.get("modern_shaded", {}).get("accuracy", 0.0) * 100
            his_a = bs.get("historical_unshaded", {}).get("accuracy", 0.0) * 100
            gap = (s.get("modern_vs_historical_gap") or {}).get("modern_minus_historical", 0.0) * 100
            tm = s.get("toponym_control")
            tm_s = f"{tm['delta_masked_minus_unmasked']*100:+.1f} pts (n={tm['n_paired']})" if tm else "—"
            mci = s.get("macro_ci95", s.get("micro_ci95", [0, 0]))
            r1 = mar.get("route1_pred_rate")
            r1_s = f" ({r1*100:.0f}%)" if r1 is not None else ""
            print(
                f"| `{s['model']}` | **{s['macro_accuracy']*100:.1f}%** ({mci[0]*100:.1f}–{mci[1]*100:.1f}%) | "
                f"{s.get('completed_macro_accuracy', s['macro_accuracy'])*100:.1f}% | "
                f"{s.get('overall_parse_rate', 1.0)*100:.1f}% | "
                f"{pe['accuracy']*100:.1f}% ({pe.get('medae_ft')} / {pe['mae_ft']} ft) | "
                f"{bf['relative_slope']['accuracy']*100:.1f}% | {bf['landform_class']['accuracy']*100:.1f}% | "
                f"{bf['water_flow_bearing']['accuracy']*100:.1f}% | {bf['line_of_sight']['accuracy']*100:.1f}% | "
                f"{mar['accuracy']*100:.1f}%{r1_s} | "
                f"{mod_a:.1f}% / {his_a:.1f}% ({gap:+.1f}) | {tm_s} |"
            )


if __name__ == "__main__":
    main()
