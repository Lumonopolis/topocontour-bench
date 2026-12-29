"""100% deterministic answer parser, task verifier, and metric aggregator."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

import numpy as np

COMPASS_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def split_think_trace(raw: str) -> tuple[str, str]:
    """Separate <think>...</think> reasoning from the final answer text.

    Unclosed <think> tags (token-budget truncation mid-thought) yield an empty answer
    so strict scoring never scrapes partial numbers or choices from truncated reasoning.
    """
    text = (raw or "").strip()
    if not text:
        return "", ""
    traces = [m.group(1).strip() for m in re.finditer(r"<think>(.*?)</think>", text, flags=re.I | re.S)]
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S).strip()
    unclosed = re.search(r"<think>(.*)$", cleaned, flags=re.I | re.S)
    if unclosed:
        traces.append(unclosed.group(1).strip())
        cleaned = cleaned[: unclosed.start()].strip()
    return "\n\n".join(t for t in traces if t), cleaned


def parse_prediction(
    raw: str,
    answer_type: str,
    choices: list[str],
    strict_cot: bool = True,
) -> Any:
    _, text = split_think_trace(raw or "")
    if not text:
        return None
    # If the model followed 'Final answer: <X>', isolate the final answer segment first
    fa_matches = list(re.finditer(r"final\s+answer\s*[:\-]\s*(.+)", text, re.I))
    has_fa = bool(fa_matches)
    if has_fa:
        text = fa_matches[-1].group(1).strip().strip("*`\"' .")
    elif strict_cot and len(text) > 40:
        # Refuse to scrape fallback numbers/choices from truncated or unstructured CoT
        return None
    if answer_type == "numeric":
        # Strip commas in numbers like 4,280
        cleaned = re.sub(r"(\d),(\d{3})", r"\1\2", text)
        nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
        if not nums:
            return None
        # Right after 'Final answer:', the first number is the elevation (avoids trailing parentheticals like '±40 ft')
        # In free-form CoT without 'Final answer:', the final number is the conclusion.
        return float(nums[0] if has_fa else nums[-1])

    low = text.lower()
    # Exact match first
    for ch in choices:
        if low == ch.lower():
            return ch

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tail = lines[-1] if lines else text
    for scope in (tail, text):
        # Collect all choice matches; pick earliest after 'Final answer:', latest in free-form CoT
        hits: list[tuple[int, int, str]] = []
        for ch in choices:
            pat = r"(?<![A-Za-z0-9_-])" + re.escape(ch) + r"(?![A-Za-z0-9_-])"
            for m in re.finditer(pat, scope, flags=re.I):
                hits.append((m.start(), len(ch), ch))
        if hits:
            if has_fa:
                hits.sort(key=lambda t: (t[0], -t[1]))
                return hits[0][2]
            hits.sort(key=lambda t: (t[0], t[1]))
            return hits[-1][2]
        # Handle full compass direction words for water_flow_bearing (e.g., "Southwest" -> "SW")
        if "SW" in choices and "NE" in choices:
            for word, code in (
                ("northeast", "NE"), ("north-east", "NE"), ("north east", "NE"),
                ("northwest", "NW"), ("north-west", "NW"), ("north west", "NW"),
                ("southeast", "SE"), ("south-east", "SE"), ("south east", "SE"),
                ("southwest", "SW"), ("south-west", "SW"), ("south west", "SW"),
                ("north", "N"), ("south", "S"), ("east", "E"), ("west", "W"),
            ):
                if re.search(rf"\b{word}\b", scope, re.I):
                    return code
        # Handle natural synonyms for landform_class
        if "closed_depression" in choices:
            if re.search(r"\b(depression|sinkhole|basin|crater)\b", scope, re.I):
                return "closed_depression"
            if re.search(r"\b(summit|knoll|hilltop|peak)\b", scope, re.I):
                return "peak"
            if re.search(r"\b(pass|col|saddle)\b", scope, re.I):
                return "saddle"
            if re.search(r"\b(valley|draw|ravine|gully|creek|stream)\b", scope, re.I):
                return "valley"
    return None


def score_item(item: dict[str, Any], raw_pred: str | float | None, strict_cot: bool = True) -> dict[str, Any]:
    fam = item["task_family"]
    gt = item["ground_truth"]
    ci = float(item["contour_interval_ft"])

    raw_s = "" if raw_pred is None else str(raw_pred)
    _, answer_s = split_think_trace(raw_s)
    has_fa = bool(re.search(r"final\s+answer\s*[:\-]\s*.+", answer_s, re.I))
    if isinstance(raw_pred, (int, float)) and item["answer_type"] == "numeric":
        pred = float(raw_pred)
    else:
        pred = parse_prediction(answer_s, item["answer_type"], item.get("choices", []), strict_cot=strict_cot)

    if pred is None:
        return {
            "parsed": None,
            "has_final_answer": has_fa,
            "correct": False,
            "err_ft": None,
            "err_ci": None,
            "relaxed_correct": False,
        }

    if fam == "point_elevation":
        err_ft = abs(float(pred) - float(gt))
        err_ci = err_ft / max(ci, 1.0)
        return {
            "parsed": float(pred),
            "has_final_answer": has_fa,
            "correct": err_ci <= 1.0,
            "strict_0_5ci": err_ci <= 0.5,
            "relaxed_2ci": err_ci <= 2.0,
            "err_ft": round(err_ft, 2),
            "err_ci": round(err_ci, 3),
            "relaxed_correct": err_ci <= 2.0,
        }

    if fam == "water_flow_bearing":
        p_idx = COMPASS_8.index(pred)
        g_idx = COMPASS_8.index(gt)
        diff = min((p_idx - g_idx) % 8, (g_idx - p_idx) % 8)
        return {
            "parsed": pred,
            "has_final_answer": has_fa,
            "correct": diff == 0,
            "relaxed_correct": diff <= 1,
            "octant_err": diff,
        }

    ok = str(pred).lower() == str(gt).lower()
    return {"parsed": pred, "has_final_answer": has_fa, "correct": ok, "relaxed_correct": ok}


def aggregate_results(
    items: list[dict[str, Any]],
    preds: dict[str, Any],
    strict_cot: bool = True,
) -> dict[str, Any]:
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_item: list[dict[str, Any]] = []

    for it in items:
        iid = it["item_id"]
        res = score_item(it, preds.get(iid), strict_cot=strict_cot)
        rec = {
            "item_id": iid,
            "task_family": it["task_family"],
            "split": it["split"],
            "ground_truth": it["ground_truth"],
            **res,
        }
        per_item.append(rec)
        by_fam[it["task_family"]].append(rec)
        by_split[it["split"]].append(rec)

    fam_summary: dict[str, Any] = {}
    fam_accs: list[float] = []
    fam_completed_accs: list[float] = []
    for fam, rows in sorted(by_fam.items()):
        acc = float(np.mean([1.0 if r["correct"] else 0.0 for r in rows]))
        parsed_rows = [r for r in rows if r["parsed"] is not None]
        comp_acc = float(np.mean([1.0 if r["correct"] else 0.0 for r in parsed_rows])) if parsed_rows else 0.0
        fam_accs.append(acc)
        fam_completed_accs.append(comp_acc)
        entry: dict[str, Any] = {
            "n": len(rows),
            "n_parsed": len(parsed_rows),
            "accuracy": round(acc, 4),
            "completed_accuracy": round(comp_acc, 4),
            "parse_rate": round(len(parsed_rows) / max(len(rows), 1), 4),
        }
        if fam == "point_elevation":
            errs_ft = [r["err_ft"] for r in rows if r["err_ft"] is not None]
            errs_ci = [r["err_ci"] for r in rows if r["err_ci"] is not None]
            entry["acc_0_5ci"] = round(float(np.mean([1.0 if r.get("strict_0_5ci") else 0.0 for r in rows])), 4)
            entry["acc_1_0ci"] = entry["accuracy"]
            entry["acc_2_0ci"] = round(float(np.mean([1.0 if r.get("relaxed_2ci") else 0.0 for r in rows])), 4)
            entry["mae_ft"] = round(float(np.mean(errs_ft)), 1) if errs_ft else None
            entry["medae_ft"] = round(float(np.median(errs_ft)), 1) if errs_ft else None
            entry["mae_ci"] = round(float(np.mean(errs_ci)), 2) if errs_ci else None
            entry["medae_ci"] = round(float(np.median(errs_ci)), 2) if errs_ci else None
        elif fam == "water_flow_bearing":
            entry["acc_adj_octant"] = round(float(np.mean([1.0 if r["relaxed_correct"] else 0.0 for r in rows])), 4)
        elif fam == "min_ascent_route":
            r1 = sum(1 for r in parsed_rows if r["parsed"] == "Route 1")
            entry["route1_pred_rate"] = round(r1 / max(len(parsed_rows), 1), 4)
        fam_summary[fam] = entry

    split_summary = {
        sp: {
            "n": len(rows),
            "n_parsed": sum(1 for r in rows if r["parsed"] is not None),
            "accuracy": round(float(np.mean([1.0 if r["correct"] else 0.0 for r in rows])), 4),
        }
        for sp, rows in sorted(by_split.items())
    }

    overall_vec = np.array([1.0 if r["correct"] else 0.0 for r in per_item], dtype=np.float64)
    parsed_items = [r for r in per_item if r["parsed"] is not None]
    parse_rate = len(parsed_items) / max(len(per_item), 1)
    fa_rate = float(np.mean([1.0 if r["has_final_answer"] else 0.0 for r in per_item])) if per_item else 0.0
    comp_micro = float(np.mean([1.0 if r["correct"] else 0.0 for r in parsed_items])) if parsed_items else 0.0
    rng = np.random.default_rng(42)
    boots = [float(np.mean(rng.choice(overall_vec, size=len(overall_vec), replace=True))) for _ in range(1000)] if len(overall_vec) else [0.0]
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    fam_vecs = [np.array([1.0 if r["correct"] else 0.0 for r in rows], dtype=np.float64) for _, rows in sorted(by_fam.items()) if rows]
    if fam_vecs:
        macro_boots = [
            float(np.mean([np.mean(rng.choice(v, size=len(v), replace=True)) for v in fam_vecs]))
            for _ in range(1000)
        ]
        m_lo, m_hi = float(np.percentile(macro_boots, 2.5)), float(np.percentile(macro_boots, 97.5))
    else:
        m_lo, m_hi = 0.0, 0.0

    mod_hist_gap = None
    if "modern_shaded" in by_split and "historical_unshaded" in by_split:
        mv = np.array([1.0 if r["correct"] else 0.0 for r in by_split["modern_shaded"]], dtype=np.float64)
        hv = np.array([1.0 if r["correct"] else 0.0 for r in by_split["historical_unshaded"]], dtype=np.float64)
        gap_boots = [
            float(np.mean(rng.choice(mv, size=len(mv), replace=True)) - np.mean(rng.choice(hv, size=len(hv), replace=True)))
            for _ in range(1000)
        ]
        mod_hist_gap = {
            "modern_minus_historical": round(float(np.mean(mv) - np.mean(hv)), 4),
            "ci95": [round(float(np.percentile(gap_boots, 2.5)), 4), round(float(np.percentile(gap_boots, 97.5)), 4)],
        }

    return {
        "n_total": len(per_item),
        "n_parsed": len(parsed_items),
        "overall_parse_rate": round(parse_rate, 4),
        "final_answer_rate": round(fa_rate, 4),
        "macro_accuracy": round(float(np.mean(fam_accs)), 4) if fam_accs else 0.0,
        "macro_ci95": [round(m_lo, 4), round(m_hi, 4)],
        "completed_macro_accuracy": round(float(np.mean(fam_completed_accs)), 4) if fam_completed_accs else 0.0,
        "completed_micro_accuracy": round(comp_micro, 4),
        "micro_accuracy": round(float(np.mean(overall_vec)), 4) if len(overall_vec) else 0.0,
        "micro_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "modern_vs_historical_gap": mod_hist_gap,
        "by_family": fam_summary,
        "by_split": split_summary,
        "per_item": per_item,
    }
