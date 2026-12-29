"""Deterministic chance, shortest-2D decoy, and OCR/nearest-label baselines."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .tasks import COMPASS_8


def run_chance_baseline(items: list[dict[str, Any]], seed: int = 1234) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    preds: dict[str, Any] = {}
    for it in items:
        iid = it["item_id"]
        if it["answer_type"] == "numeric":
            # Blind midpoint guess inside plausible US elevation range (0..10,000 ft)
            preds[iid] = float(rng.uniform(500.0, 9500.0))
        else:
            choices = it["choices"]
            preds[iid] = str(choices[int(rng.integers(0, len(choices)))])
    return preds


def run_shortest_2d_decoy_baseline(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Always picks the shorter 2D map path on min_ascent_route (0% by construction)."""
    preds: dict[str, Any] = {}
    for it in items:
        if it["task_family"] != "min_ascent_route":
            continue
        d = it["diagnostics"]
        preds[it["item_id"]] = "Route 1" if d["route1_len_m"] < d["route2_len_m"] else "Route 2"
    return preds


def _extract_ocr_elevation_labels(img_path: Path) -> list[tuple[int, int, float]]:
    """Run tesseract TSV on rendered map image and extract candidate elevation numbers (ft)."""
    proc = subprocess.run(
        ["tesseract", str(img_path), "stdout", "--psm", "11", "tsv"],
        capture_output=True,
        text=True,
        check=False,
    )
    pts: list[tuple[int, int, float]] = []
    for line in proc.stdout.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        try:
            conf = float(cols[10])
        except ValueError:
            conf = -1.0
        txt = cols[11].strip().rstrip("T").lstrip("xX+")
        if conf < 40 or not re.fullmatch(r"\d{3,5}", txt):
            continue
        val = float(txt)
        # Skip legend box in top-left (x < 340, y < 95) and implausible elevations (> 15,000 ft)
        x = int(cols[6]) + int(cols[8]) // 2
        y = int(cols[7]) + int(cols[9]) // 2
        if x < 340 and y < 95:
            continue
        if not (100.0 <= val <= 15000.0):
            continue
        pts.append((x, y, val))
    return pts


def _idw_estimate(pts: list[tuple[int, int, float]], x: int, y: int, k: int = 3) -> float | None:
    if not pts:
        return None
    dists = sorted(((math.hypot(px - x, py - y) + 1.0, val) for px, py, val in pts), key=lambda t: t[0])[:k]
    w_sum = sum(1.0 / (d * d) for d, _ in dists)
    return sum((val / (d * d)) for d, val in dists) / w_sum


def run_ocr_nearest_label_baseline(items: list[dict[str, Any]], img_root: Path, workers: int = 8) -> dict[str, Any]:
    """Pure OCR + IDW elevation interpolation baseline (proves text-spotting alone fails)."""
    import concurrent.futures

    def _solve_one(it: dict[str, Any]) -> tuple[str, Any]:
        iid = it["item_id"]
        fam = it["task_family"]
        img_path = img_root / it["image_relpath"]
        pts = _extract_ocr_elevation_labels(img_path)

        if fam == "point_elevation":
            x, y = it["overlays"]["pins"][0]["xy"]
            est = _idw_estimate(pts, x, y, k=3)
            return iid, (round(est, 1) if est is not None else 2500.0)

        if fam == "relative_slope":
            segs = it["overlays"]["segments"]
            g_est = []
            for s in segs:
                z0 = _idw_estimate(pts, s["p0"][0], s["p0"][1], k=2)
                z1 = _idw_estimate(pts, s["p1"][0], s["p1"][1], k=2)
                g_est.append(abs((z1 or 0.0) - (z0 or 0.0)))
            return iid, ("A-B" if g_est[0] >= g_est[1] else "C-D")

        if fam == "water_flow_bearing":
            if len(pts) >= 3:
                arr = np.array(pts, dtype=np.float64)
                A = np.column_stack([arr[:, 0], arr[:, 1], np.ones(len(arr))])
                coef, *_ = np.linalg.lstsq(A, arr[:, 2], rcond=None)
                a, b = float(coef[0]), float(coef[1])
                az = math.degrees(math.atan2(-a, b)) % 360.0
                return iid, COMPASS_8[int(round(az / 45.0)) % 8]
            return iid, "N"

        if fam == "line_of_sight":
            p0 = it["overlays"]["pins"][0]["xy"]
            p1 = it["overlays"]["pins"][1]["xy"]
            z0 = _idw_estimate(pts, p0[0], p0[1], k=2) or 0.0
            z1 = _idw_estimate(pts, p1[0], p1[1], k=2) or 0.0
            xm, ym = (p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2
            zm = _idw_estimate(pts, xm, ym, k=2) or 0.0
            return iid, ("no" if zm > 0.5 * (z0 + z1) + 40.0 else "yes")

        if fam == "landform_class":
            x, y = it["overlays"]["pins"][0]["xy"]
            if len(pts) >= 3:
                med = float(np.median([v for _, _, v in pts]))
                est = _idw_estimate(pts, x, y, k=2) or med
                return iid, ("peak" if est >= med else "valley")
            return iid, "valley"

        if fam == "min_ascent_route":
            ascs = []
            for rt in it["overlays"]["routes"]:
                rpts = rt["points"]
                step = max(1, len(rpts) // 8)
                zs = [_idw_estimate(pts, p[0], p[1], k=2) or 0.0 for p in rpts[::step]]
                ascs.append(sum(max(0.0, zs[i + 1] - zs[i]) for i in range(len(zs) - 1)))
            return iid, ("Route 1" if ascs[0] <= ascs[1] else "Route 2")
        return iid, ""

    preds: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for iid, pred in ex.map(_solve_one, items):
            preds[iid] = pred
    return preds
