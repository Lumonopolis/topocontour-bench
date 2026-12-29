"""Deterministic 6-family task generators backed by 3DEP DEM physical geometry."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from .geo import M_TO_FT, TopoCrop

COMPASS_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
EARTH_RADIUS_M = 6_371_000.0
REFRACTION_K = 0.13  # standard terrestrial optical refraction


@dataclass
class TaskSpec:
    item_id: str
    crop_id: str
    split: str
    state: str
    task_family: str
    contour_interval_ft: float
    px_m: float
    question: str
    answer_type: str  # "numeric" | "choice" | "binary"
    choices: list[str]
    ground_truth: Any
    overlays: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _smoothed_dem_and_grad(dem_m: np.ndarray, px_m: float, sigma_m: float = 25.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sigma_px = max(1.0, sigma_m / px_m)
    sm = gaussian_filter(dem_m.astype(np.float64), sigma=sigma_px)
    gy, gx = np.gradient(sm, px_m)
    return sm, gx, gy


def _is_clear_of_text_ink(crop: TopoCrop, x: int, y: int, r: int = 24) -> bool:
    """Keep pin crosshairs off dense printed black/brown elevation digits & labels."""
    rgb = np.asarray(crop.image, dtype=np.float32)
    h, w, _ = rgb.shape
    patch = rgb[max(0, y - r) : min(h, y + r + 1), max(0, x - r) : min(w, x + r + 1)]
    if patch.size == 0:
        return True
    lum = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
    # Heavy printed label text has dark ink clusters; open contour lines stay sparse (< 16%)
    dark_frac = float(np.mean(lum < 145.0))
    return dark_frac < 0.16


def make_point_elevation(crop: TopoCrop, item_id: str, rng: np.random.Generator) -> TaskSpec | None:
    dem_m = crop.dem_m
    h, w = dem_m.shape
    ci = crop.contour_interval_ft
    sm, gx, gy = _smoothed_dem_and_grad(dem_m, crop.px_m, sigma_m=18.0)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    dem_ft = dem_m * M_TO_FT
    z_min_ft, z_max_ft = float(np.nanmin(dem_ft)), float(np.nanmax(dem_ft))
    relief_ft = z_max_ft - z_min_ft
    index_step = 5.0 * ci
    # Require >= 2 distinct index contour levels inside the crop so a human can always read elevation cleanly
    n_idx_bands = int(math.floor(z_max_ft / index_step)) - int(math.ceil(z_min_ft / index_step)) + 1
    if relief_ft < max(140.0, 5.0 * ci) or n_idx_bands < 2:
        return None

    margin = 160
    ys, xs = np.where(
        (slope_deg[margin : h - margin, margin : w - margin] >= 4.0)
        & (slope_deg[margin : h - margin, margin : w - margin] <= 26.0)
        & np.isfinite(dem_m[margin : h - margin, margin : w - margin])
    )
    if len(ys) < 20:
        return None
    order = rng.permutation(len(ys))
    x = y = None
    for idx in order[:200]:
        cy = int(ys[idx]) + margin
        cx = int(xs[idx]) + margin
        if _is_clear_of_text_ink(crop, cx, cy, r=24):
            x, y = cx, cy
            break
    if x is None or y is None:
        idx = int(order[0])
        y = int(ys[idx]) + margin
        x = int(xs[idx]) + margin
    z_ft = round(float(dem_ft[y, x]), 1)
    q = (
        f"This USGS topographic map has a contour interval of {ci:g} feet. "
        f"Estimate the ground elevation at the center of crosshair A in feet. "
        f"Respond with a single number in feet (e.g., 4280)."
    )
    return TaskSpec(
        item_id=item_id,
        crop_id=crop.crop_id,
        split=crop.split,
        state=crop.state,
        task_family="point_elevation",
        contour_interval_ft=ci,
        px_m=crop.px_m,
        question=q,
        answer_type="numeric",
        choices=[],
        ground_truth=z_ft,
        overlays={"pins": [{"label": "A", "xy": [x, y], "color": "magenta"}]},
        diagnostics={
            "slope_deg": round(float(slope_deg[y, x]), 1),
            "crop_relief_ft": round(relief_ft, 1),
            "crop_z_min_ft": round(float(np.nanmin(dem_ft)), 1),
            "crop_z_max_ft": round(float(np.nanmax(dem_ft)), 1),
        },
    )


def _sample_profile(dem_m: np.ndarray, x0: int, y0: int, x1: int, y1: int, n: int = 120) -> np.ndarray:
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    yi = np.clip(np.round(ys).astype(int), 0, dem_m.shape[0] - 1)
    xi = np.clip(np.round(xs).astype(int), 0, dem_m.shape[1] - 1)
    return dem_m[yi, xi].astype(np.float64)


def make_relative_slope(
    crop: TopoCrop,
    item_id: str,
    rng: np.random.Generator,
    target_answer: str,  # "A-B" or "C-D"
) -> TaskSpec | None:
    dem_m = crop.dem_m
    h, w = dem_m.shape
    seg_len_px = 160
    dist_m = seg_len_px * crop.px_m

    candidates = []
    for _ in range(500):
        x0 = int(rng.integers(140, w - 140))
        y0 = int(rng.integers(140, h - 140))
        ang = float(rng.uniform(0, 2 * math.pi))
        x1 = int(round(x0 + seg_len_px * math.cos(ang)))
        y1 = int(round(y0 + seg_len_px * math.sin(ang)))
        if not (110 <= x1 < w - 110 and 110 <= y1 < h - 110):
            continue
        prof = _sample_profile(dem_m, x0, y0, x1, y1, 80)
        if not np.all(np.isfinite(prof)):
            continue
        net_dz = abs(float(prof[-1] - prof[0]))
        total_var = float(np.sum(np.abs(np.diff(prof)))) + 1e-6
        # Require near-monotonic segment so contour density reflects true grade
        if net_dz / total_var < 0.78:
            continue
        grade_pct = 100.0 * net_dz / dist_m
        candidates.append((grade_pct, x0, y0, x1, y1, net_dz))

    if len(candidates) < 10:
        return None
    candidates.sort(key=lambda t: t[0])

    # Pair a steep segment with a gentle segment spaced >= 220 px apart
    steep_pool = candidates[-max(5, len(candidates) // 5) :]
    gentle_pool = candidates[: max(5, len(candidates) // 5)]
    best_pair = None
    for st in reversed(steep_pool):
        for ge in gentle_pool:
            cx_s, cy_s = 0.5 * (st[1] + st[3]), 0.5 * (st[2] + st[4])
            cx_g, cy_g = 0.5 * (ge[1] + ge[3]), 0.5 * (ge[2] + ge[4])
            if math.hypot(cx_s - cx_g, cy_s - cy_g) < 220.0:
                continue
            if (st[0] - ge[0]) >= 8.0 and (st[0] / max(ge[0], 0.5)) >= 1.7:
                best_pair = (st, ge)
                break
        if best_pair:
            break
    if not best_pair:
        return None

    steep, gentle = best_pair
    if target_answer == "A-B":
        ab, cd = steep, gentle
    else:
        ab, cd = gentle, steep

    q = (
        f"This USGS topographic map (contour interval {crop.contour_interval_ft:g} ft) shows two equal-length "
        f"segments: Segment A-B (blue) and Segment C-D (orange). Which segment has the steeper average slope? "
        f"Respond with only 'A-B' or 'C-D'."
    )
    return TaskSpec(
        item_id=item_id,
        crop_id=crop.crop_id,
        split=crop.split,
        state=crop.state,
        task_family="relative_slope",
        contour_interval_ft=crop.contour_interval_ft,
        px_m=crop.px_m,
        question=q,
        answer_type="choice",
        choices=["A-B", "C-D"],
        ground_truth=target_answer,
        overlays={
            "segments": [
                {"labels": ["A", "B"], "p0": [ab[1], ab[2]], "p1": [ab[3], ab[4]], "color": "blue"},
                {"labels": ["C", "D"], "p0": [cd[1], cd[2]], "p1": [cd[3], cd[4]], "color": "orange"},
            ]
        },
        diagnostics={
            "grade_AB_pct": round(ab[0], 1),
            "grade_CD_pct": round(cd[0], 1),
            "dist_m": round(dist_m, 1),
        },
    )


def make_landform_class(
    crop: TopoCrop,
    item_id: str,
    target_class: str,  # "peak" | "saddle" | "valley" | "closed_depression"
) -> TaskSpec | None:
    dem_m = crop.dem_m
    h, w = dem_m.shape
    ci_m = crop.contour_interval_ft / M_TO_FT
    sm = gaussian_filter(dem_m.astype(np.float64), sigma=max(1.5, 12.0 / crop.px_m))
    margin = 160
    r_inner = 40
    r_outer = 75
    angles = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    dx_out = np.round(r_outer * np.cos(angles)).astype(int)
    dy_out = np.round(r_outer * np.sin(angles)).astype(int)

    best_score = -1e9
    best_xy: tuple[int, int] | None = None
    best_diag: dict[str, Any] = {}

    step = 10
    for y in range(margin, h - margin, step):
        for x in range(margin, w - margin, step):
            zc = float(sm[y, x])
            if not np.isfinite(zc):
                continue
            ring = sm[y + dy_out, x + dx_out]
            if not np.all(np.isfinite(ring)):
                continue
            diff = ring - zc  # positive = ring is higher than center

            if target_class == "peak":
                # Local maximum in inner box AND strictly higher than all 16 outer directions
                box = sm[y - r_inner : y + r_inner + 1, x - r_inner : x + r_inner + 1]
                if zc < float(np.nanmax(box)) - 0.5:
                    continue
                min_drop = float(np.min(-diff))
                mean_drop = float(np.mean(-diff))
                if min_drop >= 0.8 * ci_m and mean_drop >= 1.5 * ci_m:
                    sc = min_drop + 0.5 * mean_drop
                    if sc > best_score:
                        best_score = sc
                        best_xy = (x, y)
                        best_diag = {"min_drop_ci": round(min_drop / ci_m, 2), "mean_drop_ci": round(mean_drop / ci_m, 2)}

            elif target_class == "closed_depression":
                # Local minimum in inner box AND surrounded on ALL 16 directions by higher rim
                box = sm[y - r_inner : y + r_inner + 1, x - r_inner : x + r_inner + 1]
                if zc > float(np.nanmin(box)) + 0.5:
                    continue
                min_rim = float(np.min(diff))
                mean_rim = float(np.mean(diff))
                if min_rim >= 0.65 * ci_m and mean_rim >= 1.2 * ci_m:
                    sc = min_rim + 0.5 * mean_rim
                    if sc > best_score:
                        best_score = sc
                        best_xy = (x, y)
                        best_diag = {"min_rim_ci": round(min_rim / ci_m, 2), "mean_rim_ci": round(mean_rim / ci_m, 2)}

            elif target_class == "saddle":
                # Two opposite lobes higher (>= 0.9 CI) AND orthogonal two lobes lower (<= -0.9 CI)
                for k in range(4):
                    hi1 = float(np.mean(diff[[k, (k + 1) % 16]]))
                    hi2 = float(np.mean(diff[[(k + 8) % 16, (k + 9) % 16]]))
                    lo1 = float(np.mean(-diff[[(k + 4) % 16, (k + 5) % 16]]))
                    lo2 = float(np.mean(-diff[[(k + 12) % 16, (k + 13) % 16]]))
                    m_all = min(hi1, hi2, lo1, lo2)
                    if m_all >= 0.9 * ci_m:
                        if m_all > best_score:
                            best_score = m_all
                            best_xy = (x, y)
                            best_diag = {"min_lobe_ci": round(m_all / ci_m, 2)}

            elif target_class == "valley":
                # Two opposite banks strictly higher (>= 1.4 CI), one axis strictly downhill (<= -1.0 CI)
                # and opposite axis uphill (>= +0.8 CI) — unmistakable open stream valley/draw
                for k in range(8):
                    bank1 = float(diff[(k + 4) % 16])
                    bank2 = float(diff[(k + 12) % 16])
                    along1 = float(diff[k])
                    along2 = float(diff[(k + 8) % 16])
                    down_drop = max(-along1, -along2)
                    up_rise = max(along1, along2)
                    if min(bank1, bank2) >= 1.4 * ci_m and down_drop >= 0.9 * ci_m and up_rise >= 0.6 * ci_m:
                        sc = min(bank1, bank2) + down_drop
                        if sc > best_score:
                            best_score = sc
                            best_xy = (x, y)
                            best_diag = {
                                "bank_min_ci": round(min(bank1, bank2) / ci_m, 2),
                                "down_drop_ci": round(down_drop / ci_m, 2),
                            }

    if best_xy is None:
        return None

    # Snap peak/depression to exact local extremum in 15px box for pinpoint visual alignment
    bx, by = best_xy
    if target_class == "peak":
        sub = dem_m[by - 12 : by + 13, bx - 12 : bx + 13]
        dy, dx = np.unravel_index(int(np.nanargmax(sub)), sub.shape)
        bx, by = bx - 12 + int(dx), by - 12 + int(dy)
    elif target_class == "closed_depression":
        sub = dem_m[by - 12 : by + 13, bx - 12 : bx + 13]
        dy, dx = np.unravel_index(int(np.nanargmin(sub)), sub.shape)
        bx, by = bx - 12 + int(dx), by - 12 + int(dy)

    q = (
        f"This USGS topographic map has a contour interval of {crop.contour_interval_ft:g} ft. "
        f"Which landform is centered at crosshair A? Choose one: peak, saddle, valley, closed_depression. "
        f"Respond with only the single label."
    )
    return TaskSpec(
        item_id=item_id,
        crop_id=crop.crop_id,
        split=crop.split,
        state=crop.state,
        task_family="landform_class",
        contour_interval_ft=crop.contour_interval_ft,
        px_m=crop.px_m,
        question=q,
        answer_type="choice",
        choices=["peak", "saddle", "valley", "closed_depression"],
        ground_truth=target_class,
        overlays={"pins": [{"label": "A", "xy": [bx, by], "color": "magenta"}]},
        diagnostics=best_diag,
    )


def _azimuth_to_compass8(az_deg: float) -> tuple[str, float]:
    az = az_deg % 360.0
    idx = int(round(az / 45.0)) % 8
    center = idx * 45.0
    diff = ((az - center + 180.0) % 360.0) - 180.0
    return COMPASS_8[idx], abs(diff)


def make_water_flow_bearing(crop: TopoCrop, item_id: str, rng: np.random.Generator) -> TaskSpec | None:
    dem_m = crop.dem_m
    h, w = dem_m.shape
    ci_m = crop.contour_interval_ft / M_TO_FT
    sm, gx, gy = _smoothed_dem_and_grad(dem_m, crop.px_m, sigma_m=45.0)
    # In image coords: +x = East, +y = South (since row 0 is North)
    # Downhill vector is (-gx, -gy) in (East, South) -> (East = -gx, North = +gy)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    margin = 180
    candidates = []
    for y in range(margin, h - margin, 16):
        for x in range(margin, w - margin, 16):
            if slope_deg[y, x] < 9.0:
                continue
            # Local circular coherence of downhill vector inside r=32 px box
            vx = -gx[y - 32 : y + 33, x - 32 : x + 33]
            vy = gy[y - 32 : y + 33, x - 32 : x + 33]  # +North
            mag = np.hypot(vx, vy) + 1e-9
            ux, uy = vx / mag, vy / mag
            coherence = float(math.hypot(float(np.mean(ux)), float(np.mean(uy))))
            if coherence < 0.93:
                continue
            az_deg = math.degrees(math.atan2(float(np.mean(ux)), float(np.mean(uy)))) % 360.0
            label, off_center = _azimuth_to_compass8(az_deg)
            if off_center > 11.0:
                continue
            # Check downhill ray drops monotonically >= 1.5 CI over 110 px
            rad = math.radians(az_deg)
            x1 = int(round(x + 110 * math.sin(rad)))
            y1 = int(round(y - 110 * math.cos(rad)))
            if not (40 <= x1 < w - 40 and 40 <= y1 < h - 40):
                continue
            prof = _sample_profile(dem_m, x, y, x1, y1, 40)
            drop = float(prof[0] - prof[-1])
            if drop < 1.5 * ci_m:
                continue
            if not _is_clear_of_text_ink(crop, x, y, r=24):
                continue
            candidates.append((coherence * slope_deg[y, x], x, y, label, az_deg, float(slope_deg[y, x]), drop / ci_m))

    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0], reverse=True)
    top_k = candidates[: min(12, len(candidates))]
    pick = top_k[int(rng.integers(0, len(top_k)))]
    _, x, y, label, az_deg, slp, drop_ci = pick
    q = (
        f"North is up on this USGS topographic map (contour interval {crop.contour_interval_ft:g} ft). "
        f"If water flows downhill from crosshair A, which compass direction does it flow initially? "
        f"Choose one: N, NE, E, SE, S, SW, W, NW. Respond with only the compass direction."
    )
    return TaskSpec(
        item_id=item_id,
        crop_id=crop.crop_id,
        split=crop.split,
        state=crop.state,
        task_family="water_flow_bearing",
        contour_interval_ft=crop.contour_interval_ft,
        px_m=crop.px_m,
        question=q,
        answer_type="choice",
        choices=list(COMPASS_8),
        ground_truth=label,
        overlays={"pins": [{"label": "A", "xy": [x, y], "color": "magenta"}]},
        diagnostics={
            "azimuth_deg": round(az_deg, 1),
            "slope_deg": round(slp, 1),
            "drop_110px_ci": round(drop_ci, 2),
        },
    )


def _los_clearance_m(dem_m: np.ndarray, px_m: float, p0: tuple[int, int], p1: tuple[int, int]) -> float:
    n = 300
    prof = _sample_profile(dem_m, p0[0], p0[1], p1[0], p1[1], n)
    total_d = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * px_m
    t = np.linspace(0.0, 1.0, n)
    d1 = t * total_d
    d2 = (1.0 - t) * total_d
    # Straight sightline with 1.7 m eye/target height + Earth curvature & refraction
    sight = (prof[0] + 1.7) * (1.0 - t) + (prof[-1] + 1.7) * t
    curv = (1.0 - REFRACTION_K) * (d1 * d2) / (2.0 * EARTH_RADIUS_M)
    # Positive clearance = sightline is above terrain; negative = blocked by terrain
    clearance = sight - (prof + curv)
    # Exclude immediate 6% endpoints to avoid observer's own footing
    interior = clearance[int(n * 0.06) : int(n * 0.94)]
    return float(np.min(interior))


def make_line_of_sight(
    crop: TopoCrop,
    item_id: str,
    rng: np.random.Generator,
    target_visible: bool,
) -> TaskSpec | None:
    dem_m = crop.dem_m
    h, w = dem_m.shape
    best = None
    best_margin = -1e9
    for _ in range(700):
        x0 = int(rng.integers(120, w - 120))
        y0 = int(rng.integers(120, h - 120))
        x1 = int(rng.integers(120, w - 120))
        y1 = int(rng.integers(120, h - 120))
        dist_px = math.hypot(x1 - x0, y1 - y0)
        if not (340 <= dist_px <= 660):
            continue
        clr = _los_clearance_m(dem_m, crop.px_m, (x0, y0), (x1, y1))
        if target_visible and clr >= 22.0:
            if clr > best_margin:
                best_margin = clr
                best = (x0, y0, x1, y1, clr, dist_px * crop.px_m)
        elif (not target_visible) and clr <= -28.0:
            if -clr > best_margin:
                best_margin = -clr
                best = (x0, y0, x1, y1, clr, dist_px * crop.px_m)

    if best is None:
        return None
    x0, y0, x1, y1, clr, dist_m = best
    ans = "yes" if target_visible else "no"
    q = (
        f"Ignoring trees and buildings, does a standing person at crosshair A have an unobstructed "
        f"terrain line of sight to crosshair B on this USGS topographic map (contour interval "
        f"{crop.contour_interval_ft:g} ft)? Respond with only 'yes' or 'no'."
    )
    return TaskSpec(
        item_id=item_id,
        crop_id=crop.crop_id,
        split=crop.split,
        state=crop.state,
        task_family="line_of_sight",
        contour_interval_ft=crop.contour_interval_ft,
        px_m=crop.px_m,
        question=q,
        answer_type="binary",
        choices=["yes", "no"],
        ground_truth=ans,
        overlays={
            "pins": [
                {"label": "A", "xy": [x0, y0], "color": "blue"},
                {"label": "B", "xy": [x1, y1], "color": "orange"},
            ]
        },
        diagnostics={
            "min_clearance_m": round(clr, 1),
            "dist_m": round(dist_m, 1),
        },
    )


def _path_stats(dem_m: np.ndarray, px_m: float, pts: list[tuple[int, int]]) -> tuple[float, float]:
    # Densify polyline and compute exact 2D length (m) and cumulative elevation gain (ft)
    dist_m = 0.0
    ascent_m = 0.0
    prev_z = float(dem_m[pts[0][1], pts[0][0]])
    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        seg_px = math.hypot(x1 - x0, y1 - y0)
        steps = max(2, int(round(seg_px / 2.0)))
        prof = _sample_profile(dem_m, x0, y0, x1, y1, steps)
        dz = np.diff(prof)
        ascent_m += float(np.sum(np.maximum(0.0, dz)))
        dist_m += seg_px * px_m
        prev_z = float(prof[-1])
    _ = prev_z
    return dist_m, ascent_m * M_TO_FT


def _contour_dijkstra_path(
    dem_m: np.ndarray,
    px_m: float,
    start: tuple[int, int],
    goal: tuple[int, int],
    stride: int = 8,
    ascent_weight: float = 28.0,
) -> list[tuple[int, int]]:
    # Coarse grid Dijkstra penalizing upward climb so route hugs contours around hills/valleys
    h, w = dem_m.shape
    gh, gw = h // stride, w // stride
    sub = gaussian_filter(dem_m.astype(np.float64), sigma=2.0)[stride // 2 :: stride, stride // 2 :: stride][:gh, :gw]
    sx, sy = start[0] // stride, start[1] // stride
    gx, gy = goal[0] // stride, goal[1] // stride
    sx, sy = min(max(sx, 2), gw - 3), min(max(sy, 2), gh - 3)
    gx, gy = min(max(gx, 2), gw - 3), min(max(gy, 2), gh - 3)

    dist = np.full((gh, gw), np.inf, dtype=np.float64)
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    dist[sy, sx] = 0.0
    pq: list[tuple[float, int, int]] = [(0.0, sy, sx)]
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    step_m = stride * px_m

    while pq:
        d, y, x = heapq.heappop(pq)
        if d > dist[y, x]:
            continue
        if y == gy and x == gx:
            break
        z0 = float(sub[y, x])
        for dy, dx, wlen in nbrs:
            ny, nx = y + dy, x + dx
            if not (2 <= ny < gh - 2 and 2 <= nx < gw - 2):
                continue
            z1 = float(sub[ny, nx])
            dz = abs(z1 - z0)
            up = max(0.0, z1 - z0)
            cost = wlen * step_m + ascent_weight * up + 0.35 * ascent_weight * dz
            nd = d + cost
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                parent[(ny, nx)] = (y, x)
                heapq.heappush(pq, (nd, ny, nx))

    if (gy, gx) not in parent:
        return [start, goal]

    rev = [(gy, gx)]
    cur = (gy, gx)
    while cur != (sy, sx):
        cur = parent[cur]
        rev.append(cur)
    rev.reverse()
    raw = [(x * stride + stride // 2, y * stride + stride // 2) for (y, x) in rev]
    raw[0] = start
    raw[-1] = goal
    # Smooth polyline while preserving endpoints
    if len(raw) > 6:
        arr = np.array(raw, dtype=np.float64)
        arr[1:-1, 0] = gaussian_filter(arr[:, 0], sigma=2.0)[1:-1]
        arr[1:-1, 1] = gaussian_filter(arr[:, 1], sigma=2.0)[1:-1]
        raw = [(int(round(px)), int(round(py))) for px, py in arr]
    return raw


def make_min_ascent_route(
    crop: TopoCrop,
    item_id: str,
    rng: np.random.Generator,
    target_route: str,  # "Route 1" or "Route 2"
) -> TaskSpec | None:
    dem_m = crop.dem_m
    h, w = dem_m.shape
    best = None
    best_gain_ratio = 0.0

    for _ in range(120):
        x0 = int(rng.integers(140, w - 140))
        y0 = int(rng.integers(140, h - 140))
        x1 = int(rng.integers(140, w - 140))
        y1 = int(rng.integers(140, h - 140))
        d_px = math.hypot(x1 - x0, y1 - y0)
        if not (300 <= d_px <= 520):
            continue
        direct = [(x0, y0), (x1, y1)]
        d_len, d_asc = _path_stats(dem_m, crop.px_m, direct)
        if d_asc < 260.0:
            continue
        contour_path = _contour_dijkstra_path(dem_m, crop.px_m, (x0, y0), (x1, y1), stride=8, ascent_weight=32.0)
        c_len, c_asc = _path_stats(dem_m, crop.px_m, contour_path)
        # Anti-heuristic requirement: contour path MUST be >= 10% LONGER in 2D map length yet >= 35% & >= 130 ft LESS ascent!
        if c_len < d_len * 1.10 or c_len > d_len * 1.95:
            continue
        if (d_asc - c_asc) < 130.0 or c_asc > d_asc * 0.65:
            continue
        # Ensure paths visually separate cleanly (max lateral deviation >= 45 px)
        vx, vy = (x1 - x0) / d_px, (y1 - y0) / d_px
        max_dev = max(abs((px - x0) * (-vy) + (py - y0) * vx) for px, py in contour_path)
        if max_dev < 45.0:
            continue
        ratio = (d_asc - c_asc) / max(d_asc, 1.0)
        if ratio > best_gain_ratio:
            best_gain_ratio = ratio
            best = (direct, contour_path, d_len, d_asc, c_len, c_asc)

    if best is None:
        return None
    direct, contour_path, d_len, d_asc, c_len, c_asc = best
    if target_route == "Route 1":
        r1, r2 = contour_path, direct
        r1_stats, r2_stats = (c_len, c_asc), (d_len, d_asc)
    else:
        r1, r2 = direct, contour_path
        r1_stats, r2_stats = (d_len, d_asc), (c_len, c_asc)

    q = (
        f"Two hiking routes connect Start A to End B on this USGS topographic map (contour interval "
        f"{crop.contour_interval_ft:g} ft): Route 1 (blue) and Route 2 (orange). "
        f"Which route requires LESS total cumulative elevation gain (uphill climbing) from A to B? "
        f"Respond with only 'Route 1' or 'Route 2'."
    )
    return TaskSpec(
        item_id=item_id,
        crop_id=crop.crop_id,
        split=crop.split,
        state=crop.state,
        task_family="min_ascent_route",
        contour_interval_ft=crop.contour_interval_ft,
        px_m=crop.px_m,
        question=q,
        answer_type="choice",
        choices=["Route 1", "Route 2"],
        ground_truth=target_route,
        overlays={
            "routes": [
                {"name": "Route 1", "points": [[x, y] for x, y in r1], "color": "blue"},
                {"name": "Route 2", "points": [[x, y] for x, y in r2], "color": "orange"},
            ],
            "endpoints": {"A": list(direct[0]), "B": list(direct[-1])},
        },
        diagnostics={
            "route1_len_m": round(r1_stats[0], 1),
            "route1_ascent_ft": round(r1_stats[1], 1),
            "route2_len_m": round(r2_stats[0], 1),
            "route2_ascent_ft": round(r2_stats[1], 1),
            "shorter_2d_is_wrong": True,
        },
    )
