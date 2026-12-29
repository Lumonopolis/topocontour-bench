"""Full-scale 1,500-item + 200 toponym-masked TopoContour-Bench dataset builder & HF Parquet packager."""

from __future__ import annotations

import concurrent.futures
from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from .geo import M_TO_FT, TopoCrop, audit_historical_residual, check_absolute_elevation_sanity, fetch_historical_crop, fetch_modern_crop
from .render import build_contact_sheet, render_task_image
from .tasks import (
    TaskSpec,
    make_landform_class,
    make_line_of_sight,
    make_min_ascent_route,
    make_point_elevation,
    make_relative_slope,
    make_water_flow_bearing,
)
from .toponym import mask_toponyms

WESTERN_40FT_STATES = {"AZ", "CA", "CO", "ID", "MT", "NM", "NV", "OR", "UT", "WA", "WY"}


def detect_modern_contour_interval(crop: TopoCrop) -> tuple[float, float]:
    """Verify exact rendered CI (5, 10, 20, 40, or 80 ft) on a Modern TNM composite via normalized Pearson r.

    Unnormalized correlation SNR can falsely prefer half-CI (e.g. 10 ft on a 20 ft map) because every
    20 ft line is also a 10 ft line. Normalized zero-mean Pearson r penalizes phantom un-inked odd
    half-multiples by sqrt(2) and accurately recovers the true rendered contour interval.
    """
    from scipy.ndimage import gaussian_filter

    rgb = np.asarray(crop.image, dtype=np.float32)
    rr, gg, bb = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    brown = ((rr - bb) > 22.0) & ((rr - gg) > 6.0) & (rr < 210.0) & (bb < 150.0) & (gg > 40.0)
    brown[:110, :380] = False
    ink = gaussian_filter(brown.astype(np.float32), sigma=1.2)

    dem_ft = gaussian_filter(crop.dem_m.astype(np.float64) * M_TO_FT, sigma=1.2)
    gy, gx = np.gradient(dem_ft)
    grad = np.hypot(gx, gy) + 1e-6

    sl = (slice(120, 904), slice(120, 904))
    a = ink[sl] - float(np.mean(ink[sl]))
    anorm = float(np.linalg.norm(a)) + 1e-9

    cand_r: dict[float, float] = {}
    for cand_ci in (80.0, 40.0, 20.0, 10.0, 5.0):
        phase = np.abs(((dem_ft + 0.5 * cand_ci) % cand_ci) - 0.5 * cand_ci)
        tmpl = np.exp(-0.5 * ((phase / grad) / 1.4) ** 2).astype(np.float32)
        t = tmpl[sl] - float(np.mean(tmpl[sl]))
        cand_r[cand_ci] = float(np.sum(a * t) / (anorm * (float(np.linalg.norm(t)) + 1e-9)))

    # Pick highest Pearson r, preferring larger CI on near-ties (within 0.03) on steep cliff walls
    best_ci = max((80.0, 40.0, 20.0, 10.0, 5.0), key=lambda c: cand_r[c])
    best_r = cand_r[best_ci]
    for larger_ci in (80.0, 40.0, 20.0, 10.0):
        if larger_ci > best_ci and cand_r[larger_ci] >= best_r - 0.03:
            best_ci = larger_ci
            best_r = cand_r[larger_ci]
            break

    res = audit_historical_residual(TopoCrop(**{**crop.__dict__, "contour_interval_ft": best_ci}))
    return best_ci, float(res["corr_snr"])


def _load_hist_worker(entry: dict[str, Any], frac: tuple[float, float], suffix: str) -> tuple[TopoCrop | None, dict[str, Any]]:
    qid = f"h_{entry['state'].lower()}_{entry['quad_name'].lower().replace(' ', '_')}_{suffix}"
    fallback = 40.0 if entry["state"] in WESTERN_40FT_STATES else 20.0
    try:
        crop, cmeta = fetch_historical_crop(qid, entry["state"], entry["s3_key"], fallback_ci_ft=fallback, frac_xy=frac)
        res = audit_historical_residual(crop)
        valid_frac = float(np.mean(np.isfinite(crop.dem_m)))
        dem_ft = crop.dem_m * M_TO_FT
        relief_ft = float(np.nanmax(dem_ft) - np.nanmin(dem_ft)) if valid_frac > 0.99 else 0.0
        basic_ok = (
            valid_frac > 0.995
            and round(float(crop.contour_interval_ft), 2) in {5.0, 10.0, 20.0, 40.0, 50.0, 80.0}
            and res["median_err_ci"] is not None
            and res["median_err_ci"] <= 0.75
            and res["corr_snr"] >= 3.0
            and abs(res["dx_px"]) < 24
            and abs(res["dy_px"]) < 24
            and not (res["shift_px"] > 12.0 and res["corr_snr"] < 4.0)
            and relief_ft >= (3.5 * crop.contour_interval_ft if entry.get("karst") else 5.0 * crop.contour_interval_ft)
        )
        abs_ok, abs_meta = check_absolute_elevation_sanity(crop) if basic_ok else (False, {"checked": False})
        keep = basic_ok and abs_ok
        meta = {
            "quad_id": qid,
            "state": entry["state"],
            "karst": bool(entry.get("karst")),
            "parsed_ci_ft": cmeta["parsed_ci_ft"],
            "used_ci_ft": crop.contour_interval_ft,
            "relief_ft": round(relief_ft, 1),
            "abs_elev_ok": abs_ok,
            "abs_elev_meta": abs_meta,
            "keep": keep,
            **res,
        }
        return (crop if keep else None), meta
    except Exception as e:
        return None, {"quad_id": qid, "state": entry["state"], "keep": False, "error": str(e)}


def _load_mod_worker(site_id: str, state: str, lat: float, lon: float) -> tuple[TopoCrop | None, dict[str, Any]]:
    init_ci = 40.0 if state in WESTERN_40FT_STATES else 20.0
    try:
        crop = fetch_modern_crop(site_id, state, lat, lon, contour_interval_ft=init_ci, half_m=1150.0)
        valid_frac = float(np.mean(np.isfinite(crop.dem_m)))
        if valid_frac < 0.995:
            return None, {"crop_id": site_id, "state": state, "keep": False, "reason": "nan_dem"}
        verified_ci, snr = detect_modern_contour_interval(crop)
        crop.contour_interval_ft = verified_ci
        dem_ft = crop.dem_m * M_TO_FT
        relief_ft = float(np.nanmax(dem_ft) - np.nanmin(dem_ft))
        keep = snr >= 5.0 and relief_ft >= 5.0 * verified_ci
        return (crop if keep else None), {
            "crop_id": site_id,
            "state": state,
            "verified_ci_ft": verified_ci,
            "corr_snr": round(snr, 1),
            "relief_ft": round(relief_ft, 1),
            "keep": keep,
        }
    except Exception as e:
        return None, {"crop_id": site_id, "state": state, "keep": False, "error": str(e)}


def save_hf_parquet_sharded(
    records: list[dict[str, Any]],
    out_dir: Path,
    hf_data_dir: Path,
    split_name: str,
    rows_per_shard: int = 375,
) -> list[Path]:
    """Write HF Dataset Parquet shards (<=500 MB each) with embedded PNG bytes and Image() metadata."""
    hf_data_dir.mkdir(parents=True, exist_ok=True)
    for old in hf_data_dir.glob(f"{split_name}-*.parquet"):
        old.unlink()
    n_shards = max(1, math.ceil(len(records) / rows_per_shard))
    written: list[Path] = []
    for idx in range(n_shards):
        chunk = records[idx * rows_per_shard : (idx + 1) * rows_per_shard]
        p = hf_data_dir / f"{split_name}-{idx:05d}-of-{n_shards:05d}.parquet"
        _save_hf_parquet(chunk, out_dir, p)
        written.append(p)
    return written


def _save_hf_parquet(records: list[dict[str, Any]], out_dir: Path, parquet_path: Path) -> None:
    """Package dataset rows with embedded PNG image bytes matching HF datasets Image() struct schema."""
    rows = []
    for r in records:
        img_bytes = (out_dir / r["image_relpath"]).read_bytes()
        rows.append(
            {
                "item_id": r["item_id"],
                "crop_id": r["crop_id"],
                "split": r["split"],
                "state": r["state"],
                "task_family": r["task_family"],
                "contour_interval_ft": float(r["contour_interval_ft"]),
                "px_m": float(r["px_m"]),
                "image": {"bytes": img_bytes, "path": Path(r["image_relpath"]).name},
                "question": r["question"],
                "answer_type": r["answer_type"],
                "choices": list(r["choices"]),
                "ground_truth": str(r["ground_truth"]),
                "overlays_json": json.dumps(r["overlays"]),
                "diagnostics_json": json.dumps(r["diagnostics"]),
                "paired_source_id": str(r.get("paired_source_id", "")),
            }
        )
    image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema(
        [
            ("item_id", pa.string()),
            ("crop_id", pa.string()),
            ("split", pa.string()),
            ("state", pa.string()),
            ("task_family", pa.string()),
            ("contour_interval_ft", pa.float32()),
            ("px_m", pa.float32()),
            ("image", image_type),
            ("question", pa.string()),
            ("answer_type", pa.string()),
            ("choices", pa.list_(pa.string())),
            ("ground_truth", pa.string()),
            ("overlays_json", pa.string()),
            ("diagnostics_json", pa.string()),
            ("paired_source_id", pa.string()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    # Attach Hugging Face datasets feature metadata so `datasets.load_dataset("parquet", ...)` auto-decodes PIL Images!
    hf_meta = {
        "info": {
            "features": {
                "item_id": {"dtype": "string", "_type": "Value"},
                "crop_id": {"dtype": "string", "_type": "Value"},
                "split": {"dtype": "string", "_type": "Value"},
                "state": {"dtype": "string", "_type": "Value"},
                "task_family": {"dtype": "string", "_type": "Value"},
                "contour_interval_ft": {"dtype": "float32", "_type": "Value"},
                "px_m": {"dtype": "float32", "_type": "Value"},
                "image": {"_type": "Image"},
                "question": {"dtype": "string", "_type": "Value"},
                "answer_type": {"dtype": "string", "_type": "Value"},
                "choices": {"feature": {"dtype": "string", "_type": "Value"}, "_type": "Sequence"},
                "ground_truth": {"dtype": "string", "_type": "Value"},
                "overlays_json": {"dtype": "string", "_type": "Value"},
                "diagnostics_json": {"dtype": "string", "_type": "Value"},
                "paired_source_id": {"dtype": "string", "_type": "Value"},
            }
        }
    }
    meta = dict(table.schema.metadata or {})
    meta[b"huggingface"] = json.dumps(hf_meta).encode("utf-8")
    table = table.replace_schema_metadata(meta)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet_path, compression="zstd")


def build_full_dataset(out_dir: Path, seed: int = 20261228, workers: int = 8) -> dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = out_dir / "qa_sheets"
    qa_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    cat_path = Path(__file__).parent / "historical_catalog_28states.json"
    hist_catalog = json.loads(cat_path.read_text())
    print(f"=== 1. Fetching HistoricalTopo crops across {len({r['state'] for r in hist_catalog})} states ({len(hist_catalog)} quads) ===", flush=True)

    # Fetch 2 non-overlapping windows per karst quad and 1-2 windows per non-karst quad
    hist_jobs: list[tuple[dict[str, Any], tuple[float, float], str]] = []
    for idx, entry in enumerate(hist_catalog):
        if entry.get("karst"):
            for w_idx, frac in enumerate([(0.32, 0.36), (0.68, 0.64)]):
                hist_jobs.append((entry, frac, f"k{w_idx}"))
        else:
            fracs = [(0.35, 0.40), (0.65, 0.60)]
            hist_jobs.append((entry, fracs[idx % 2], "w0"))
            if idx % 2 == 0:
                hist_jobs.append((entry, fracs[(idx + 1) % 2], "w1"))

    hist_crops: list[TopoCrop] = []
    hist_karst_crops: list[TopoCrop] = []
    hist_audit_rows: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_load_hist_worker, e, f, s) for e, f, s in hist_jobs]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            crop, meta = fut.result()
            hist_audit_rows.append(meta)
            if crop is not None:
                if meta.get("karst"):
                    hist_karst_crops.append(crop)
                else:
                    hist_crops.append(crop)
            if done_i % 40 == 0 or done_i == len(hist_jobs):
                print(
                    f"  HIST fetched {done_i}/{len(hist_jobs)} | kept_main={len(hist_crops)} kept_karst={len(hist_karst_crops)} ({time.time()-t_start:.1f}s)",
                    flush=True,
                )

    # Sort deterministically by crop_id so generation is 100% reproducible regardless of thread finish order!
    hist_crops.sort(key=lambda c: c.crop_id)
    hist_karst_crops.sort(key=lambda c: c.crop_id)

    # Derive 160+ Modern backcountry sites across all 28 states offset ~4.5 km from verified HistoricalTopo quad centers
    print("\n=== 2. Fetching crisp Modern TNM composite crops across 28 states ===", flush=True)
    mod_jobs: list[tuple[str, str, float, float]] = []
    seen_state_cnt: dict[str, int] = {}
    for crop in hist_crops:
        st = crop.state
        cnt = seen_state_cnt.get(st, 0)
        if cnt >= 8:
            continue
        # Offset +0.038 deg lat / -0.042 deg lon (~4.5 km away -> zero geographic overlap with HistoricalTopo crop)
        lat_m = round(crop.lat_center + (0.038 if cnt % 2 == 0 else -0.038), 5)
        lon_m = round(crop.lon_center + (-0.042 if cnt % 2 == 0 else 0.042), 5)
        mod_jobs.append((f"m_{st.lower()}_{cnt+1:02d}", st, lat_m, lon_m))
        seen_state_cnt[st] = cnt + 1

    mod_crops: list[TopoCrop] = []
    mod_audit_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_load_mod_worker, sid, st, la, lo) for sid, st, la, lo in mod_jobs]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            crop, meta = fut.result()
            mod_audit_rows.append(meta)
            if crop is not None:
                mod_crops.append(crop)
            if done_i % 40 == 0 or done_i == len(mod_jobs):
                print(f"  MOD fetched {done_i}/{len(mod_jobs)} | kept_mod={len(mod_crops)} ({time.time()-t_start:.1f}s)", flush=True)

    mod_crops.sort(key=lambda c: c.crop_id)
    crop_lookup: dict[str, TopoCrop] = {c.crop_id: c for c in (hist_crops + hist_karst_crops + mod_crops)}

    print(
        f"\n=== 3. Generating 1,500 core items (900 HistoricalTopo + 600 Modern TNM) across "
        f"{len({c.state for c in crop_lookup.values()})} states ===",
        flush=True,
    )
    all_specs: list[TaskSpec] = []
    crop_use_count: dict[str, int] = {}

    def emit(spec: TaskSpec, crop: TopoCrop) -> None:
        img_rel = f"images/{spec.item_id}.png"
        rendered = render_task_image(crop.image, spec)
        rendered.save(out_dir / img_rel, optimize=True)
        spec.diagnostics["image_relpath"] = img_rel
        spec.diagnostics["source_ref"] = crop.source_ref
        spec.diagnostics["dem_tiles"] = crop.dem_tiles
        all_specs.append(spec)
        crop_use_count[crop.crop_id] = crop_use_count.get(crop.crop_id, 0) + 1

    def _round_robin(pool: list[TopoCrop], offset: int = 0) -> list[TopoCrop]:
        if not pool:
            return []
        rotated = pool[offset % len(pool) :] + pool[: offset % len(pool)]
        return rotated * 6

    # Target counts (total 1,500: 900 hist + 600 mod)
    # 1. point_elevation: 300 (180 hist + 120 mod)
    c_h = c_m = 0
    for crop in _round_robin(hist_crops, 0):
        if c_h >= 180:
            break
        sp = make_point_elevation(crop, f"pe_h_{c_h+1:03d}", rng)
        if sp:
            emit(sp, crop)
            c_h += 1
    for crop in _round_robin(mod_crops, 0):
        if c_m >= 120:
            break
        sp = make_point_elevation(crop, f"pe_m_{c_m+1:03d}", rng)
        if sp:
            emit(sp, crop)
            c_m += 1
    print(f"  point_elevation: {c_h} hist + {c_m} mod = {c_h + c_m}", flush=True)

    # 2. relative_slope: 250 (150 hist + 100 mod, 50/50 A-B vs C-D)
    c_h = c_m = 0
    for crop in _round_robin(hist_crops, 17):
        if c_h >= 150:
            break
        sp = make_relative_slope(crop, f"rs_h_{c_h+1:03d}", rng, "A-B" if c_h % 2 == 0 else "C-D")
        if sp:
            emit(sp, crop)
            c_h += 1
    for crop in _round_robin(mod_crops, 13):
        if c_m >= 100:
            break
        sp = make_relative_slope(crop, f"rs_m_{c_m+1:03d}", rng, "A-B" if c_m % 2 == 0 else "C-D")
        if sp:
            emit(sp, crop)
            c_m += 1
    print(f"  relative_slope: {c_h} hist + {c_m} mod = {c_h + c_m}", flush=True)

    # 3. landform_class: 250 (150 hist + 100 mod; closed_depression 100% on hachured HistoricalTopo!)
    # Balance: 62 closed_depression (hist) + 63 peak (30h/33m) + 62 saddle (29h/33m) + 63 valley (29h/34m) = 250!
    lf_targets = [
        ("closed_depression", hist_karst_crops, 62, "h"),
        ("peak", hist_crops, 30, "h"),
        ("saddle", hist_crops, 29, "h"),
        ("valley", hist_crops, 29, "h"),
        ("peak", mod_crops, 33, "m"),
        ("saddle", mod_crops, 33, "m"),
        ("valley", mod_crops, 34, "m"),
    ]
    lf_idx = 0
    for cls, pool, need, sp_tag in lf_targets:
        got = 0
        used_cids: set[str] = set()
        for pass_i in range(3):
            for crop in pool:
                if got >= need:
                    break
                if pass_i == 0 and crop.crop_id in used_cids:
                    continue
                lf_idx += 1
                sp = make_landform_class(crop, f"lf_{sp_tag}_{lf_idx:03d}", cls)
                if sp:
                    emit(sp, crop)
                    used_cids.add(crop.crop_id)
                    got += 1
            if got >= need:
                break
        print(f"    landform {cls:18s} ({sp_tag}): {got}/{need}", flush=True)

    # 4. water_flow_bearing: 250 (150 hist + 100 mod)
    c_h = c_m = 0
    for crop in _round_robin(hist_crops, 37):
        if c_h >= 150:
            break
        sp = make_water_flow_bearing(crop, f"wf_h_{c_h+1:03d}", rng)
        if sp:
            emit(sp, crop)
            c_h += 1
    for crop in _round_robin(mod_crops, 29):
        if c_m >= 100:
            break
        sp = make_water_flow_bearing(crop, f"wf_m_{c_m+1:03d}", rng)
        if sp:
            emit(sp, crop)
            c_m += 1
    print(f"  water_flow_bearing: {c_h} hist + {c_m} mod = {c_h + c_m}", flush=True)

    # 5. line_of_sight: 250 (150 hist + 100 mod, 50/50 yes/no)
    c_h = c_m = 0
    for crop in _round_robin(hist_crops, 53):
        if c_h >= 150:
            break
        sp = make_line_of_sight(crop, f"los_h_{c_h+1:03d}", rng, target_visible=(c_h % 2 == 0))
        if sp:
            emit(sp, crop)
            c_h += 1
    for crop in _round_robin(mod_crops, 41):
        if c_m >= 100:
            break
        sp = make_line_of_sight(crop, f"los_m_{c_m+1:03d}", rng, target_visible=(c_m % 2 == 0))
        if sp:
            emit(sp, crop)
            c_m += 1
    print(f"  line_of_sight: {c_h} hist + {c_m} mod = {c_h + c_m}", flush=True)

    # 6. min_ascent_route: 200 (120 hist + 80 mod, 50/50 Route 1 vs Route 2, shorter 2D ALWAYS wrong)
    c_h = c_m = 0
    for crop in _round_robin(hist_crops, 71):
        if c_h >= 120:
            break
        sp = make_min_ascent_route(crop, f"mar_h_{c_h+1:03d}", rng, "Route 1" if c_h % 2 == 0 else "Route 2")
        if sp:
            emit(sp, crop)
            c_h += 1
    for crop in _round_robin(mod_crops, 59):
        if c_m >= 80:
            break
        sp = make_min_ascent_route(crop, f"mar_m_{c_m+1:03d}", rng, "Route 1" if c_m % 2 == 0 else "Route 2")
        if sp:
            emit(sp, crop)
            c_m += 1
    print(f"  min_ascent_route: {c_h} hist + {c_m} mod = {c_h + c_m}", flush=True)

    # === 4. Build 200-item paired toponym_masked control split (across all 6 families on HistoricalTopo!) ===
    print("\n=== 4. Building 200-item paired toponym_masked control split ===", flush=True)
    # Pre-mask unique HistoricalTopo crops once so we don't OCR the same crop twice
    masked_cache: dict[str, tuple[Image.Image, int]] = {}
    families = ["point_elevation", "relative_slope", "landform_class", "water_flow_bearing", "line_of_sight", "min_ascent_route"]
    tm_targets = {"point_elevation": 40, "relative_slope": 32, "landform_class": 32, "water_flow_bearing": 32, "line_of_sight": 32, "min_ascent_route": 32}

    tm_specs: list[dict[str, Any]] = []
    for fam in families:
        need = tm_targets[fam]
        fam_hist = [s for s in all_specs if s.task_family == fam and s.split == "historical_unshaded"]
        # Interleave across ground-truth classes for discrete tasks so landform_class covers all 4 classes evenly!
        if fam_hist and fam_hist[0].answer_type == "choice":
            from collections import defaultdict
            by_gt: dict[str, list[TaskSpec]] = defaultdict(list)
            for s in fam_hist:
                by_gt[str(s.ground_truth)].append(s)
            interleaved: list[TaskSpec] = []
            keys = sorted(by_gt.keys())
            max_len = max(len(v) for v in by_gt.values())
            for i_row in range(max_len):
                for key in keys:
                    if i_row < len(by_gt[key]):
                        interleaved.append(by_gt[key][i_row])
            fam_hist = interleaved
        got = 0
        for s in fam_hist:
            if got >= need:
                break
            cid = s.crop_id
            if cid not in masked_cache:
                masked_cache[cid] = mask_toponyms(crop_lookup[cid].image)
            m_img, n_masked = masked_cache[cid]
            if n_masked < 2:
                continue
            tm_id = f"tm_{s.item_id}"
            tm_rel = f"images/{tm_id}.png"
            render_task_image(m_img, s).save(out_dir / tm_rel, optimize=True)
            rec = asdict(s)
            rec["item_id"] = tm_id
            rec["split"] = "toponym_masked"
            rec["paired_source_id"] = s.item_id
            rec["image_relpath"] = tm_rel
            rec["diagnostics"] = {**s.diagnostics, "n_toponym_tokens_masked": n_masked}
            rec["diagnostics"].pop("image_relpath", None)
            tm_specs.append(rec)
            got += 1
        print(f"  toponym_masked {fam:18s}: {got}/{need}", flush=True)

    # Serialize core records + paired control records
    core_records = []
    for s in all_specs:
        d = asdict(s)
        d["image_relpath"] = s.diagnostics.pop("image_relpath")
        d["paired_source_id"] = ""
        core_records.append(d)

    (out_dir / "test_manifest.jsonl").write_text("\n".join(json.dumps(r) for r in core_records) + "\n")
    (out_dir / "toponym_masked_manifest.jsonl").write_text("\n".join(json.dumps(r) for r in tm_specs) + "\n")

    # === 5. Package Hugging Face Dataset Parquet (<=500 MB shards) ===
    print("\n=== 5. Packaging Hugging Face Dataset Parquet ===", flush=True)
    hf_dir = out_dir / "hf_dataset" / "data"
    test_shards = save_hf_parquet_sharded(core_records, out_dir, hf_dir, "test", rows_per_shard=375)
    tm_shards = save_hf_parquet_sharded(tm_specs, out_dir, hf_dir, "toponym_masked", rows_per_shard=375)
    print(
        f"  Parquet written: test={len(test_shards)} shards ({sum(p.stat().st_size for p in test_shards)/1e6:.1f} MB), "
        f"toponym_masked={len(tm_shards)} shards ({sum(p.stat().st_size for p in tm_shards)/1e6:.1f} MB)",
        flush=True,
    )

    # === 6. Render 5 x 20 = 100 random stratified items into Visual QA Contact Sheets ===
    print("\n=== 6. Rendering 5 x 20 = 100 random Visual QA Contact Sheets ===", flush=True)
    qa_pool = core_records + tm_specs
    qa_rng = np.random.default_rng(seed + 99)
    qa_idx = qa_rng.choice(len(qa_pool), size=min(100, len(qa_pool)), replace=False)
    qa_selected = [qa_pool[int(i)] for i in qa_idx]
    qa_paths = []
    for sheet_i in range(5):
        chunk = qa_selected[sheet_i * 20 : (sheet_i + 1) * 20]
        pairs = []
        for r in chunk:
            sp = TaskSpec(**{k: r[k] for k in TaskSpec.__dataclass_fields__})
            pairs.append((sp, out_dir / r["image_relpath"]))
        p_out = qa_dir / f"qa_audit_sheet_{sheet_i+1}.png"
        build_contact_sheet(pairs, p_out, cols=5, tile_size=360)
        qa_paths.append(str(p_out))

    # Save audit & dataset summary
    hist_eval = [r for r in hist_audit_rows if r.get("median_err_ci") is not None]
    hist_pass_1ci = [r for r in hist_eval if r["median_err_ci"] <= 1.0]
    hist_kept = [r for r in hist_audit_rows if r.get("keep")]
    summary = {
        "n_core_test": len(core_records),
        "n_toponym_masked": len(tm_specs),
        "n_total": len(core_records) + len(tm_specs),
        "states_covered": sorted({r["state"] for r in core_records}),
        "n_states": len({r["state"] for r in core_records}),
        "core_by_family": {fam: sum(1 for r in core_records if r["task_family"] == fam) for fam in families},
        "core_by_split": {
            "historical_unshaded": sum(1 for r in core_records if r["split"] == "historical_unshaded"),
            "modern_shaded": sum(1 for r in core_records if r["split"] == "modern_shaded"),
        },
        "historical_quad_audit": {
            "n_attempted": len(hist_audit_rows),
            "n_evaluated": len(hist_eval),
            "pass_rate_le_1ci": round(len(hist_pass_1ci) / max(len(hist_eval), 1), 4),
            "n_kept_strict": len(hist_kept),
            "kept_median_err_ci": round(float(np.median([r["median_err_ci"] for r in hist_kept])), 3) if hist_kept else None,
            "kept_median_shift_m": round(float(np.median([r["shift_m"] for r in hist_kept])), 1) if hist_kept else None,
        },
        "modern_crop_audit": {
            "n_attempted": len(mod_audit_rows),
            "n_kept": len(mod_crops),
        },
        "qa_sheets": qa_paths,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "crop_audit_log.json").write_text(json.dumps({"historical": hist_audit_rows, "modern": mod_audit_rows}, indent=2))
    print("\n=== FULL DATASET SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return summary
