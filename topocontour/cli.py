"""CLI for building the TopoContour-Bench pilot, auditing residuals, and running baselines."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from .baselines import run_chance_baseline, run_ocr_nearest_label_baseline, run_shortest_2d_decoy_baseline
from .catalog import HISTORICAL_QUADS, MODERN_SITES
from .geo import TopoCrop, audit_historical_residual, fetch_historical_crop, fetch_modern_crop
from .render import build_blind_test_sheet, build_contact_sheet, render_task_image
from .tasks import (
    TaskSpec,
    make_landform_class,
    make_line_of_sight,
    make_min_ascent_route,
    make_point_elevation,
    make_relative_slope,
    make_water_flow_bearing,
)
from .verify import aggregate_results


def build_pilot(out_dir: Path, seed: int = 20261228) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    print("=== 1. Fetching 15 HistoricalTopo (unshaded) + 14 Crisp Modern TNM backcountry crops ===")
    hist_crops_all: list[TopoCrop] = []
    hist_crops_pass: list[TopoCrop] = []
    hist_residuals: list[dict[str, Any]] = []
    collar_logs: list[dict[str, Any]] = []

    fracs = [(0.50, 0.50), (0.35, 0.45), (0.65, 0.55), (0.45, 0.65)]
    for i, hq in enumerate(HISTORICAL_QUADS):
        frac = fracs[i % len(fracs)]
        crop, cmeta = fetch_historical_crop(
            hq.quad_id, hq.state, hq.s3_key, fallback_ci_ft=hq.fallback_ci_ft, frac_xy=frac
        )
        res = audit_historical_residual(crop)
        hist_crops_all.append(crop)
        hist_residuals.append(res)
        collar_logs.append({"quad_id": hq.quad_id, **cmeta})
        # Strict automated gate for item generation: residual <= 0.75 CI and SNR >= 2.5
        keep = bool(res["median_err_ci"] is not None and res["median_err_ci"] <= 0.75 and res["corr_snr"] >= 2.5)
        if keep:
            hist_crops_pass.append(crop)
        print(
            f"  HIST {hq.quad_id:24s} ({hq.state}) | CI={crop.contour_interval_ft:g}ft (ocr={cmeta['parsed_ci_ft']}) | "
            f"shift={res['shift_m']:4.1f}m dz={res['median_err_ci']:.3f}CI SNR={res['corr_snr']:4.1f} keep={keep}"
        )

    # Pull 2 extra verified windows on passing KY karst quads for rich hachured closed_depression sampling
    hist_karst = [c for c in hist_crops_pass if c.state == "KY"]
    for hq in [q for q in HISTORICAL_QUADS if q.state == "KY" and any(c.crop_id == q.quad_id for c in hist_karst)]:
        for sub_f in [(0.28, 0.35), (0.72, 0.68)]:
            c_extra, _ = fetch_historical_crop(
                f"{hq.quad_id}_w{int(sub_f[0]*100)}", hq.state, hq.s3_key, fallback_ci_ft=hq.fallback_ci_ft, frac_xy=sub_f
            )
            r_extra = audit_historical_residual(c_extra)
            if r_extra["median_err_ci"] <= 0.75:
                hist_karst.append(c_extra)

    hist_nonkarst = [c for c in hist_crops_pass if c.state != "KY"]

    mod_crops: list[TopoCrop] = []
    for ms in MODERN_SITES:
        crop = fetch_modern_crop(
            ms.site_id, ms.state, ms.lat, ms.lon, contour_interval_ft=ms.contour_interval_ft, half_m=ms.half_m
        )
        mod_crops.append(crop)
        print(f"  MOD  {ms.site_id:24s} ({ms.state}) | CI={crop.contour_interval_ft:g}ft | px={crop.px_m:.2f}m")

    print("\n=== 2. Generating 60 stratified pilot items (60% HistoricalTopo = 36, 40% Modern TNM = 24) ===")
    all_specs: list[TaskSpec] = []

    def emit(spec: TaskSpec, crop: TopoCrop) -> None:
        img_rel = f"images/{spec.item_id}.png"
        rendered = render_task_image(crop.image, spec)
        rendered.save(out_dir / img_rel, optimize=True)
        spec.diagnostics["image_relpath"] = img_rel
        spec.diagnostics["source_ref"] = crop.source_ref
        spec.diagnostics["dem_tiles"] = crop.dem_tiles
        all_specs.append(spec)

    # Family 1: point_elevation (6 hist + 4 mod)
    c_hist = c_mod = 0
    for crop in hist_nonkarst:
        if c_hist >= 6:
            break
        sp = make_point_elevation(crop, f"pe_hist_{c_hist+1:02d}", rng)
        if sp:
            emit(sp, crop)
            c_hist += 1
    for crop in mod_crops:
        if c_mod >= 4:
            break
        sp = make_point_elevation(crop, f"pe_mod_{c_mod+1:02d}", rng)
        if sp:
            emit(sp, crop)
            c_mod += 1

    # Family 2: relative_slope (6 hist + 4 mod, 50/50 A-B vs C-D)
    c_hist = c_mod = 0
    for crop in hist_nonkarst[2:] + hist_nonkarst[:2]:
        if c_hist >= 6:
            break
        tgt = "A-B" if c_hist % 2 == 0 else "C-D"
        sp = make_relative_slope(crop, f"rs_hist_{c_hist+1:02d}", rng, tgt)
        if sp:
            emit(sp, crop)
            c_hist += 1
    for crop in mod_crops[1:] + mod_crops[:1]:
        if c_mod >= 4:
            break
        tgt = "A-B" if c_mod % 2 == 0 else "C-D"
        sp = make_relative_slope(crop, f"rs_mod_{c_mod+1:02d}", rng, tgt)
        if sp:
            emit(sp, crop)
            c_mod += 1

    # Family 3: landform_class (6 hist + 4 mod; closed_depression EXCLUSIVELY on classic hachured HistoricalTopo!)
    lf_plan = [
        ("closed_depression", hist_karst, "hist"),
        ("closed_depression", hist_karst[1:] + hist_karst[:1], "hist"),
        ("closed_depression", hist_karst[2:] + hist_karst[:2], "hist"),
        ("peak", hist_nonkarst, "hist"),
        ("saddle", hist_nonkarst[3:] + hist_nonkarst[:3], "hist"),
        ("valley", hist_nonkarst[5:] + hist_nonkarst[:5], "hist"),
        ("peak", mod_crops, "mod"),
        ("peak", mod_crops[4:] + mod_crops[:4], "mod"),
        ("saddle", mod_crops[2:] + mod_crops[:2], "mod"),
        ("valley", mod_crops[6:] + mod_crops[:6], "mod"),
    ]
    used_lf_crops: set[str] = set()
    for idx_lf, (cls, pool, tag) in enumerate(lf_plan, 1):
        made = False
        for crop in pool:
            if crop.crop_id in used_lf_crops:
                continue
            sp = make_landform_class(crop, f"lf_{tag}_{idx_lf:02d}", cls)
            if sp:
                emit(sp, crop)
                used_lf_crops.add(crop.crop_id)
                made = True
                break
        if not made:
            for crop in pool:
                sp = make_landform_class(crop, f"lf_{tag}_{idx_lf:02d}", cls)
                if sp:
                    emit(sp, crop)
                    break

    # Family 4: water_flow_bearing (6 hist + 4 mod)
    c_hist = c_mod = 0
    for crop in hist_nonkarst[4:] + hist_nonkarst[:4]:
        if c_hist >= 6:
            break
        sp = make_water_flow_bearing(crop, f"wf_hist_{c_hist+1:02d}", rng)
        if sp:
            emit(sp, crop)
            c_hist += 1
    for crop in mod_crops[3:] + mod_crops[:3]:
        if c_mod >= 4:
            break
        sp = make_water_flow_bearing(crop, f"wf_mod_{c_mod+1:02d}", rng)
        if sp:
            emit(sp, crop)
            c_mod += 1

    # Family 5: line_of_sight (6 hist + 4 mod, 50/50 yes/no)
    c_hist = c_mod = 0
    for crop in (hist_nonkarst[6:] + hist_nonkarst[:6]) * 3:
        if c_hist >= 6:
            break
        vis = (c_hist % 2 == 0)
        sp = make_line_of_sight(crop, f"los_hist_{c_hist+1:02d}", rng, vis)
        if sp:
            emit(sp, crop)
            c_hist += 1
    for crop in (mod_crops[5:] + mod_crops[:5]) * 2:
        if c_mod >= 4:
            break
        vis = (c_mod % 2 == 0)
        sp = make_line_of_sight(crop, f"los_mod_{c_mod+1:02d}", rng, vis)
        if sp:
            emit(sp, crop)
            c_mod += 1

    # Family 6: min_ascent_route (6 hist + 4 mod, 50/50 Route 1 vs Route 2, shorter 2D path ALWAYS wrong)
    c_hist = c_mod = 0
    for crop in hist_nonkarst + hist_nonkarst:
        if c_hist >= 6:
            break
        tgt = "Route 1" if c_hist % 2 == 0 else "Route 2"
        sp = make_min_ascent_route(crop, f"mar_hist_{c_hist+1:02d}", rng, tgt)
        if sp:
            emit(sp, crop)
            c_hist += 1
    for crop in mod_crops[2:] + mod_crops[:2]:
        if c_mod >= 4:
            break
        tgt = "Route 1" if c_mod % 2 == 0 else "Route 2"
        sp = make_min_ascent_route(crop, f"mar_mod_{c_mod+1:02d}", rng, tgt)
        if sp:
            emit(sp, crop)
            c_mod += 1

    # Write manifest JSONL
    manifest_path = out_dir / "pilot_manifest.jsonl"
    records = []
    with manifest_path.open("w", encoding="utf-8") as f:
        for sp in all_specs:
            d = asdict(sp)
            d["image_relpath"] = sp.diagnostics.pop("image_relpath")
            records.append(d)
            f.write(json.dumps(d) + "\n")

    families = [
        "point_elevation",
        "relative_slope",
        "landform_class",
        "water_flow_bearing",
        "line_of_sight",
        "min_ascent_route",
    ]

    # 12-tile Visual QA Contact Sheet (6 families x Modern crisp + Historical crisp)
    sheet_items: list[tuple[TaskSpec, Path]] = []
    for fam in families:
        for sp_name in ("modern_shaded", "historical_unshaded"):
            match = next((s for s in all_specs if s.task_family == fam and s.split == sp_name), None)
            if match:
                sheet_items.append((match, out_dir / f"images/{match.item_id}.png"))
    sheet_path = build_contact_sheet(sheet_items, out_dir / "qa_contact_sheet.png", cols=4, tile_size=460)

    # 6-tile Blind Human-Solvability Test Sheet (1 per family, NO GT headers, distinct items from QA sheet!)
    qa_ids = {s.item_id for s, _ in sheet_items}
    blind_items: list[tuple[TaskSpec, Path]] = []
    for idx_f, fam in enumerate(families):
        pref_split = "historical_unshaded" if idx_f % 2 == 0 else "modern_shaded"
        match = next(
            (s for s in all_specs if s.task_family == fam and s.split == pref_split and s.item_id not in qa_ids),
            next((s for s in all_specs if s.task_family == fam and s.item_id not in qa_ids), None),
        )
        if match:
            blind_items.append((match, out_dir / f"images/{match.item_id}.png"))
    blind_path = build_blind_test_sheet(blind_items, out_dir / "blind_test_6.png", cols=3, tile_size=620)
    blind_key = [
        {
            "blind_num": i + 1,
            "item_id": s.item_id,
            "task_family": s.task_family,
            "split": s.split,
            "state": s.state,
            "ci_ft": s.contour_interval_ft,
            "ground_truth": s.ground_truth,
            "diagnostics": s.diagnostics,
        }
        for i, (s, _) in enumerate(blind_items)
    ]
    (out_dir / "blind_test_key.json").write_text(json.dumps(blind_key, indent=2))

    # Residual summary
    passed = [r for r in hist_residuals if r["pass_le_1ci"]]
    kept = [r for r in hist_residuals if r["median_err_ci"] <= 0.75 and r["corr_snr"] >= 2.5]
    res_summary = {
        "method": "2D normalized cross-correlation of printed brown USGS contour ink vs exact 3DEP 1/3-arc-sec DEM contour lines",
        "n_quads_sampled": len(hist_residuals),
        "n_pass_le_1ci": len(passed),
        "pass_rate_le_1ci": round(len(passed) / max(len(hist_residuals), 1), 4),
        "n_kept_le_0_75ci": len(kept),
        "median_shift_m": round(float(np.median([r["shift_m"] for r in kept])), 1) if kept else None,
        "median_err_ft": round(float(np.median([r["median_err_ft"] for r in kept])), 2) if kept else None,
        "median_err_ci": round(float(np.median([r["median_err_ci"] for r in kept])), 3) if kept else None,
        "quads": hist_residuals,
        "collar_ocr": collar_logs,
    }
    (out_dir / "historical_residuals.json").write_text(json.dumps(res_summary, indent=2))

    # Run deterministic baselines
    chance_preds = run_chance_baseline(records)
    decoy_preds = run_shortest_2d_decoy_baseline(records)
    ocr_preds = run_ocr_nearest_label_baseline(records, out_dir)
    baseline_report = {
        "chance": aggregate_results(records, chance_preds),
        "shortest_2d_on_min_ascent": aggregate_results(
            [r for r in records if r["task_family"] == "min_ascent_route"], decoy_preds
        ),
        "ocr_nearest_label": aggregate_results(records, ocr_preds),
    }
    (out_dir / "baseline_scores.json").write_text(json.dumps(baseline_report, indent=2))

    states_covered = sorted({s.state for s in all_specs})
    summary = {
        "total_items": len(all_specs),
        "states_covered": states_covered,
        "by_family": {fam: sum(1 for s in all_specs if s.task_family == fam) for fam in families},
        "by_split": {
            "historical_unshaded": sum(1 for s in all_specs if s.split == "historical_unshaded"),
            "modern_shaded": sum(1 for s in all_specs if s.split == "modern_shaded"),
        },
        "contact_sheet": str(sheet_path),
        "blind_sheet": str(blind_path),
        "historical_pass_rate_le_1ci": res_summary["pass_rate_le_1ci"],
        "historical_kept_median_err_ci": res_summary["median_err_ci"],
        "chance_macro_acc": baseline_report["chance"]["macro_accuracy"],
        "ocr_macro_acc": baseline_report["ocr_nearest_label"]["macro_accuracy"],
        "shortest_2d_min_ascent_acc": baseline_report["shortest_2d_on_min_ascent"]["macro_accuracy"],
    }
    (out_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== PILOT SUMMARY (v2 CRISP) ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="topocontour")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_build = sub.add_parser("build-pilot", help="Generate 60-item stratified pilot, residual audit, and baselines")
    p_build.add_argument("--out", type=Path, required=True)
    p_build.add_argument("--seed", type=int, default=20261228)

    p_full = sub.add_parser("build-full", help="Generate 1,500-item + 200 toponym-masked dataset & HF Parquet")
    p_full.add_argument("--out", type=Path, required=True)
    p_full.add_argument("--seed", type=int, default=20261228)
    p_full.add_argument("--workers", type=int, default=8)

    args = parser.parse_args()
    if args.cmd == "build-pilot":
        build_pilot(args.out, seed=args.seed)
    elif args.cmd == "build-full":
        from .builder import build_full_dataset

        build_full_dataset(args.out, seed=args.seed, workers=args.workers)


if __name__ == "__main__":
    main()
