"""Unit tests for TopoContour-Bench task generators and deterministic verifier."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from topocontour.geo import M_TO_FT, TopoCrop
from topocontour.toponym import mask_toponyms
from topocontour.tasks import (
    make_landform_class,
    make_line_of_sight,
    make_min_ascent_route,
    make_point_elevation,
    make_relative_slope,
    make_water_flow_bearing,
)
from topocontour.verify import aggregate_results, parse_prediction, score_item


def _synth_crop(dem_m: np.ndarray, ci_ft: float = 20.0) -> TopoCrop:
    h, w = dem_m.shape
    return TopoCrop(
        crop_id="synth_01",
        split="modern_shaded",
        state="CO",
        image=Image.new("RGB", (w, h), (245, 245, 240)),
        dem_m=dem_m.astype(np.float32),
        px_m=2.5,
        contour_interval_ft=ci_ft,
        lat_center=39.0,
        lon_center=-106.0,
        source_ref="synthetic",
        dem_tiles=["synth"],
    )


def test_landform_peak_and_depression_detection() -> None:
    y, x = np.mgrid[0:1024, 0:1024].astype(np.float64)
    # Gaussian peak at (500, 400) height +80 m
    dem_peak = 1000.0 + 80.0 * np.exp(-((x - 500) ** 2 + (y - 400) ** 2) / (2 * 90.0**2))
    sp_peak = make_landform_class(_synth_crop(dem_peak, 20.0), "t_peak", "peak")
    assert sp_peak is not None
    px, py = sp_peak.overlays["pins"][0]["xy"]
    assert abs(px - 500) <= 15 and abs(py - 400) <= 15

    # Closed depression sinkhole at (600, 550) depth -50 m
    dem_dep = 1000.0 - 50.0 * np.exp(-((x - 600) ** 2 + (y - 550) ** 2) / (2 * 80.0**2))
    sp_dep = make_landform_class(_synth_crop(dem_dep, 20.0), "t_dep", "closed_depression")
    assert sp_dep is not None
    dx, dy = sp_dep.overlays["pins"][0]["xy"]
    assert abs(dx - 600) <= 15 and abs(dy - 550) <= 15


def test_water_flow_bearing_exact_south() -> None:
    # Planar slope dropping strictly toward South (+y) at 15 degrees (~0.268 rise/run)
    y, _ = np.mgrid[0:1024, 0:1024].astype(np.float64)
    dem = 1500.0 - y * 2.5 * 0.28
    sp = make_water_flow_bearing(_synth_crop(dem, 20.0), "t_wf", np.random.default_rng(7))
    assert sp is not None
    assert sp.ground_truth == "S"


def test_line_of_sight_and_min_ascent_decoy() -> None:
    y, x = np.mgrid[0:1024, 0:1024].astype(np.float64)
    # Central conical mountain blocking straight path, with flat skirt around it
    dem = 1000.0 + 180.0 * np.exp(-((x - 512) ** 2 + (y - 512) ** 2) / (2 * 120.0**2))
    crop = _synth_crop(dem, 20.0)
    sp_no = make_line_of_sight(crop, "t_los_no", np.random.default_rng(11), target_visible=False)
    assert sp_no is not None and sp_no.ground_truth == "no"
    assert sp_no.diagnostics["min_clearance_m"] <= -28.0

    sp_mar = make_min_ascent_route(crop, "t_mar", np.random.default_rng(19), target_route="Route 1")
    assert sp_mar is not None
    assert sp_mar.ground_truth == "Route 1"
    # Route 1 (winning contour path) MUST be longer in 2D yet lower in ascent!
    assert sp_mar.diagnostics["route1_len_m"] > sp_mar.diagnostics["route2_len_m"]
    assert sp_mar.diagnostics["route1_ascent_ft"] < sp_mar.diagnostics["route2_ascent_ft"] * 0.65


def test_point_elevation_and_relative_slope_and_verifier() -> None:
    y, x = np.mgrid[0:1024, 0:1024].astype(np.float64)
    # Steep left half, gentle right half
    dem = 1000.0 + np.where(x < 512, (512 - x) * 0.9, (x - 512) * 0.1) + 0.05 * y
    crop = _synth_crop(dem, 20.0)
    sp_pe = make_point_elevation(crop, "t_pe", np.random.default_rng(3))
    assert sp_pe is not None
    px, py = sp_pe.overlays["pins"][0]["xy"]
    assert abs(sp_pe.ground_truth - round(float(dem[py, px] * M_TO_FT), 1)) < 0.2

    sp_rs = make_relative_slope(crop, "t_rs", np.random.default_rng(5), target_answer="A-B")
    assert sp_rs is not None and sp_rs.ground_truth == "A-B"
    assert sp_rs.diagnostics["grade_AB_pct"] > sp_rs.diagnostics["grade_CD_pct"] + 8.0

    # Parser & verifier checks
    assert parse_prediction("4,310 ft", "numeric", []) == 4310.0
    assert parse_prediction("Based on the 4280 index contour, the answer is 4,310 ft.", "numeric", [], strict_cot=False) == 4310.0
    # Truncated CoT without 'Final answer:' MUST return None under strict_cot=True (never scrape garbage tail digits!)
    assert parse_prediction("Looking at the 9600 contour and subtracting 9600 - (0", "numeric", [], strict_cot=True) is None
    assert parse_prediction("The contour interval is 20 feet and the elevation is between 7600 and 78", "numeric", [], strict_cot=True) is None
    assert parse_prediction("Counted 2 lines up from 5200.\nFinal answer: 5,380 ft (±40 ft)", "numeric", []) == 5380.0
    assert parse_prediction("The stream flows NE.", "choice", ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]) == "NE"
    assert parse_prediction("Thinking...\nFinal answer: Southwest", "choice", ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]) == "SW"
    assert parse_prediction("Thinking...\nFinal answer: Route 2 is better than Route 1", "choice", ["Route 1", "Route 2"]) == "Route 2"
    item = {
        "item_id": "i1",
        "task_family": "point_elevation",
        "split": "modern_shaded",
        "contour_interval_ft": 40.0,
        "answer_type": "numeric",
        "choices": [],
        "ground_truth": 4300.0,
    }
    item_h = {
        "item_id": "i2",
        "task_family": "point_elevation",
        "split": "historical_unshaded",
        "contour_interval_ft": 40.0,
        "answer_type": "numeric",
        "choices": [],
        "ground_truth": 4300.0,
    }
    res = score_item(item, "4330 ft")
    assert res["correct"] is True and res["err_ci"] == 0.75
    agg = aggregate_results([item, item_h], {"i1": "4330 ft", "i2": "4900 ft"})
    assert agg["macro_accuracy"] == 0.5
    assert agg["overall_parse_rate"] == 1.0
    assert agg["modern_vs_historical_gap"]["modern_minus_historical"] == 1.0


def test_mask_toponyms_preserves_digits_and_contours() -> None:
    img = Image.new("RGB", (400, 200), (245, 244, 236))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    except Exception:
        font = ImageFont.load_default()
    # Brown contour line passing beside/below text (must survive untouched)
    draw.line([(0, 82), (400, 82)], fill=(150, 95, 55), width=2)
    # Place name (alphabetic, dark ink) + elevation number (numeric, must survive untouched!)
    draw.text((40, 40), "CANYON", fill=(20, 20, 20), font=font)
    draw.text((250, 120), "5400", fill=(20, 20, 20), font=font)
    masked, n_masked = mask_toponyms(img)
    arr_orig = np.asarray(img)
    arr_mask = np.asarray(masked)
    # Elevation digits region MUST be 100% unchanged
    assert np.array_equal(arr_orig[115:165, 240:340], arr_mask[115:165, 240:340])
    # Brown contour line at y=82 MUST survive untouched (chroma >= 42)
    assert np.array_equal(arr_orig[81:84, 40:180], arr_mask[81:84, 40:180])
    # Place name CANYON should be masked
    assert n_masked >= 1
    assert not np.array_equal(arr_orig[35:75, 35:190], arr_mask[35:75, 35:190])


def test_eval_harness_late2026_guards_and_adapters(tmp_path) -> None:
    import io
    import json
    from pathlib import Path
    import pytest

    from topocontour import eval_cli, inspect_task, kbench_eval
    from topocontour.verify import split_think_trace

    # 1. Hard guard: default max_tokens >= 8192 and < 4096 rejected
    assert eval_cli.DEFAULT_MAX_TOKENS >= 8192
    assert eval_cli.MIN_MAX_TOKENS >= 4096
    with pytest.raises(ValueError):
        eval_cli.validate_max_tokens(1024)
    with pytest.raises(ValueError):
        eval_cli.validate_max_tokens(4095)
    assert eval_cli.validate_max_tokens(8192) == 8192

    # 2. Hard guard: zero JPEG recompression in eval_cli.py, lossless PNG enforced
    src = Path(eval_cli.__file__).read_text()
    assert "_encode_jpeg_b64" not in src
    assert "image/jpeg" not in src
    assert "data:image/png;base64," in src

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (120, 80, 40)).save(buf, format="PNG")
    png_bytes = buf.getvalue()
    assert len(eval_cli._encode_png_b64(png_bytes)) > 16
    with pytest.raises(ValueError):
        eval_cli._encode_png_b64(b"\xff\xd8\xff\xe0not_a_png")

    # 3. Split <think> trace handling: closed trace stripped, unclosed truncation rejected
    trace, ans = split_think_trace("<think>Count 3 contours up from 5200 -> 5320.</think>\nFinal answer: 5320")
    assert "5200" in trace and ans == "Final answer: 5320"
    assert parse_prediction("<think>Count 3 contours up from 5200 -> 5320.</think>\nFinal answer: 5320", "numeric", []) == 5320.0
    t_trunc, a_trunc = split_think_trace("<think>Looking at index contour 5200, Final answer: 5200")
    assert "5200" in t_trunc and a_trunc == ""
    assert parse_prediction("<think>Looking at index contour 5200, Final answer: 5200", "numeric", []) is None

    # 4. Inspect AI & Kaggle Benchmarks adapters produce lossless PNG payloads and score deterministically
    rec = {
        "item_id": "t_guard_01",
        "crop_id": "c1",
        "split": "modern_shaded",
        "state": "CO",
        "task_family": "point_elevation",
        "contour_interval_ft": 40.0,
        "answer_type": "numeric",
        "choices": [],
        "ground_truth": 5320.0,
        "question": "What is the elevation at pin A?",
    }
    ip = inspect_task.build_sample_payload(rec, png_bytes)
    assert ip["data_uri"].startswith("data:image/png;base64,")
    assert inspect_task.score_completion(ip["metadata"], "<think>step</think>Final answer: 5340")["correct"] is True
    assert inspect_task.score_completion(ip["metadata"], "<think>truncated 5320")["correct"] is False

    kp = kbench_eval.prepare_kbench_item(rec, png_bytes)
    assert kp["image_b64_png"] == eval_cli._encode_png_b64(png_bytes)
    assert kbench_eval.evaluate_response(kp, "<think>ok</think>\nFinal answer: 5320")["correct"] is True
    assert kbench_eval.KBENCH_DEFAULT_MAX_TOKENS >= 16384
    import ast
    kb_src = Path(kbench_eval.__file__).read_text()
    kb_tree = ast.parse(kb_src)
    kb_imports = {
        (n.module or "") for n in ast.walk(kb_tree) if isinstance(n, ast.ImportFrom)
    } | {a.name.split(".")[0] for n in ast.walk(kb_tree) if isinstance(n, ast.Import) for a in n.names}
    assert "__future__" not in kb_imports
    assert not (kb_imports & {"rasterio", "pyproj", "matplotlib", "PIL", "scipy"})
    # Verify pyarrow is NOT a top-level import (lazy inside load_records_from_parquet so .zip cloud runs need zero pyarrow!)
    top_imports = {
        (n.module or "").split(".")[0] for n in kb_tree.body if isinstance(n, ast.ImportFrom)
    } | {a.name.split(".")[0] for n in kb_tree.body if isinstance(n, ast.Import) for a in n.names}
    assert "pyarrow" not in top_imports
    assert '"max_tokens": max_tokens' in kb_src
    # Verify _prompt_with_budget sends extra_api_params={'max_tokens': 16384} and top-level temperature=0 (never inside extra_api_params)
    captured: dict = {}
    class _DummyLLM:
        def prompt(self, prompt, image=None, temperature=None, extra_api_params=None):
            captured.update({"prompt": prompt, "image": image, "temperature": temperature, "extra_api_params": extra_api_params})
            return "Final answer: 5320"
    out_s = kbench_eval._prompt_with_budget(_DummyLLM(), "q", img_obj="IMG")
    assert out_s == "Final answer: 5320" and captured["temperature"] == 0 and captured["extra_api_params"] == {"max_tokens": 16384} and "temperature" not in captured["extra_api_params"]

    # 5. Superseded legacy JSONs excluded from summarize
    sup_json = tmp_path / "legacy.json"
    sup_json.write_text(json.dumps({"superseded": True, "summary": {"model": "old", "macro_accuracy": 0.3, "by_family": {}}}))
    assert eval_cli.summarize_results_dir(tmp_path) == []


def test_detect_modern_contour_interval_never_confuses_half_ci() -> None:
    from topocontour.builder import detect_modern_contour_interval

    y, x = np.mgrid[0:1024, 0:1024].astype(np.float64)
    # Smooth sloped hillside spanning 1000..1500 ft
    dem_ft = 1000.0 + 0.35 * x + 0.15 * y
    dem_m = (dem_ft / M_TO_FT).astype(np.float32)

    for true_ci in (10.0, 20.0, 40.0, 80.0):
        arr = np.full((1024, 1024, 3), 245, dtype=np.uint8)
        phase = np.abs(((dem_ft + 0.5 * true_ci) % true_ci) - 0.5 * true_ci)
        gy, gx = np.gradient(dem_ft)
        dist_px = phase / (np.hypot(gx, gy) + 1e-6)
        arr[dist_px < 1.2] = (155, 100, 55)  # USGS brown contour ink ONLY at true_ci multiples
        crop = _synth_crop(dem_m, ci_ft=10.0)
        crop.image = Image.fromarray(arr)
        det_ci, _ = detect_modern_contour_interval(crop)
        assert det_ci == true_ci, f"Expected {true_ci} ft, got {det_ci} ft"
