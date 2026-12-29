# Methodology and Baselines (`TopoContour-Bench` v1.0)

## 1. Source Data, Splits, and Registration

`TopoContour-Bench` v1.0 comprises 1,500 core `test` items (`900` classic unshaded USGS HistoricalTopo + `600` modern USGS National Map shaded-relief/hydro/contour composites across 339 unique map crops in 27 US states) and 200 paired `toponym_masked` control items. All contour intervals are in US feet (`5`, `10`, `20`, `40`, or `80` ft; metric HistoricalTopo sheets and National Park quads are excluded).

- Modern composite registration: USGS National Map `USGSShadedReliefOnly` + `USGSHydroCached` + `contours/MapServer` (`dpi=144`, `2.3 km` crop) registers to 3DEP COGs with `0.00 px` offset; every kept crop passed contour-ink correlation `SNR >= 5.0` and automated CI verification.
- HistoricalTopo registration: every kept crop passed 2D brown-ink vs. 3DEP contour cross-correlation (`median_err_ci <= 0.75`, `SNR >= 3.0`, interior shift `|dx|, |dy| < 24 px`, rejecting `shift > 12 px` when `SNR < 4.0`) plus an OCR absolute-elevation gate against `[DEM_min - 3*CI, DEM_max + 3*CI]`. Across the 209 kept HistoricalTopo crops, median vertical residual is `0.112 CI` and median horizontal shift is `10.2 m`.
- Visual audit: manual review of five 20-tile random contact sheets (100/100 items) and paired `toponym_masked` tiles replaced 3 metric editions, 49 marginal/shifted or park-banner HTMC crops, and 11 `point_elevation` items with a spot elevation `< 68 px` from pin `A`. A subsequent Pearson CI repair corrected 34 modern contour intervals (142 items) across manifest, PNG legends, Parquet shards, and `*_ci` diagnostics; 13 of those 142 items (0 in `eval60`: 4 `pe_m`, 8 `lf_m`, 1 `wf_m`) sit slightly below the original generator CI thresholds after CI correction while retaining valid 3DEP ground truth.
- Toponym masking (`toponym_masked`, 200 items): built from HistoricalTopo test tiles (`40` `point_elevation`, `32` each for the other five families) using 5-angle (`0°`, `90°`, `270°`, `45°`, `-45°`) Vision OCR plus sparse banner-letter detection to erase alphabetic place-name tokens while protecting brown contour ink and all elevation digits (mean `17.5` tokens masked per tile, median `13.0`).

## 2. Task Families and Ground-Truth Rules

All ground truths are computed on the co-registered USGS 3DEP 1/3-arc-second DEM grid bilinearly resampled onto each `1024×1024` map tile:

| Task Family | Core `n` | Split (Hist / Mod) | Output and Verifier | Construction Constraints |
|---|---:|---:|---|---|
| `point_elevation` | 300 | 180 / 120 | Elevation in feet (`±1.0 CI` exact, `±2.0 CI` relaxed; MedAE and MAE in ft / CI) | Crop relief `>= max(140 ft, 5 * CI)` with `>= 2` distinct `5 * CI` index contour levels; pin `A` sampled with `160 px` margin, local slope `4°–26°`, and `r = 24 px` text-ink clearance (plus visual-audit replacement of 11 items with a spot elevation `< 68 px` from pin `A`; `157–11,358 ft` range). |
| `relative_slope` | 250 | 150 / 100 | `A-B` or `C-D` (`125 / 125` balanced) | Both segments have equal 2D length; steeper segment exceeds gentler by `>= 10%` grade. |
| `landform_class` | 250 | 150 / 100 | `peak`, `saddle`, `valley`, `closed_depression` (`63/62/63/62`) | All 62 `closed_depression` items come from tick-hachured karst quads (`KY`, `IN`, `TN`, `MO`). |
| `water_flow_bearing` | 250 | 150 / 100 | 8-point compass (`N..NW`; exact + `±1` octant relaxed) | Smooth slope `>= 8%` with `<= 15°` directional jitter across an 80 m patch; uniform across all 8 octants. |
| `line_of_sight` | 250 | 150 / 100 | `yes` or `no` (`125 / 125` balanced) | `yes` requires `>= +15 m` clearance; `no` requires `<= -25 m` ridge obstruction (Earth-curvature corrected). |
| `min_ascent_route` | 200 | 120 / 80 | `Route 1` or `Route 2` (`100 / 100` balanced) | All 200 winning routes are strictly longer in 2D distance (median `1.27×`) while climbing strictly less (median `0.37×` ascent). |

## 3. Four-Model Kaggle Benchmarks Evaluation (`n = 60`, Lossless PNG, `max_tokens=16384`)

Evaluated apples-to-apples via Kaggle Benchmarks (`topocontour-v1-eval60`: 10 items per family across all 6 families, 36 `historical_unshaded` + 24 `modern_shaded`) at `max_tokens=16384`, `temperature=0`, lossless `1024×1024` `image/png`, and strict `<think>` / `reasoning_traces` isolation prior to `Final answer:` extraction. Raw logs are saved under `dataset_v1/eval_results/kbench_v1_private/`.

| Model (Kaggle Slug) | Overall Exact | Relaxed | Parse | Historical (`36`) | Modern (`24`) | `pe` MAE (ft) | `landform` | `los` | `min_asc` | `pt_elev` | `slope` | `flow` | Avg Out Tok | Trunc | Spend |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anthropic/claude-sonnet-5-5@default` (`claude-sonnet-5-5-default`) | 76.7% | 85.0% | 100.0% | 75.0% | 79.2% | 31.11 | 50% | 80% | 100% | 60% | 90% | 80% | 679 | 0 / 60 | $0.5858 |
| `anthropic/claude-haiku-5-5` (`claude-haiku-5-5`) | 55.0% | 61.7% | 100.0% | 44.4% | 70.8% | 34.17 | 50% | 70% | 60% | 40% | 70% | 40% | 940 | 0 / 60 | $0.0371 |
| `google/gemma-4-31b` (`gemma-4-31b-it`, open-weight) | 46.7% | 61.7% | 100.0% | 44.4% | 50.0% | 54.85 | 50% | 80% | 10% | 10% | 100% | 30% | 2,590 | 0 / 60 | $0.0962 |
| `google/gemma-4-26b-a4b` (`gemma-4-26b-a4b-it`, open-weight) | 46.7% | 58.3% | 95.0% | 38.9% | 58.3% | 52.66 | 70% | 70% | 10% | 10% | 90% | 30% | 6,558 | 3 / 60 | $0.2391 |

### Evaluation Log Audit (`modellab forensics`, 240 calls)

- Dataset and transport hygiene: `0` ground-truth suspects (`suspect_targets: []`), `0` lossy image re-encodes, `0` requested-vs-actual model mismatches, and `0` API errors across all 240 calls.
- `anthropic/claude-sonnet-5-5@default`: `0` findings across all checks. In `landform_class` (5/10), it scored 2/6 on hachured `closed_depression` (misclassifying `lf_h_004/005/006` as `peak`) and 3/4 on `peak`.
- `anthropic/claude-haiku-5-5`: `0` truncation/transport flags; flagged for `choice_slot_bias` toward `'peak'` in `landform_class` (90% predicted vs. 40% target, `p = 3.36e-3`).
- `google/gemma-4-31b`: `0` truncation/transport flags; flagged for `landform_class` `'peak'` bias (90% vs. 40%, `p = 3.36e-3`) and `dead_class_collapse` on `'route 2'` in `min_ascent_route` (0/5, predicting `'route 1'` on 5/5).
- `google/gemma-4-26b-a4b`: `3/60` (5.0%) length truncations (`p95 = 16,259`, all 3 empty replies: `pe_h_004`, `pe_m_004`, `wf_h_001`; `completed_acc = 49.1%` vs. `overall_acc = 46.7%`) plus `min_ascent_route` `'route 2'` collapse (0/5).
- Manual verification of `pe_m_003` (GT `570.6 ft`; models predicted `390`, `460`, `460`, `380`): direct visual inspection of the USGS tile confirmed tracing from the `400 ft` Cane Creek ravine crosses the thick `500 ft` index contour plus three `20 ft` contours (`520`, `540`, `560`) onto the `560–580 ft` plateau at Crosshair A. Ground truth is verified accurate; all four models skipped an entire `100 ft` index band.
- Note on legacy runs: earlier exploratory open-weight runs used `max_tokens=512` and lossy JPEG re-encoding (`quality=92`, causing 11–27% truncations). Those files are marked `"superseded": true` in `dataset_v1/eval_results/` and excluded from `topocontour-eval summarize`.

## 4. Deterministic Baselines (`1,500` core items)

| Baseline | Split `n` | Strict Macro (95% CI) | Parse | `point_elev` (±1 CI / MedAE / MAE) | `rel_slope` | `landform` | `water_flow` (exact / ±1 oct) | `line_of_sight` | `min_ascent` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chance baseline | 1,500 | 30.6% (28.5–32.7%) | 100% | 0.3% (3,108 / 3,553 ft) | 49.2% | 22.8% | 11.2% / 36.0% | 49.2% | 51.0% |
| Shortest-2D decoy | 200 | — | 100% | — | — | — | — | — | 0.0% |
| Tesseract OCR + IDW | 1,500 | 31.3% (29.2–33.5%) | 100% | 2.3% (1,820 / 2,159 ft) | 53.2% | 25.2% | 11.2% / 35.6% | 50.0% | 46.0% |

## 5. Reproducing Evaluations

```bash
# OpenAI-compatible VLM endpoint (lossless PNG, max_tokens=16384, split <think> traces; requires HF_TOKEN)
export HF_TOKEN=...
topocontour-eval vlm \
  --parquet "dataset_v1/hf_dataset/data/test-*.parquet" \
  --paired-parquet "dataset_v1/hf_dataset/data/toponym_masked-00000-of-00001.parquet" \
  --model Qwen/Qwen2.5-VL-72B-Instruct \
  --base-url https://router.huggingface.co/v1 \
  --max-tokens 16384 \
  --out dataset_v1/eval_results/qwen25_vl_72b_png16k.json

# Inspect AI task (requires separate `pip install inspect-ai` and provider API key)
export ANTHROPIC_API_KEY=...
inspect eval topocontour/inspect_task.py --model anthropic/claude-sonnet-4-5 \
  -T parquet="dataset_v1/hf_dataset/data/test-*.parquet" -T max_tokens=16384

# Rescore active runs or summarize saved results
topocontour-eval rescore --results-dir dataset_v1/eval_results
topocontour-eval summarize --results-dir dataset_v1/eval_results
```
