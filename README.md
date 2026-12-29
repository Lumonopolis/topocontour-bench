# TopoContour-Bench

Test whether a vision-language model reads terrain elevation, slope, landforms, drainage, line of sight, and minimum-ascent routes off USGS topographic maps. TopoContour-Bench includes 1,500 questions on 339 map crops (1024×1024, 1:24,000, across 27 US states) plus 200 masked variants, paired with co-registered 3DEP 1/3-arc-second (~10 m) elevation ground truth.

[Interactive Space](https://huggingface.co/spaces/Lumonopolis/topocontour-bench) · [Dataset Card](DATASET_CARD.md) · [Methodology and Baselines](docs/METHODOLOGY.md)

![USGS 1:24,000 topographic map beside a paper key. A pink crosshair marks 571 ft on white high ground; four AI vision models guessed 380 to 460 ft in the purple lower-elevation band (Claude Haiku 5.5 and Gemma 4 31B 460 ft, Claude Sonnet 5.5 390 ft, Gemma 4 26B A4B 380 ft).](docs/assets/topocontour-hero.png)

## Why use it

- **Unshaded historical and shaded modern maps:** Combines 900 historical and 600 modern questions from 209 unshaded HistoricalTopo and 130 shaded National Map crops (only the 200 toponym-masked items are paired).
- **Six terrain-reasoning tasks:** Grades point elevation, relative slope, landform class (including 62 tick-hachured karst depressions), water-flow bearing, line of sight (corrected for Earth's curvature), and minimum-ascent routing where the winning route is always longer in 2D distance.
- **Toponym-masked controls:** 200 paired HistoricalTopo tiles erase alphabetic place names while preserving contour lines and elevation digits to test whether answers hold without named landmarks.

## Evaluation summary

Four models were evaluated on a 60-item stratified slice (10 per family: 36 `historical_unshaded` and 24 `modern_shaded`). Exact model slugs, per-family scores, deterministic baselines, and protocol details live in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

| Model | Overall Exact | Relaxed | Historical / Modern | Truncated |
|---|---:|---:|---:|---:|
| Claude Sonnet 5.5 | 76.7% | 85.0% | 75.0% / 79.2% | 0 / 60 |
| Claude Haiku 5.5 | 55.0% | 61.7% | 44.4% / 70.8% | 0 / 60 |
| Gemma 4 31B | 46.7% | 61.7% | 44.4% / 50.0% | 0 / 60 |
| Gemma 4 26B A4B | 46.7% | 58.3% | 38.9% / 58.3% | 3 / 60 |

Across the four models, 35 of 40 slope answers were correct, compared with 12 of 40 elevation estimates within one contour interval; Gemma 4 26B A4B hit the length limit on 3/60 items (3 empty replies). On all 1,500 core items, chance scores 30.6% macro average, Tesseract OCR + IDW scores 31.3% macro average, and a shortest-2D decoy scores 0.0% on `min_ascent_route`.

## Usage

```bash
pip install datasets pillow
```

```python
from datasets import load_dataset

ds = load_dataset("Lumonopolis/topocontour-bench")
sample = ds["test"][0]            # 1,500 core maps (1024x1024 PIL.Image)
masked = ds["toponym_masked"][0]  # 200 paired place-name-masked controls
```

Git omits `dataset_v1/images/` and `dataset_v1/hf_dataset/data/*.parquet`. To run local CLI baselines, install `tesseract` separately, export the test PNGs from `ds["test"]`, and run `topocontour-eval`:

```python
from pathlib import Path

Path("dataset_v1/images").mkdir(parents=True, exist_ok=True)
for row in ds["test"]:
    row["image"].save(f"dataset_v1/images/{row['item_id']}.png")
```

```bash
pip install -e .
topocontour-eval baselines \
  --manifest dataset_v1/test_manifest.jsonl \
  --img-root dataset_v1 \
  --out dataset_v1/eval_results/baselines_1500.json
```

OpenAI-compatible VLM and Inspect AI runner commands are documented in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Limitations

Historical 1:24,000 sheets use older NGVD29/NAD27 datums relative to modern NAVD88/NAD83 3DEP elevations; registration gates hold median vertical offset across the 209 kept HistoricalTopo crops to `0.112 CI` (within the `±1.0 CI` primary tolerance), though isolated spot heights can differ by a few feet. In `toponym_masked`, curved labels crossing dark railroad tracks can leave minor text fragments. Historical tiles span 2.08 km and modern tiles span 2.30 km (`1024×1024`).

## License and attribution

Code (`topocontour`, `topocontour-eval`) is Apache-2.0. The dataset (`test` and `toponym_masked` splits) is CC0-1.0 / Public Domain; map imagery and elevation data are courtesy of the US Geological Survey (Historical Topographic Map Collection, The National Map, and 3DEP 1/3-arc-second DEMs).
