---
license: cc0-1.0
language:
- en
task_categories:
- visual-question-answering
- image-text-to-text
tags:
- cartography
- topography
- contour-maps
- spatial-reasoning
- geospatial
- vision-language-models
- benchmark
- usgs
pretty_name: TopoContour-Bench
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test-*.parquet
  - split: toponym_masked
    path: data/toponym_masked-*.parquet
---

# TopoContour-Bench v1.0

Test whether a vision-language model reads terrain elevation, slope, landforms, drainage, line of sight, and minimum-ascent routes off USGS topographic maps. TopoContour-Bench v1.0 includes 1,500 questions on 339 map crops (1024×1024, 1:24,000, across 27 US states) plus 200 masked variants, paired with co-registered 3DEP 1/3-arc-second (~10 m) elevation ground truth.

[Interactive Space](https://huggingface.co/spaces/Lumonopolis/topocontour-bench) · [GitHub](https://github.com/Lumonopolis/topocontour-bench) · [Methodology and Baselines](docs/METHODOLOGY.md)

![USGS 1:24,000 topographic map beside a paper key. A pink crosshair marks 571 ft on white high ground; four AI vision models guessed 380 to 460 ft in the purple lower-elevation band (Claude Haiku 5.5 and Gemma 4 31B 460 ft, Claude Sonnet 5.5 390 ft, Gemma 4 26B A4B 380 ft).](docs/assets/topocontour-hero.png)

## Why use it

- **Unshaded historical and shaded modern maps:** Combines 900 historical and 600 modern questions from 209 unshaded HistoricalTopo (2.08 km) and 130 shaded National Map (2.30 km) crops (only the 200 toponym-masked items are paired).
- **Six terrain-reasoning tasks:** Grades `point_elevation` (300), `relative_slope` (250), `landform_class` (250, including 62 tick-hachured karst depressions), `water_flow_bearing` (250), `line_of_sight` (250, corrected for Earth's curvature), and `min_ascent_route` (200, where the winning route is always longer in 2D distance).
- **Toponym-masked controls:** 200 `toponym_masked` HistoricalTopo tiles erase alphabetic place names while preserving contour ink and elevation digits.

## Evaluation summary (60-item stratified slice: 36 historical, 24 modern)

| Model | Overall Exact | Relaxed | Historical / Modern | Truncated |
|---|---:|---:|---:|---:|
| Claude Sonnet 5.5 | 76.7% | 85.0% | 75.0% / 79.2% | 0 / 60 |
| Claude Haiku 5.5 | 55.0% | 61.7% | 44.4% / 70.8% | 0 / 60 |
| Gemma 4 31B | 46.7% | 61.7% | 44.4% / 50.0% | 0 / 60 |
| Gemma 4 26B A4B | 46.7% | 58.3% | 38.9% / 58.3% | 3 / 60 |

Across the four models, 35 of 40 slope answers were correct, compared with 12 of 40 elevation estimates within one contour interval; Gemma 4 26B A4B hit the length limit on 3/60 items (3 empty replies). On all 1,500 core items, chance scores 30.6% macro average, Tesseract OCR + IDW scores 31.3% macro average, and a shortest-2D decoy scores 0.0% on `min_ascent_route`. Exact model slugs, per-family scores, failure analyses, and registration metrics live in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Loading and schema

```bash
pip install datasets pillow
```

```python
from datasets import load_dataset

ds = load_dataset("Lumonopolis/topocontour-bench")
sample = ds["test"][0]            # 1,500 core maps (1024x1024 PIL.Image)
masked = ds["toponym_masked"][0]  # 200 paired place-name-masked controls
```

Each Parquet row contains `item_id`, `crop_id`, `split`, `state`, `task_family`, `contour_interval_ft`, `px_m`, `image` (`1024×1024` RGB PNG), `question`, `answer_type`, `choices`, `ground_truth`, `overlays_json`, `diagnostics_json`, and `paired_source_id`. Dataset files are CC0-1.0 / Public Domain (imagery and 3DEP elevation data courtesy of the US Geological Survey); evaluation code is Apache-2.0.
