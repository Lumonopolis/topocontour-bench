"""Colorblind-safe cartographic overlay renderer and visual QA contact sheet builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .tasks import TaskSpec

PALETTE = {
    "magenta": (216, 27, 96),   # Okabe-Ito / colorblind-safe crimson-magenta
    "blue": (0, 102, 238),      # vivid blue
    "orange": (230, 81, 0),     # vivid orange-vermilion
    "black": (20, 20, 20),
    "white": (255, 255, 255),
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_crosshair(dr: ImageDraw.ImageDraw, x: int, y: int, label: str, color: tuple[int, int, int], font: Any) -> None:
    # Open crosshair ring + tiny center gap so underlying contour lines remain 100% readable!
    r = 16
    arm = 24
    # White halo first
    dr.ellipse((x - r, y - r, x + r, y + r), outline=PALETTE["white"], width=6)
    for (x0, y0, x1, y1) in [
        (x - arm, y, x - 6, y),
        (x + 6, y, x + arm, y),
        (x, y - arm, x, y - 6),
        (x, y + 6, x, y + arm),
    ]:
        dr.line((x0, y0, x1, y1), fill=PALETTE["white"], width=5)
    # Colored crosshair
    dr.ellipse((x - r, y - r, x + r, y + r), outline=color, width=3)
    for (x0, y0, x1, y1) in [
        (x - arm, y, x - 6, y),
        (x + 6, y, x + arm, y),
        (x, y - arm, x, y - 6),
        (x, y + 6, x, y + arm),
    ]:
        dr.line((x0, y0, x1, y1), fill=color, width=2)
    dr.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)

    # Label badge offset to upper-right (clamped inside canvas)
    lx = min(max(x + 20, 12), 960)
    ly = min(max(y - 34, 12), 970)
    bbox = dr.textbbox((lx, ly), label, font=font)
    pad = 5
    dr.rounded_rectangle(
        (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
        radius=5,
        fill=PALETTE["white"],
        outline=color,
        width=2,
    )
    dr.text((lx, ly), label, fill=color, font=font)


def _draw_legend_and_scale(img: Image.Image, ci_ft: float, px_m: float) -> None:
    dr = ImageDraw.Draw(img)
    font = _load_font(18)
    # Top-left metadata pill: Contour Interval + crisp vector North arrow (zero Unicode tofu!) + 500 m scale bar
    bar_m = 500
    bar_px = int(round(bar_m / px_m))
    box_w = max(310, bar_px + 115)
    dr.rounded_rectangle((14, 14, 14 + box_w, 88), radius=8, fill=(255, 255, 255), outline=(40, 40, 40), width=2)
    dr.text((26, 22), f"CI: {ci_ft:g} ft   |   North", fill=(20, 20, 20), font=font)
    # Vector North arrow right beside "North"
    ax = 212
    ay_top, ay_bot = 21, 41
    dr.line((ax, ay_bot, ax, ay_top + 6), fill=(20, 20, 20), width=3)
    dr.polygon([(ax, ay_top), (ax - 6, ay_top + 9), (ax + 6, ay_top + 9)], fill=(20, 20, 20))
    # Scale bar
    bx0, by0 = 26, 64
    dr.line((bx0, by0, bx0 + bar_px, by0), fill=(20, 20, 20), width=4)
    dr.line((bx0, by0 - 6, bx0, by0 + 6), fill=(20, 20, 20), width=3)
    dr.line((bx0 + bar_px, by0 - 6, bx0 + bar_px, by0 + 6), fill=(20, 20, 20), width=3)
    dr.text((bx0 + bar_px + 10, by0 - 11), f"{bar_m} m", fill=(20, 20, 20), font=font)


def render_task_image(base_img: Image.Image, spec: TaskSpec) -> Image.Image:
    img = base_img.copy().convert("RGB")
    dr = ImageDraw.Draw(img)
    font_lbl = _load_font(22)
    font_sm = _load_font(17)

    # 1. Segments (relative_slope)
    for seg in spec.overlays.get("segments", []):
        col = PALETTE[seg["color"]]
        p0, p1 = tuple(seg["p0"]), tuple(seg["p1"])
        dr.line((p0[0], p0[1], p1[0], p1[1]), fill=PALETTE["white"], width=8)
        dr.line((p0[0], p0[1], p1[0], p1[1]), fill=col, width=4)
        _draw_crosshair(dr, p0[0], p0[1], seg["labels"][0], col, font_lbl)
        _draw_crosshair(dr, p1[0], p1[1], seg["labels"][1], col, font_lbl)

    # 2. Routes (min_ascent_route)
    routes = spec.overlays.get("routes", [])
    ep = spec.overlays.get("endpoints", {})
    ep_pts = [tuple(ep["A"]), tuple(ep["B"])] if "A" in ep and "B" in ep else []
    for idx_r, rt in enumerate(routes):
        col = PALETTE[rt["color"]]
        pts = [tuple(p) for p in rt["points"]]
        if len(pts) >= 2:
            dr.line(pts, fill=PALETTE["white"], width=9, joint="curve")
            dr.line(pts, fill=col, width=5, joint="curve")
            # Sample dense polyline points and pick label anchor farthest from endpoints & other route
            if len(pts) == 2:
                dense = [
                    (
                        int(round(pts[0][0] + (pts[1][0] - pts[0][0]) * f)),
                        int(round(pts[0][1] + (pts[1][1] - pts[0][1]) * f)),
                    )
                    for f in (0.35, 0.50, 0.65)
                ]
            else:
                dense = pts[max(1, len(pts) // 4) : max(2, (3 * len(pts)) // 4)]
            other_pts = [tuple(p) for j, r2 in enumerate(routes) if j != idx_r for p in r2["points"]]
            def _score_pt(pt: tuple[int, int]) -> float:
                d_ep = min((abs(pt[0] - e[0]) + abs(pt[1] - e[1]) for e in ep_pts), default=500)
                d_ot = min((abs(pt[0] - o[0]) + abs(pt[1] - o[1]) for o in other_pts), default=200)
                return min(d_ep, 180) + 0.8 * d_ot
            best_pt = max(dense, key=_score_pt)
            lx = min(max(best_pt[0] + 12, 16), 885)
            ly = min(max(best_pt[1] - 28, 96), 975)
            bbox = dr.textbbox((lx, ly), rt["name"], font=font_sm)
            dr.rounded_rectangle((bbox[0] - 5, bbox[1] - 4, bbox[2] + 5, bbox[3] + 4), radius=5, fill=PALETTE["white"], outline=col, width=2)
            dr.text((lx, ly), rt["name"], fill=col, font=font_sm)

    if "endpoints" in spec.overlays:
        ep = spec.overlays["endpoints"]
        _draw_crosshair(dr, ep["A"][0], ep["A"][1], "A", PALETTE["black"], font_lbl)
        _draw_crosshair(dr, ep["B"][0], ep["B"][1], "B", PALETTE["black"], font_lbl)

    # 3. Standalone pins
    for pin in spec.overlays.get("pins", []):
        col = PALETTE[pin["color"]]
        _draw_crosshair(dr, pin["xy"][0], pin["xy"][1], pin["label"], col, font_lbl)

    _draw_legend_and_scale(img, spec.contour_interval_ft, spec.px_m)
    return img


def build_contact_sheet(
    items: list[tuple[TaskSpec, Path]],
    out_path: Path,
    cols: int = 4,
    tile_size: int = 440,
) -> Path:
    """Build a crisp annotated visual QA contact sheet (modern + historical across all 6 families)."""
    rows = (len(items) + cols - 1) // cols
    header_h = 46
    pad = 12
    canvas_w = cols * (tile_size + pad) + pad
    canvas_h = rows * (tile_size + header_h + pad) + pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (242, 244, 247))
    dr = ImageDraw.Draw(sheet)
    font = _load_font(15)

    for idx, (spec, img_path) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_size + pad)
        y0 = pad + r * (tile_size + header_h + pad)
        im = Image.open(img_path).convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0, y0 + header_h))
        split_tag = {"historical_unshaded": "HIST", "modern_shaded": "MOD", "toponym_masked": "MASK"}.get(spec.split, spec.split.upper()[:4])
        title = f"{spec.task_family} [{split_tag}/{spec.state}]"
        gt_str = f"GT: {spec.ground_truth} (CI {spec.contour_interval_ft:g}ft)"
        dr.rectangle((x0, y0, x0 + tile_size, y0 + header_h), fill=(24, 28, 36))
        dr.text((x0 + 8, y0 + 4), title, fill=(255, 255, 255), font=font)
        dr.text((x0 + 8, y0 + 24), gt_str, fill=(130, 225, 195), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    return out_path


def build_blind_test_sheet(
    items: list[tuple[TaskSpec, Path]],
    out_path: Path,
    cols: int = 3,
    tile_size: int = 620,
) -> Path:
    """Build a 6-tile blind human-solvability sheet (NO ground truth in headers!)."""
    rows = (len(items) + cols - 1) // cols
    header_h = 52
    pad = 14
    canvas_w = cols * (tile_size + pad) + pad
    canvas_h = rows * (tile_size + header_h + pad) + pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (242, 244, 247))
    dr = ImageDraw.Draw(sheet)
    font = _load_font(17)
    font_sub = _load_font(15)

    prompts_short = {
        "point_elevation": "Estimate ground elevation at A (ft)",
        "relative_slope": "Steeper segment: A-B (blue) or C-D (orange)?",
        "landform_class": "Landform at A: peak / saddle / valley / closed_depression?",
        "water_flow_bearing": "Initial downhill flow from A: N/NE/E/SE/S/SW/W/NW?",
        "line_of_sight": "Unobstructed terrain line of sight A to B: yes or no?",
        "min_ascent_route": "Less total uphill climb A to B: Route 1 (blue) or Route 2 (orange)?",
    }

    for idx, (spec, img_path) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_size + pad)
        y0 = pad + r * (tile_size + header_h + pad)
        im = Image.open(img_path).convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0, y0 + header_h))
        split_tag = {"historical_unshaded": "HIST", "modern_shaded": "MOD", "toponym_masked": "MASK"}.get(spec.split, spec.split.upper()[:4])
        title = f"BLIND #{idx+1} · {spec.task_family} [{split_tag}/{spec.state}] (CI {spec.contour_interval_ft:g} ft)"
        dr.rectangle((x0, y0, x0 + tile_size, y0 + header_h), fill=(24, 28, 36))
        dr.text((x0 + 10, y0 + 5), title, fill=(255, 255, 255), font=font)
        dr.text((x0 + 10, y0 + 28), prompts_short[spec.task_family], fill=(246, 211, 122), font=font_sub)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    return out_path
