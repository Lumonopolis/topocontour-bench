"""Vision-OCR-powered alphabetic toponym masking for the anti-memorization control split."""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .vision_ocr import ocr_pil_image

_SKIP_SHORT = {"BM", "FT", "CI", "NE", "NW", "SE", "SW", "US", "MI", "KM", "NO", "PB", "WT"}
_ALLOW_2LETTER = {"MT", "CR", "PK", "CH", "RD", "BR", "FK", "PT", "ST", "CO", "LN", "DR", "AV"}


def _is_toponym_token(text: str, quad: list[list[float]], img_w: int = 1024, img_h: int = 1024) -> bool:
    raw = text.strip().strip(".,;:'\"()[]{}")
    if not raw:
        return False
    letters = re.sub(r"[^A-Za-z]", "", raw)
    digits = re.sub(r"[^0-9]", "", raw)
    if not letters:
        return False
    # NEVER mask numeric elevations, benchmarks, road numbers (e.g. 5850, x5866, 4WD, T35S, PB41)
    # Only allow hyphenated place names with clear alphabetic majority like "2-Timing"
    if digits and not (len(letters) >= 4 and len(digits) <= 1):
        return False
    up = letters.upper()
    if up in _SKIP_SHORT:
        return False
    xs = [pt[0] for pt in quad]
    ys = [pt[1] for pt in quad]
    bw = max(xs) - min(xs)
    bh = max(ys) - min(ys)
    if bw > 480 or bh > 220:
        return False
    cx = sum(xs) / 4.0
    cy = sum(ys) / 4.0
    if img_w >= 800 and img_h >= 800 and cx < 330 and cy < 85:
        return False
    if len(letters) >= 3:
        return True
    if len(letters) == 2 and up in _ALLOW_2LETTER:
        return True
    # Spaced-out map banner letters (e.g., "N A T I O N A L", "F O R E S T", "R I V E R")
    if len(letters) == 1 and raw.isupper() and max(bw, bh) >= 16:
        return True
    return False


def _expand_quad(quad: list[list[float]], pad: float, w: int, h: int) -> list[tuple[float, float]]:
    cx = sum(p[0] for p in quad) / 4.0
    cy = sum(p[1] for p in quad) / 4.0
    out: list[tuple[float, float]] = []
    for px, py in quad:
        vx, vy = px - cx, py - cy
        norm = max((vx * vx + vy * vy) ** 0.5, 1.0)
        nx = min(max(px + pad * (vx / norm), 0.0), float(w - 1))
        ny = min(max(py + pad * (vy / norm), 0.0), float(h - 1))
        out.append((nx, ny))
    return out


def _mask_tokens_on_array(arr: np.ndarray, tokens: list[dict[str, Any]]) -> int:
    h, w, _ = arr.shape
    n_masked = 0
    for tok in tokens:
        if float(tok.get("conf", 0.0)) < 0.22:
            continue
        quad = tok["quad"]
        if not _is_toponym_token(tok["text"], quad, img_w=w, img_h=h):
            continue
        exp = _expand_quad(quad, pad=5.0, w=w, h=h)
        xs = [p[0] for p in exp]
        ys = [p[1] for p in exp]
        x0, y0 = max(0, int(min(xs))), max(0, int(min(ys)))
        x1, y1 = min(w, int(max(xs)) + 1), min(h, int(max(ys)) + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue

        # Rasterize exact tight rotated quad inside ROI
        roi_w, roi_h = x1 - x0, y1 - y0
        poly_img = Image.new("L", (roi_w, roi_h), 0)
        ImageDraw.Draw(poly_img).polygon([(px - x0, py - y0) for px, py in exp], fill=255)
        in_poly = np.asarray(poly_img) > 0

        # Sample clean local non-ink background color from 8px ring around ROI
        rx0, ry0 = max(0, x0 - 8), max(0, y0 - 8)
        rx1, ry1 = min(w, x1 + 8), min(h, y1 + 8)
        ring = arr[ry0:ry1, rx0:rx1]
        ring_lum = 0.299 * ring[:, :, 0] + 0.587 * ring[:, :, 1] + 0.114 * ring[:, :, 2]
        bg_px = ring[ring_lum > 185]
        if len(bg_px) >= 10:
            fill_rgb = np.median(bg_px, axis=0).astype(np.uint8)
        else:
            fill_rgb = np.array([245, 244, 236], dtype=np.uint8)

        sub = arr[y0:y1, x0:x1]
        r = sub[:, :, 0].astype(np.int16)
        g = sub[:, :, 1].astype(np.int16)
        b = sub[:, :, 2].astype(np.int16)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

        # Protect brown contour ink: warm earthy hue where R > G > B and (R - B) >= 16 and (G - B) >= 6
        is_brown_contour = (r > g) & (g > b) & ((r - b) >= 16) & ((g - b) >= 6) & ((r - g) <= 45)
        # Erase black/dark-gray text (including anti-aliased edges), blue hydro text, and vivid red overprint text
        is_black_text = (lum < 212) & (chroma < 46)
        is_blue_text = (b > r + 8) & (lum < 220)
        is_red_text = (r > g + 35) & (r > b + 35) & (lum < 205)
        erase = in_poly & (~is_brown_contour) & (is_black_text | is_blue_text | is_red_text)
        if np.any(erase):
            sub[erase] = fill_rgb
            arr[y0:y1, x0:x1] = sub
            n_masked += 1
    return n_masked


def _mask_toponyms_tesseract_fallback(img: Image.Image) -> tuple[Image.Image, int]:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    with tempfile.NamedTemporaryFile(suffix=".png") as tf:
        img.save(tf.name)
        proc = subprocess.run(["tesseract", tf.name, "stdout", "--psm", "11", "tsv"], capture_output=True, text=True, check=False)
    toks: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        try:
            conf = float(cols[10]) / 100.0
        except ValueError:
            continue
        bx, by, bw, bh = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
        toks.append({"text": cols[11].strip(), "conf": conf, "quad": [[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]]})
    n_masked = _mask_tokens_on_array(arr, toks)
    return Image.fromarray(arr), n_masked


def _tesseract_banner_letters(img: Image.Image) -> list[dict[str, Any]]:
    """Supplement Vision OCR with Tesseract sparse mode strictly for giant spaced banner letters (e.g. N A T I O N A L)."""
    if not shutil.which("tesseract"):
        return []
    with tempfile.NamedTemporaryFile(suffix=".png") as tf:
        img.save(tf.name)
        proc = subprocess.run(["tesseract", tf.name, "stdout", "--psm", "11", "tsv"], capture_output=True, text=True, check=False)
    toks: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        try:
            conf = float(cols[10]) / 100.0
        except ValueError:
            continue
        txt = cols[11].strip()
        bx, by, bw, bh = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
        if conf >= 0.25 and re.fullmatch(r"[A-Z]", txt) and max(bw, bh) >= 20 and min(bw, bh) >= 8 and max(bw, bh) <= 120:
            toks.append({"text": txt, "conf": conf, "quad": [[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]]})
    return toks


def mask_toponyms(img: Image.Image, precomputed_tokens: list[dict[str, Any]] | None = None) -> tuple[Image.Image, int]:
    """Erase printed alphabetic place-name tokens while preserving ALL elevation digits and brown contour lines."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    if precomputed_tokens is not None:
        toks = list(precomputed_tokens) + _tesseract_banner_letters(img)
        n_masked = _mask_tokens_on_array(arr, toks)
        return Image.fromarray(arr), n_masked
    if platform.system() == "Darwin" and shutil.which("swiftc"):
        toks = ocr_pil_image(img, multi_angle=True) + _tesseract_banner_letters(img)
        n_masked = _mask_tokens_on_array(arr, toks)
        return Image.fromarray(arr), n_masked
    return _mask_toponyms_tesseract_fallback(img)
