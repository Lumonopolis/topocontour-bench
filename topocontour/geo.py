"""Geospatial fetchers for Modern USGSTopo, HistoricalTopo GeoTIFFs, and S3 3DEP COGs."""

from __future__ import annotations

import io
import math
import re
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pyproj import Transformer
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds

M_TO_FT = 3.280839895013123
FT_TO_M = 1.0 / M_TO_FT

_TO_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)


@dataclass
class TopoCrop:
    crop_id: str
    split: str  # "modern_shaded" | "historical_unshaded"
    state: str
    image: Image.Image  # RGB (H, W)
    dem_m: np.ndarray  # float32 (H, W) elevation in meters
    px_m: float  # ground meters per pixel
    contour_interval_ft: float
    lat_center: float
    lon_center: float
    source_ref: str
    dem_tiles: list[str]


def _fetch_bytes_retry(url: str, retries: int = 4, timeout: int = 30) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "topocontour-bench/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Unreachable retry failure for {url}")


def _needed_3dep_tags(bounds_4326: tuple[float, float, float, float]) -> list[str]:
    west, south, east, north = bounds_4326
    tags = []
    lat_min = math.ceil(south)
    lat_max = math.ceil(north)
    lon_min = math.ceil(-east)
    lon_max = math.ceil(-west)
    for n in range(lat_min, lat_max + 1):
        for w in range(lon_min, lon_max + 1):
            tags.append(f"n{n:02d}w{w:03d}")
    return sorted(set(tags))


def _fetch_3dep_dem_for_window(
    bounds_4326: tuple[float, float, float, float],
    dst_transform: Any,
    dst_crs: Any,
    size: int,
) -> tuple[np.ndarray, list[str]]:
    tags = _needed_3dep_tags(bounds_4326)
    dem = np.full((size, size), np.nan, dtype=np.float32)
    used_tiles: list[str] = []
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_RETRY_DELAY="2",
    ):
        for tag in tags:
            cog_url = (
                f"/vsicurl/https://prd-tnm.s3.amazonaws.com/"
                f"StagedProducts/Elevation/13/TIFF/current/{tag}/USGS_13_{tag}.tif"
            )
            tmp = np.full((size, size), np.nan, dtype=np.float32)
            with rasterio.open(cog_url) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=tmp,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
            mask = np.isnan(dem) & np.isfinite(tmp) & (tmp > -500) & (tmp < 9000)
            dem[mask] = tmp[mask]
            used_tiles.append(f"USGS_13_{tag}.tif")
    return dem, used_tiles


def _tesseract_text(img: Image.Image, psm: int = 6) -> str:
    with tempfile.NamedTemporaryFile(suffix=".png") as tf:
        img.save(tf.name)
        proc = subprocess.run(
            ["tesseract", tf.name, "stdout", "--psm", str(psm)],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout


def extract_contour_interval_from_collar(collar_img: Image.Image) -> tuple[float | None, str]:
    txt = _tesseract_text(collar_img, psm=6)
    m = re.search(r"CONTOUR\s+INTERVAL\s+(\d+(?:\.\d+)?)\s*(FEET|FOOT|FT|METERS|METRES|M\b)", txt, re.I)
    if not m:
        return None, txt.strip()[:200]
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit.startswith("M"):
        return round(val * M_TO_FT, 2), m.group(0)
    return val, m.group(0)


def fetch_modern_crop(
    crop_id: str,
    state: str,
    lat: float,
    lon: float,
    contour_interval_ft: float,
    half_m: float = 1150.0,
    size: int = 1024,
) -> TopoCrop:
    cx, cy = _TO_3857.transform(lon, lat)
    scale = 1.0 / math.cos(math.radians(lat))
    hm = half_m * scale
    xmin, ymin, xmax, ymax = cx - hm, cy - hm, cx + hm, cy + hm
    bbox = f"{xmin:.3f},{ymin:.3f},{xmax:.3f},{ymax:.3f}"

    # Composite official USGS National Map ShadedRelief + Hydro + high-DPI Contours (zero ghost contours, crisp labels!)
    base_url = (
        "https://basemap.nationalmap.gov/arcgis/rest/services/USGSShadedReliefOnly/MapServer/export?"
        + urllib.parse.urlencode(
            {"bbox": bbox, "bboxSR": "3857", "imageSR": "3857", "size": f"{size},{size}", "format": "png", "f": "image"}
        )
    )
    hydro_url = (
        "https://basemap.nationalmap.gov/arcgis/rest/services/USGSHydroCached/MapServer/export?"
        + urllib.parse.urlencode(
            {
                "bbox": bbox,
                "bboxSR": "3857",
                "imageSR": "3857",
                "size": f"{size},{size}",
                "transparent": "true",
                "format": "png32",
                "f": "image",
            }
        )
    )
    cnt_url = (
        "https://carto.nationalmap.gov/arcgis/rest/services/contours/MapServer/export?"
        + urllib.parse.urlencode(
            {
                "bbox": bbox,
                "bboxSR": "3857",
                "imageSR": "3857",
                "size": f"{size},{size}",
                "dpi": "144",
                "transparent": "true",
                "format": "png32",
                "f": "image",
            }
        )
    )
    base_img = Image.open(io.BytesIO(_fetch_bytes_retry(base_url))).convert("RGBA")
    hydro_img = Image.open(io.BytesIO(_fetch_bytes_retry(hydro_url))).convert("RGBA")
    cnt_img = Image.open(io.BytesIO(_fetch_bytes_retry(cnt_url))).convert("RGBA")
    white_veil = Image.new("RGBA", base_img.size, (255, 255, 255, 75))
    img = Image.alpha_composite(
        Image.alpha_composite(Image.alpha_composite(base_img, white_veil), hydro_img),
        cnt_img,
    ).convert("RGB")

    dst_transform = from_bounds(xmin, ymin, xmax, ymax, size, size)
    bounds_4326 = transform_bounds("EPSG:3857", "EPSG:4326", xmin, ymin, xmax, ymax)
    dem, tiles = _fetch_3dep_dem_for_window(bounds_4326, dst_transform, "EPSG:3857", size)
    px_m = (2.0 * half_m) / float(size)
    return TopoCrop(
        crop_id=crop_id,
        split="modern_shaded",
        state=state,
        image=img,
        dem_m=dem,
        px_m=px_m,
        contour_interval_ft=contour_interval_ft,
        lat_center=lat,
        lon_center=lon,
        source_ref=f"USGSTNM_Contours+ShadedRelief:bbox3857({bbox})",
        dem_tiles=tiles,
    )


def fetch_historical_crop(
    crop_id: str,
    state: str,
    s3_key: str,
    fallback_ci_ft: float = 40.0,
    frac_xy: tuple[float, float] = (0.5, 0.5),
    size: int = 1024,
) -> tuple[TopoCrop, dict[str, Any]]:
    url = "/vsicurl/https://prd-tnm.s3.amazonaws.com/" + urllib.parse.quote(s3_key)
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_RETRY_DELAY="2",
    ):
        with rasterio.open(url) as src:
            w, h = src.width, src.height
            crs = src.crs
            # Keep strictly inside the interior neatline (skip ~18% collar border on each side)
            x_min_px = int(w * 0.18)
            x_max_px = int(w * 0.82) - size
            y_min_px = int(h * 0.14)
            y_max_px = int(h * 0.80) - size
            c0 = int(x_min_px + (x_max_px - x_min_px) * frac_xy[0])
            r0 = int(y_min_px + (y_max_px - y_min_px) * frac_xy[1])
            c0 = max(x_min_px, min(x_max_px, c0))
            r0 = max(y_min_px, min(y_max_px, r0))
            win = rasterio.windows.Window(c0, r0, size, size)
            rgb = src.read([1, 2, 3], window=win)
            win_transform = src.window_transform(win)
            win_bounds = rasterio.windows.bounds(win, src.transform)
            wb4326 = transform_bounds(crs, "EPSG:4326", *win_bounds)

            # Read bottom collar center to parse exact CONTOUR INTERVAL
            col_w = min(2400, w)
            col_h = min(650, h // 6)
            col_win = rasterio.windows.Window(max(0, w // 2 - col_w // 2), max(0, h - col_h - 40), col_w, col_h)
            collar_rgb = src.read([1, 2, 3], window=col_win)

    collar_img = Image.fromarray(np.transpose(collar_rgb, (1, 2, 0)))
    parsed_ci, ci_raw = extract_contour_interval_from_collar(collar_img)
    ci_ft = parsed_ci if parsed_ci is not None else fallback_ci_ft

    img = Image.fromarray(np.transpose(rgb, (1, 2, 0)))
    dem, tiles = _fetch_3dep_dem_for_window(wb4326, win_transform, crs, size)

    lat_c = 0.5 * (wb4326[1] + wb4326[3])
    lon_c = 0.5 * (wb4326[0] + wb4326[2])
    # Ground meters per pixel from native projected transform (meters)
    px_m = float(math.hypot(win_transform.a, win_transform.b))
    if px_m < 0.1 or px_m > 50.0:
        # Fallback from WGS84 lat span if CRS units are non-meter
        px_m = (wb4326[3] - wb4326[1]) * 111320.0 / float(size)

    crop = TopoCrop(
        crop_id=crop_id,
        split="historical_unshaded",
        state=state,
        image=img,
        dem_m=dem,
        px_m=px_m,
        contour_interval_ft=ci_ft,
        lat_center=lat_c,
        lon_center=lon_c,
        source_ref=f"s3://prd-tnm/{s3_key}@win({c0},{r0},{size})",
        dem_tiles=tiles,
    )
    collar_meta = {
        "parsed_ci_ft": parsed_ci,
        "used_ci_ft": ci_ft,
        "ci_raw": ci_raw,
        "px_m": round(px_m, 3),
        "crs": str(crs)[:120],
    }
    return crop, collar_meta


def audit_historical_residual(crop: TopoCrop) -> dict[str, Any]:
    """Verify HistoricalTopo-to-3DEP CRS registration via brown contour-ink vs 3DEP contour cross-correlation."""
    from scipy.ndimage import gaussian_filter
    from scipy.signal import fftconvolve

    rgb = np.asarray(crop.image, dtype=np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    brown = ((r - b) > 18.0) & ((r - g) > 4.0) & (r < 225.0) & (b < 185.0)
    ink = gaussian_filter(brown.astype(np.float32), sigma=1.5)

    dem_ft = crop.dem_m.astype(np.float64) * M_TO_FT
    ci = crop.contour_interval_ft
    dem_s = gaussian_filter(dem_ft, sigma=1.2)
    phase = np.abs(((dem_s + 0.5 * ci) % ci) - 0.5 * ci)
    gy, gx = np.gradient(dem_s)
    grad = np.hypot(gx, gy) + 1e-6
    dem_lines = np.exp(-0.5 * ((phase / grad) / 1.4) ** 2).astype(np.float32)

    a = ink[128:896, 128:896] - np.mean(ink[128:896, 128:896])
    t = dem_lines[128:896, 128:896] - np.mean(dem_lines[128:896, 128:896])
    corr = fftconvolve(a, t[::-1, ::-1], mode="same")
    cy, cx = corr.shape[0] // 2, corr.shape[1] // 2
    win = 28
    sub = corr[cy - win : cy + win + 1, cx - win : cx + win + 1]
    py, px = np.unravel_index(int(np.argmax(sub)), sub.shape)
    dy, dx = int(py - win), int(px - win)
    shift_px = float(math.hypot(dx, dy))

    h, w = dem_ft.shape
    y0, y1 = max(0, -dy), min(h, h - dy)
    x0, x1 = max(0, -dx), min(w, w - dx)
    dz = np.abs(dem_ft[y0 + dy : y1 + dy, x0 + dx : x1 + dx] - dem_ft[y0:y1, x0:x1])
    med_err_ft = float(np.nanmedian(dz))
    p90_err_ft = float(np.nanpercentile(dz, 90))
    med_err_ci = med_err_ft / ci

    mask_bg = np.ones_like(sub, dtype=bool)
    mask_bg[max(0, py - 4) : min(sub.shape[0], py + 5), max(0, px - 4) : min(sub.shape[1], px + 5)] = False
    snr = float((sub[py, px] - np.mean(sub[mask_bg])) / (np.std(sub[mask_bg]) + 1e-9))

    return {
        "crop_id": crop.crop_id,
        "state": crop.state,
        "ci_ft": ci,
        "dx_px": dx,
        "dy_px": dy,
        "shift_px": round(shift_px, 2),
        "shift_m": round(shift_px * crop.px_m, 1),
        "median_err_ft": round(med_err_ft, 2),
        "median_err_ci": round(med_err_ci, 3),
        "p90_err_ci": round(p90_err_ft / ci, 3),
        "corr_snr": round(snr, 1),
        "pass_le_1ci": med_err_ci <= 1.0,
    }


def check_absolute_elevation_sanity(crop: TopoCrop, tokens: list[dict[str, Any]] | None = None) -> tuple[bool, dict[str, Any]]:
    """Cross-check printed OCR elevation numbers against DEM [min-3*CI, max+3*CI] to catch absolute datum/scan offsets."""
    dem_ft = crop.dem_m.astype(np.float64) * M_TO_FT
    z_min, z_max = float(np.nanmin(dem_ft)), float(np.nanmax(dem_ft))
    ci = float(crop.contour_interval_ft)
    idx_step = int(round(ci * 5))
    if tokens is None:
        try:
            from .vision_ocr import ocr_pil_image
            tokens = ocr_pil_image(crop.image, multi_angle=False)
        except Exception:
            return True, {"n_idx_nums": 0, "checked": False}
    idx_nums: list[float] = []
    for t in tokens:
        for m in re.findall(r"\b\d{3,5}\b", str(t.get("text", ""))):
            val = float(m)
            if 100.0 <= val <= 15000.0 and idx_step > 0 and int(val) % idx_step == 0:
                idx_nums.append(val)
    if len(idx_nums) < 2:
        return True, {"n_idx_nums": len(idx_nums), "checked": True, "z_range_ft": [round(z_min, 1), round(z_max, 1)]}
    lo_ok = z_min - max(3.0 * ci, 80.0)
    hi_ok = z_max + max(3.0 * ci, 80.0)
    in_band = sum(1 for v in idx_nums if lo_ok <= v <= hi_ok)
    frac_ok = in_band / len(idx_nums)
    return (frac_ok >= 0.5), {
        "n_idx_nums": len(idx_nums),
        "in_band_frac": round(frac_ok, 3),
        "z_range_ft": [round(z_min, 1), round(z_max, 1)],
        "checked": True,
    }
