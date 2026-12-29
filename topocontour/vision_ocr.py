"""macOS Vision.VNRecognizeTextRequest OCR wrapper with exact rotated word quads."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from typing import Any

from PIL import Image

_SWIFT_SRC = Path(__file__).with_name("vision_ocr.swift")
_BIN_PATH = Path(__file__).with_name("_vision_ocr_bin")


def ensure_vision_binary() -> Path | None:
    if platform.system() != "Darwin" or not shutil.which("swiftc"):
        return None
    if _BIN_PATH.exists() and _BIN_PATH.stat().st_mtime >= _SWIFT_SRC.stat().st_mtime:
        return _BIN_PATH
    proc = subprocess.run(
        ["swiftc", "-O", str(_SWIFT_SRC), "-o", str(_BIN_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to compile vision_ocr.swift: {proc.stderr}")
    return _BIN_PATH


def ocr_image_paths(paths: list[Path], multi_angle: bool = False, batch_size: int = 24) -> dict[str, list[dict[str, Any]]]:
    """Run native macOS Vision OCR across image paths, returning word-level quads."""
    bin_path = ensure_vision_binary()
    if bin_path is None:
        raise RuntimeError("macOS Vision OCR requires macOS with swiftc installed.")
    out: dict[str, list[dict[str, Any]]] = {}
    for i in range(0, len(paths), batch_size):
        chunk = [str(p) for p in paths[i : i + batch_size]]
        cmd = [str(bin_path)] + (["--multi-angle"] if multi_angle else []) + chunk
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out.update(json.loads(proc.stdout))
    return out


def ocr_pil_image(img: Image.Image, multi_angle: bool = False) -> list[dict[str, Any]]:
    with tempfile.NamedTemporaryFile(suffix=".png") as tf:
        img.save(tf.name)
        res = ocr_image_paths([Path(tf.name)], multi_angle=multi_angle)
        return res.get(tf.name, [])
