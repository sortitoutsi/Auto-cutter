#!/usr/bin/env python3
"""Shared GUI constants and the per-image ``ImageEntry`` state container.

Extracted from gui.py so the worker threads (:mod:`image_cropper.gui_workers`)
and widgets (:mod:`image_cropper.gui_widgets`) can share them without importing
the whole main window.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────────
PYTHON = sys.executable  # GUI must be launched from the same venv as the scripts

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}

# Default output dir: ~/image-cropper-output (works on any OS,
# no assumption about a writable repo root).
DEFAULT_OUTPUT_DIR = Path.home() / "image-cropper-output"

# ── pipeline step definitions ──────────────────────────────────────────────────
STEPS = ["align", "crop_face", "remove_bg", "crop_portrait", "deglow", "center"]
STEP_LABEL = {
    "align": "1. Align Eyes",
    "crop_face": "2. Crop Face",
    "remove_bg": "3. Remove Background",
    "crop_portrait": "4. Crop Portrait",
    "deglow": "5. Deglow",
    "center": "6. Center on Canvas",
}
# Module names — invoked via `python -m image_cropper.pipeline.<module>`
STEP_MODULE = {
    "align": "image_cropper.pipeline.align",
    "crop_face": "image_cropper.pipeline.crop_source",
    "remove_bg": "image_cropper.pipeline.remove_background",
    "crop_portrait": "image_cropper.pipeline.crop_cutout",
    "deglow": "image_cropper.pipeline.deglow",
    "center": "image_cropper.pipeline.finalize_cutout",
}
# Short labels for the step strip in the viewer toolbar
STEP_SHORT = {
    "align": "Align",
    "crop_face": "Crop",
    "remove_bg": "Remove BG",
    "crop_portrait": "Portrait",
    "deglow": "Deglow",
    "center": "Center",
}

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_SKIPPED = "skipped"
STATUS_ERROR = "error"

STATUS_ICON = {
    STATUS_PENDING: "○",
    STATUS_RUNNING: "⟳",
    STATUS_DONE: "✓",
    STATUS_SKIPPED: "⊘",
    STATUS_ERROR: "✗",
}
STATUS_COLOR = {
    STATUS_PENDING: "#888",
    STATUS_RUNNING: "#4a9fd4",
    STATUS_DONE: "#4caf50",
    STATUS_SKIPPED: "#ff9800",
    STATUS_ERROR: "#f44336",
}

# ── image type categorization ──────────────────────────────────────────────────
IMG_TYPE_TRANSPARENT = "transparent"
IMG_TYPE_NON_TRANSPARENT = "non_transparent"
IMG_TYPE_FINAL = "final"

IMG_TYPE_LABELS = {
    IMG_TYPE_TRANSPARENT: "Transparent Source",
    IMG_TYPE_NON_TRANSPARENT: "Non-transparent Source",
    IMG_TYPE_FINAL: "Final Cutout",
}

IMG_TYPE_BADGE = {
    IMG_TYPE_TRANSPARENT: "[T]",
    IMG_TYPE_NON_TRANSPARENT: "[N]",
    IMG_TYPE_FINAL: "[★]",
}

# Steps that transparent-source images can skip (already have no background)
TRANSPARENT_SKIP_STEPS = frozenset({"align", "crop_face", "remove_bg"})


def _detect_image_type(path: Path) -> str:
    """Auto-detect image type: transparent if image has an alpha channel."""
    try:
        from PIL import Image as PilImage  # noqa: PLC0415
        with PilImage.open(path) as img:
            has_alpha = img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            )
        return IMG_TYPE_TRANSPARENT if has_alpha else IMG_TYPE_NON_TRANSPARENT
    except Exception:
        return IMG_TYPE_NON_TRANSPARENT


# ── image entry ────────────────────────────────────────────────────────────────
class ImageEntry:
    """Per-image state container for one loaded image.

    Tracks the original source path, the output file produced by each completed
    pipeline step, the per-step status strings, and the optional eye-alignment
    debug overlay.  One ImageEntry is created for every file the user loads;
    the GUI list widget holds a reference and updates the entry in-place as
    steps complete.
    """

    def __init__(self, path: Path):
        self.original = path
        self.name = path.name
        self.image_type: str = _detect_image_type(path)
        # step output paths (set after each step runs)
        self.outputs: dict[str, Path] = {}
        # step statuses — transparent images pre-mark skippable steps
        self.statuses: dict[str, str] = {
            s: (
                STATUS_SKIPPED
                if s in TRANSPARENT_SKIP_STEPS and self.image_type == IMG_TYPE_TRANSPARENT
                else STATUS_PENDING
            )
            for s in STEPS
        }
        # per-step debug images: step → sorted list of debug image paths
        self.debug_images: dict[str, list[Path]] = {}
        # approved for upload batches
        self.approved: bool = False

    def latest_output(self) -> Path | None:
        """Most recent step output, or original."""
        for step in reversed(STEPS):
            if step in self.outputs and self.outputs[step].exists():
                return self.outputs[step]
        return self.original
