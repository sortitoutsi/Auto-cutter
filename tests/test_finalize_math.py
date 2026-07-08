"""Tests for `pipeline.finalize_cutout.center_on_canvas` behaviour.

The function centres the non-transparent bounding box of the input on a
transparent RGBA canvas. `canvas_size` selects the output dimensions:
"auto" picks 180×180 when the content fits there and 250×250 otherwise;
"180"/"250" force a size (downscaling oversized content). We don't have a
pure-math extracted helper, so we test via the file API on tiny synthetic
inputs, pinning every canvas-selection branch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from image_cropper.pipeline.finalize_cutout import (
    CANVAS_SIZE,
    CANVAS_SMALL,
    center_on_canvas,
)


def _make_cutout(path: Path, size: tuple[int, int], opaque_box: tuple[int, int, int, int]) -> None:
    """Write a small RGBA PNG with a single opaque rectangle inside it."""
    arr = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    x0, y0, x1, y1 = opaque_box
    arr[y0:y1, x0:x1, :3] = [200, 50, 50]
    arr[y0:y1, x0:x1, 3] = 255
    Image.fromarray(arr, "RGBA").save(path, format="PNG")


def test_canvas_size_constants() -> None:
    assert CANVAS_SIZE == (250, 250)
    assert CANVAS_SMALL == (180, 180)


def test_centre_small_cutout_auto_picks_180(tmp_path: Path) -> None:
    src = tmp_path / "in.png"
    dst = tmp_path / "out.png"
    _make_cutout(src, size=(80, 80), opaque_box=(10, 10, 70, 70))  # 60x60 opaque region
    center_on_canvas(src, dst)

    out = Image.open(dst)
    assert out.mode == "RGBA"
    # 60x60 content fits the small canvas, so auto mode selects 180x180.
    assert out.size == CANVAS_SMALL
    alpha = np.array(out)[:, :, 3]
    # margin = (180 - 60) / 2 = 60 on each side.
    assert alpha[59, 90] == 0  # just above top edge
    assert alpha[60, 90] == 255  # inside top edge of subject
    assert alpha[119, 90] == 255  # inside bottom edge
    assert alpha[120, 90] == 0  # just below bottom edge
    assert alpha[90, 59] == 0  # just left of subject
    assert alpha[90, 60] == 255  # inside left edge


def test_centre_small_cutout_explicit_250(tmp_path: Path) -> None:
    src = tmp_path / "in.png"
    dst = tmp_path / "out.png"
    _make_cutout(src, size=(80, 80), opaque_box=(10, 10, 70, 70))  # 60x60 opaque region
    center_on_canvas(src, dst, canvas_size="250")

    out = Image.open(dst)
    assert out.mode == "RGBA"
    assert out.size == CANVAS_SIZE
    alpha = np.array(out)[:, :, 3]
    # margin = (250 - 60) / 2 = 95 on each side.
    assert alpha[94, 124] == 0  # just outside top edge
    assert alpha[95, 125] == 255  # inside top-left corner of subject
    assert alpha[154, 124] == 255  # inside bottom-left corner
    assert alpha[155, 124] == 0  # just outside bottom edge


def test_auto_picks_250_when_content_exceeds_180(tmp_path: Path) -> None:
    src = tmp_path / "in.png"
    dst = tmp_path / "out.png"
    _make_cutout(src, size=(220, 220), opaque_box=(10, 10, 210, 210))  # 200x200 opaque region
    center_on_canvas(src, dst)

    out = Image.open(dst)
    assert out.size == CANVAS_SIZE
    alpha = np.array(out)[:, :, 3]
    # margin = (250 - 200) / 2 = 25 on each side; no downscaling happened.
    assert alpha[24, 125] == 0
    assert alpha[25, 125] == 255
    assert alpha[224, 125] == 255
    assert alpha[225, 125] == 0


def test_explicit_180_downscales_large_content(tmp_path: Path) -> None:
    src = tmp_path / "in.png"
    dst = tmp_path / "out.png"
    _make_cutout(src, size=(220, 220), opaque_box=(10, 10, 210, 210))  # 200x200 opaque region
    center_on_canvas(src, dst, canvas_size="180")

    out = Image.open(dst)
    assert out.size == CANVAS_SMALL
    # 200x200 content thumbnailed down to fill the whole 180x180 canvas.
    alpha = np.array(out)[:, :, 3]
    assert (alpha > 0).sum() > 0.9 * 180 * 180


def test_oversized_cutout_is_thumbnailed(tmp_path: Path) -> None:
    src = tmp_path / "big.png"
    dst = tmp_path / "out.png"
    _make_cutout(src, size=(500, 600), opaque_box=(0, 0, 500, 600))
    center_on_canvas(src, dst)
    out = Image.open(dst)
    assert out.size == CANVAS_SIZE
    # subject filled the entire input → after thumbnail, alpha should cover most of canvas
    alpha = np.array(out)[:, :, 3]
    assert (alpha > 0).sum() > 0.5 * 250 * 250


def test_fully_transparent_input_skips_write(tmp_path: Path) -> None:
    src = tmp_path / "blank.png"
    dst = tmp_path / "should_not_exist.png"
    arr = np.zeros((20, 20, 4), dtype=np.uint8)
    Image.fromarray(arr, "RGBA").save(src, format="PNG")
    center_on_canvas(src, dst)
    assert not dst.exists()
