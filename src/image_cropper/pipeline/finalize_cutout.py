#!/usr/bin/env python3
"""
Centers a cutout PNG onto a 250x250 transparent canvas.

Usage:
    python -m image_cropper.pipeline.finalize_cutout input.png [output.png]
    python -m image_cropper.pipeline.finalize_cutout input_dir/ output_dir/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

from image_cropper.errors import ImageCropperError, ValidationError
from image_cropper.validation import validate_input_path, validate_output_path

CANVAS_LARGE: tuple[int, int] = (250, 250)
CANVAS_SMALL: tuple[int, int] = (180, 180)
CANVAS_SIZE = CANVAS_LARGE  # kept for any external references
SUPPORTED_EXTENSIONS: set[str] = {".png", ".webp"}


def center_on_canvas(src: Path, dst: Path, canvas_size: str = "auto") -> bool:
    """Center the non-transparent region of ``src`` onto an RGBA canvas.

    canvas_size controls the output dimensions:
      "auto" — 180×180 when the content fits there, 250×250 otherwise
      "180"  — always 180×180 (downscale if content is larger)
      "250"  — always 250×250 (downscale if content is larger)

    Returns True if a file was written, False if the input was fully
    transparent (no output produced).
    """
    validate_input_path(src, SUPPORTED_EXTENSIONS)
    validate_output_path(dst)

    img = Image.open(src).convert("RGBA")

    bbox = img.getbbox()
    if bbox is None:
        print(f"  skip (fully transparent): {src.name}")
        return False
    cropped = img.crop(bbox)

    iw, ih = cropped.size
    if canvas_size == "auto":
        target = CANVAS_SMALL if (iw <= CANVAS_SMALL[0] and ih <= CANVAS_SMALL[1]) else CANVAS_LARGE
    elif canvas_size == "180":
        target = CANVAS_SMALL
    else:
        target = CANVAS_LARGE

    if iw > target[0] or ih > target[1]:
        cropped.thumbnail(target, Image.LANCZOS)
        iw, ih = cropped.size

    assert iw <= target[0] and ih <= target[1], (
        f"thumbnail produced oversize image: {(iw, ih)} > {target}"
    )

    canvas = Image.new("RGBA", target, (0, 0, 0, 0))
    x = (target[0] - iw) // 2
    y = (target[1] - ih) // 2
    canvas.paste(cropped, (x, y), cropped)

    assert canvas.size == target, f"canvas size drift: {canvas.size}"

    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst, format="PNG")
    print(f"  {src.name} → {dst}  [{target[0]}×{target[1]}]")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Center cutout(s) on a transparent canvas")
    parser.add_argument("input", help="Input PNG file or directory")
    parser.add_argument(
        "output", nargs="?", help="Output PNG file or directory (default: alongside input)"
    )
    parser.add_argument(
        "--canvas-size",
        choices=["auto", "250", "180"],
        default="auto",
        dest="canvas_size",
        help="Output canvas size: auto selects 180×180 for small content, 250×250 otherwise",
    )
    args = parser.parse_args()

    try:
        src = Path(args.input)
        if not src.exists():
            raise ValidationError(f"input path does not exist: {src}")

        if src.is_dir():
            files = sorted(f for f in src.glob("*.png") if f.suffix.lower() in SUPPORTED_EXTENSIONS)
            if not files:
                raise ValidationError(f"no PNG files found in {src}")
            out_dir = Path(args.output) if args.output else src.parent / (src.name + "_finalized")
            for f in files:
                center_on_canvas(f, out_dir / f.name, args.canvas_size)
        else:
            dst = Path(args.output) if args.output else src.with_name(src.stem + "_final.png")
            center_on_canvas(src, dst, args.canvas_size)
    except ImageCropperError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
