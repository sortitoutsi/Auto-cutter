#!/usr/bin/env python3
"""Submit a processed cutout back to sortitoutsi.net.

Usage:
    SITSI_COOKIE="..." python -m image_cropper.pipeline.submit_cutout cutout.png
    SITSI_COOKIE="..." python -m image_cropper.pipeline.submit_cutout cutout.png --submission-id 3825894

If --submission-id is omitted, the script reads the <stem>.sitsi.json sidecar
written by download_queue in collection mode.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import cast

from image_cropper.errors import ImageCropperError, ValidationError
from image_cropper.sitsi_api import SortitoutsiAPI
from image_cropper.sitsi_client import normalize_cookie_string, validate_cookie_string
from image_cropper.types import SubmissionMeta

SIDECAR_SUFFIX: str = ".sitsi.json"


def load_metadata(image_path: Path) -> SubmissionMeta | None:
    """Read the .sitsi.json sidecar next to *image_path*, or return None."""
    candidates = [
        image_path.with_suffix(SIDECAR_SUFFIX),
        image_path.with_name(image_path.stem.removesuffix("_final") + SIDECAR_SUFFIX),
        image_path.with_name(image_path.stem.removesuffix("_dg") + SIDECAR_SUFFIX),
    ]
    for path in candidates:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    return None
                return cast(
                    SubmissionMeta,
                    {k: data[k] for k in SubmissionMeta.__annotations__ if k in data},
                )
            except Exception:
                return None
    return None


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Submit a processed cutout to sortitoutsi.net"
    )
    parser.add_argument("image", help="Path to the finished cutout PNG")
    parser.add_argument(
        "--submission-id",
        type=int,
        metavar="N",
        help="Submission ID to respond to (reads .sitsi.json sidecar if omitted)",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    submission_id: int | None = args.submission_id

    if submission_id is None:
        meta = load_metadata(image_path)
        if meta is None:
            print(
                "ERROR: no .sitsi.json sidecar found and --submission-id not provided.",
                file=sys.stderr,
            )
            sys.exit(1)
        submission_id = meta["submission_id"]
        print(f"Using submission ID {submission_id} from sidecar ({meta['alt']})")

    cookie_str = normalize_cookie_string(os.environ.get("SITSI_COOKIE", ""))
    try:
        if not cookie_str:
            raise ValidationError("Set SITSI_COOKIE to your sortitoutsi.net session cookies.")
        validate_cookie_string(cookie_str)
    except ImageCropperError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    api = SortitoutsiAPI(cookie_str)
    result = api.submit_cutout(image_path, submission_id)

    if result["ok"]:
        print(f"Success: {result['message']}")
        if result["submission_url"]:
            print(f"Submission URL: {result['submission_url']}")
    else:
        print(f"ERROR: {result['message']}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
