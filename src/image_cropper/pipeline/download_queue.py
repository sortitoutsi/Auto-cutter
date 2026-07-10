#!/usr/bin/env python3
"""Download source images from sortitoutsi.net.

Two modes:
  Queue mode (default) — pulls from the pending-submissions queue.
  Collection mode      — pulls from a specific collection page.

Usage:
    # Queue mode
    SITSI_COOKIE="..." python -m image_cropper.pipeline.download_queue

    # Collection mode
    SITSI_COOKIE="..." python -m image_cropper.pipeline.download_queue \\
        --collection https://sortitoutsi.net/graphics/submissions/collection/59843

To get your session cookie:
    1. Log in to sortitoutsi.net in your browser
    2. Open DevTools → Application → Cookies → sortitoutsi.net
    3. Copy all name=value pairs separated by semicolons
    4. Export as SITSI_COOKIE="laravel_session=abc123; remember_web_...=xyz"
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse, urlunparse

from image_cropper.errors import ImageCropperError
from image_cropper.sitsi_api import SortitoutsiAPI
from image_cropper.sitsi_client import (  # re-exported for tests
    normalize_cookie_string,
    validate_cookie_string,
    validate_image_url,
)

__all__ = [
    "strip_size_params",
    "safe_filename",
    "guess_extension",
    "normalize_cookie_string",
    "validate_cookie_string",
    "validate_image_url",
    "main",
]

# Default download target; overridable so installed (non-repo) runs work.
INPUT_DIR: Path = Path(
    os.environ.get("SITSI_INPUT_DIR", str(Path.home() / "image-cropper-output" / "input"))
)
MAX_IMAGES: int = 50


# ── Pure helpers (kept here for backward-compat; also used by tests) ──────────

def strip_size_params(url: str) -> str:
    """Remove ``width`` and ``height`` query parameters from *url*."""
    parsed = urlparse(url)
    params = parse_qs(parsed.query, keep_blank_values=True)
    params.pop("width", None)
    params.pop("height", None)
    new_query = "&".join(f"{k}={v[0]}" for k, v in params.items())
    return urlunparse(parsed._replace(query=new_query))


def safe_filename(name: str) -> str:
    """Sanitise *name* for use as a filesystem filename."""
    name = name.strip()
    return re.sub(r'[\\/:*?"<>|]', "_", name)


def guess_extension(url: str, content_type: str) -> str:
    """Infer a file extension from the URL path or HTTP Content-Type header."""
    path = urlparse(url).path
    ext = Path(path).suffix
    if ext:
        return ext
    ct = content_type.split(";")[0].strip()
    return {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
        "image/gif": ".gif",
    }.get(ct, ".jpg")


def _collection_id_from_url(url: str) -> int | None:
    """Extract the numeric collection ID from a sortitoutsi collection URL."""
    m = re.search(r"/collection/(\d+)", url)
    return int(m.group(1)) if m else None


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Download source images from sortitoutsi.net"
    )
    parser.add_argument(
        "--collection",
        metavar="URL",
        help="Download from a specific collection URL instead of the pending queue",
    )
    parser.add_argument(
        "--output",
        metavar="DIR",
        default=str(INPUT_DIR),
        help="Output directory (default: input/)",
    )
    args = parser.parse_args()

    cookie_str = normalize_cookie_string(os.environ.get("SITSI_COOKIE", ""))
    if cookie_str:
        try:
            validate_cookie_string(cookie_str)
        except ImageCropperError as e:
            print(f"ERROR: invalid SITSI_COOKIE — {e}", file=sys.stderr)
            sys.exit(1)
    elif args.collection:
        print(
            "ERROR: SITSI_COOKIE is required for collection mode.\n"
            "  1. Log in to sortitoutsi.net in your browser\n"
            "  2. Open DevTools → Application → Cookies → sortitoutsi.net\n"
            "  3. Copy all cookie name=value pairs, separated by semicolons\n"
            "  4. Run: SITSI_COOKIE='laravel_session=abc123' "
            "python -m image_cropper.pipeline.download_queue --collection URL",
            file=sys.stderr,
        )
        sys.exit(1)

    out_dir = Path(args.output)
    api = SortitoutsiAPI(cookie_str) if cookie_str else SortitoutsiAPI("session=anonymous")

    if args.collection:
        collection_id = _collection_id_from_url(args.collection)
        if collection_id is None:
            print(
                f"ERROR: could not parse collection ID from URL: {args.collection}\n"
                "Expected format: .../collection/<number>",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Downloading collection {collection_id}…")
        results = api.download_collection(collection_id, out_dir)
    else:
        print("Downloading from pending queue…")
        results = api.download_queue(out_dir, max_images=MAX_IMAGES)

    ok = sum(1 for r in results if r.ok)
    if not results:
        print("No downloadable source images found.", file=sys.stderr)
        sys.exit(1)

    print(f"\nDone. Downloaded {ok}/{len(results)} images to {out_dir}/")


if __name__ == "__main__":
    main()
