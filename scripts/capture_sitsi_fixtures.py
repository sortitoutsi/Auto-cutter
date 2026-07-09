#!/usr/bin/env python3
"""Capture sanitized sortitoutsi.net HTML fixtures for the offline test suite.

READ-ONLY: issues GET requests only, never POST/submit/moderate.

Usage:
    SITSI_COOKIE="sortitoutsi_session=...; cf_clearance=..." \
        python scripts/capture_sitsi_fixtures.py --out /tmp/sitsi_capture

Each captured page is sanitized before being written:
  - every CSRF/_token value and <meta name="csrf-token"> content -> TESTTOKEN
  - the logged-in account name (SITSI_USERNAME env, if given) -> TESTUSER
  - the script hard-fails if the raw cookie value survives into any output

By default it writes to a scratch --out directory, NOT the committed
tests/fixtures/sitsi/ tree: real queue pages contain other users' player
data. Review and trim a capture by hand before promoting it to a fixture.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from image_cropper.sitsi_client import BASE_URL, get_session

PAGES: dict[str, str] = {
    "queue_capture.html": (
        f"{BASE_URL}/graphics/submissions/1/queue"
        "?type=source&status=pending&sort=submitted_at-desc&submit=1"
    ),
    "queue_completed_capture.html": (
        f"{BASE_URL}/graphics/submissions/1/queue"
        "?type=source&status=completed&sort=submitted_at-desc&submit=1"
    ),
}


def sanitize(html: str, raw_cookie_value: str, username: str | None) -> str:
    html = re.sub(
        r'(name="_token"\s+value=")[^"]*(")', r"\1TESTTOKEN\2", html
    )
    html = re.sub(
        r'(name="csrf-token"\s+content=")[^"]*(")', r"\1TESTTOKEN\2", html
    )
    if username:
        html = html.replace(username, "TESTUSER")
    # Fail loudly rather than risk leaking the secret into a fixture.
    if raw_cookie_value and raw_cookie_value in html:
        raise SystemExit("ABORT: raw cookie value found in sanitized output — not writing")
    return html


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Output directory (use a scratch path, not the repo)")
    parser.add_argument("--submit-form-id", type=int, help="Also capture the create form for this submission id (GET only)")
    args = parser.parse_args()

    cookie = os.environ.get("SITSI_COOKIE", "")
    if not cookie:
        sys.exit("SITSI_COOKIE is not set")
    raw_value = cookie.split("=", 1)[1] if "=" in cookie else cookie
    username = os.environ.get("SITSI_USERNAME")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    session = get_session(cookie)

    pages = dict(PAGES)
    if args.submit_form_id:
        pages["submit_form_capture.html"] = (
            f"{BASE_URL}/graphics/submissions/create/1?response_to_id={args.submit_form_id}"
        )

    for name, url in pages.items():
        resp = session.get(url, timeout=30)
        html = sanitize(resp.text, raw_value, username)
        (out / name).write_text(html, encoding="utf-8")
        print(f"  {name}: HTTP {resp.status_code}, {len(html)} bytes -> {out / name}")

    print("\nReview and trim these by hand before promoting to tests/fixtures/sitsi/.")


if __name__ == "__main__":
    main()
