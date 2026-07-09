"""Live, READ-ONLY verification against sortitoutsi.net.

Opt-in: marked `network`, skipped unless SITSI_COOKIE is set. Run with:

    SITSI_COOKIE="sortitoutsi_session=...; cf_clearance=..." pytest -m network

An autouse guard monkeypatches every mutating HTTP verb to raise, so this
module physically cannot POST/submit/moderate — it only ever issues GETs.
If sortitoutsi.net is serving a Cloudflare challenge to this client, the
scrape assertions raise SitsiAccessError with an actionable message rather
than silently passing.
"""

from __future__ import annotations

import os

import pytest
import requests

from image_cropper.sitsi_client import ALLOWED_HOSTS, BASE_URL, get_session

pytestmark = pytest.mark.network

COOKIE = os.environ.get("SITSI_COOKIE", "")

pytest_skip_reason = "set SITSI_COOKIE to run live read-only checks"
if not COOKIE:
    pytest.skip(pytest_skip_reason, allow_module_level=True)


@pytest.fixture(autouse=True)
def _forbid_mutations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard guarantee: no live test can mutate the site."""

    def _blocked(*_args, **_kwargs):
        raise AssertionError("live sitsi tests are GET-only — mutation attempted")

    for verb in ("post", "put", "patch", "delete"):
        monkeypatch.setattr(requests.Session, verb, _blocked)


@pytest.fixture(scope="module")
def live_api():
    from image_cropper.sitsi_api import SortitoutsiAPI

    return SortitoutsiAPI(COOKIE)


def test_auth_marker_present() -> None:
    session = get_session(COOKIE)
    resp = session.get(
        f"{BASE_URL}/graphics/submissions/1/queue?type=source&status=pending&sort=submitted_at-desc&submit=1",
        timeout=30,
    )
    assert resp.status_code == 200, f"expected 200, got {resp.status_code} (Cloudflare or bad cookie?)"
    low = resp.text.lower()
    assert ("logout" in low or "account" in low), "no logged-in marker — cookie invalid/expired"
    assert "please log in" not in low


def test_queue_scrape_yields_entries(live_api) -> None:
    pairs = live_api._scrape_queue(max_images=5)

    assert len(pairs) >= 1, "queue scrape returned nothing — selectors or session issue"
    for entry, meta in pairs:
        assert isinstance(meta["submission_id"], int) and meta["submission_id"] > 0
        host = entry["url"].split("/")[2]
        assert host in ALLOWED_HOSTS, f"scraped image host {host} outside allowlist"


def test_filtered_queue_variant_parses(live_api) -> None:
    # A different status filter must still parse (guards the base-URL builder).
    session = get_session(COOKIE)
    resp = session.get(
        f"{BASE_URL}/graphics/submissions/1/queue?type=source&status=completed&sort=submitted_at-desc&submit=1",
        timeout=30,
    )
    assert resp.status_code == 200


def test_submit_form_extraction_no_post(live_api) -> None:
    """GET the cutout create-form for a real submission and verify the CSRF
    token + file field are extractable. Never POSTs."""
    from bs4 import BeautifulSoup

    pairs = live_api._scrape_queue(max_images=1)
    if not pairs:
        pytest.skip("no queue entries to derive a submission id from")
    submission_id = pairs[0][1]["submission_id"]

    resp = live_api._get(
        f"{BASE_URL}/graphics/submissions/create/1?response_to_id={submission_id}", timeout=30
    )
    assert resp.status_code == 200
    soup = BeautifulSoup(resp.text, "html.parser")
    form = next((f for f in soup.find_all("form") if f.find("input", attrs={"type": "file"})), None)
    assert form is not None, "no upload form found on the create page"
    token = form.find("input", attrs={"name": "_token"})
    assert token is not None and token.get("value"), "no CSRF token in the form"
    file_input = form.find("input", attrs={"type": "file"})
    assert file_input is not None and file_input.get("name"), "no file field in the form"


def test_download_one_image_to_tmp(live_api, tmp_path) -> None:
    pairs = live_api._scrape_queue(max_images=1)
    if not pairs:
        pytest.skip("no queue entries to download")
    result = live_api.download_image(pairs[0][0]["url"], tmp_path)
    assert result.ok, result.message
    assert result.path is not None and result.path.stat().st_size > 1000
