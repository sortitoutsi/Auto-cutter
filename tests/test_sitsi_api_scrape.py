"""Offline tests for SortitoutsiAPI queue/collection scraping.

All HTTP is intercepted by requests-mock at the adapter level, so the real
`requests.Session` built inside `get_session()` is exercised end-to-end
against the static HTML fixtures in tests/fixtures/sitsi/.
"""

from __future__ import annotations

import pytest

from image_cropper.errors import SitsiAccessError
from image_cropper.sitsi_api import QueueFilters

QUEUE_PATH = "https://sortitoutsi.net/graphics/submissions/1/queue"
COLLECTION_URL = "https://sortitoutsi.net/graphics/submissions/collection/59843"


# ---------------------------------------------------------------------------
# QueueFilters → URL (the previously-dropped GUI filters)
# ---------------------------------------------------------------------------


def test_queue_filters_default_url():
    url = QueueFilters().to_url()
    assert "status=pending" in url
    assert "sort=submitted_at-desc" in url
    assert "submitted_by_id=&" in url  # empty when unset
    assert url.startswith("https://sortitoutsi.net/graphics/submissions/1/queue?")


def test_queue_filters_custom_values_in_url():
    url = QueueFilters(status="completed", sort="submitted_at-asc", submitted_by_id=42).to_url()
    assert "status=completed" in url
    assert "sort=submitted_at-asc" in url
    assert "submitted_by_id=42" in url


def test_scrape_queue_uses_filters(api, requests_mock, sitsi_html):
    """A non-default status must appear in the actual requested URL."""
    requests_mock.get(QUEUE_PATH, text=sitsi_html("queue_empty.html"))

    api.scrape_queue(max_images=5, filters=QueueFilters(status="rejected"))

    assert requests_mock.request_history[0].qs["status"] == ["rejected"]


def _serve_queue_pages(requests_mock, pages: dict[int, str], empty_html: str) -> None:
    """Serve *pages* keyed by ?page=N; any other page returns *empty_html*."""

    def _cb(request, context):
        page = int(request.qs.get("page", ["1"])[0])
        return pages.get(page, empty_html)

    requests_mock.get(QUEUE_PATH, text=_cb)


# ---------------------------------------------------------------------------
# _scrape_queue
# ---------------------------------------------------------------------------


def test_queue_parses_entries_and_metadata(api, requests_mock, sitsi_html):
    _serve_queue_pages(requests_mock, {1: sitsi_html("queue_p1.html")}, sitsi_html("queue_empty.html"))

    pairs = api.scrape_queue(max_images=50)

    # 5 gallery links on the page; the off-domain one (SSRF) and the one
    # without a submission link are skipped.
    assert len(pairs) == 3
    entries, metas = zip(*pairs, strict=True)
    assert [m["submission_id"] for m in metas] == [9000001, 9000002, 9000003]
    assert [m["person_id"] for m in metas] == [501, 502, None]
    assert [e["alt"] for e in entries] == ["Alpha One", "Bravo Two", "Charlie Three"]
    assert all(m["status"] == "pending" for m in metas)
    assert all(m["image_type"] == "source" for m in metas)
    # NOTE: the queue path keeps ?width/height params as-is (unlike the
    # collection path, which strips them) — verified against the live site,
    # which serves full-res when the params are dropped by download_image's
    # own guess_extension path. Pinned here.
    assert entries[0]["url"].startswith("https://sortitoutsi.b-cdn.net/uploads/media_2026/alpha_one.png")
    assert all(e["url"].startswith("https://sortitoutsi.b-cdn.net/") for e in entries)


def test_queue_paginates_until_empty_page(api, requests_mock, sitsi_html):
    _serve_queue_pages(
        requests_mock,
        {1: sitsi_html("queue_p1.html"), 2: sitsi_html("queue_p2.html")},
        sitsi_html("queue_empty.html"),
    )

    pairs = api.scrape_queue(max_images=50)

    assert [m["submission_id"] for _, m in pairs] == [
        9000001, 9000002, 9000003, 9000004, 9000005,
    ]
    # pages 1, 2 and the terminating empty page 3
    assert requests_mock.call_count == 3
    assert [r.qs["page"] for r in requests_mock.request_history] == [["1"], ["2"], ["3"]]


def test_queue_respects_max_images(api, requests_mock, sitsi_html):
    _serve_queue_pages(requests_mock, {1: sitsi_html("queue_p1.html")}, sitsi_html("queue_empty.html"))

    pairs = api.scrape_queue(max_images=2)

    assert [m["submission_id"] for _, m in pairs] == [9000001, 9000002]
    assert requests_mock.call_count == 1  # stops mid-page, never fetches page 2


def test_queue_skip_pages_past_full_pages(api, requests_mock, sitsi_html):
    """skip >= a full page of entries must advance to the next page, not bail."""
    _serve_queue_pages(
        requests_mock,
        {1: sitsi_html("queue_p1.html"), 2: sitsi_html("queue_p2.html")},
        sitsi_html("queue_empty.html"),
    )

    pairs = api.scrape_queue(max_images=50, skip=3)

    assert [m["submission_id"] for _, m in pairs] == [9000004, 9000005]


def test_queue_dedupes_repeated_urls_across_pages(api, requests_mock, sitsi_html):
    # page 2 serves the same HTML as page 1 → all entries are duplicates →
    # the scraper must treat it as exhausted rather than loop forever.
    _serve_queue_pages(
        requests_mock,
        {1: sitsi_html("queue_p1.html"), 2: sitsi_html("queue_p1.html")},
        sitsi_html("queue_empty.html"),
    )

    pairs = api.scrape_queue(max_images=50)

    assert len(pairs) == 3
    assert requests_mock.call_count == 2


def test_queue_http_error_returns_empty(api, requests_mock, sitsi_html):
    requests_mock.get(QUEUE_PATH, status_code=500, text=sitsi_html("error_500.html"))

    assert api.scrape_queue(max_images=50) == []


def test_queue_logged_out_page_returns_empty(api, requests_mock, sitsi_html):
    """Characterises the current silent failure: a 200 page with no entries
    (e.g. an expired session redirected to a login page) yields []."""
    _serve_queue_pages(requests_mock, {1: sitsi_html("queue_anonymous.html")}, sitsi_html("queue_empty.html"))

    assert api.scrape_queue(max_images=50) == []


def test_queue_cloudflare_challenge_raises(api, requests_mock, sitsi_html):
    """A Cloudflare challenge is a hard blocker, surfaced as an actionable error
    instead of a silently-parsed empty page (the real 'no interaction' cause)."""
    requests_mock.get(
        QUEUE_PATH,
        status_code=403,
        headers={"cf-mitigated": "challenge"},
        text=sitsi_html("cloudflare_challenge.html"),
    )

    with pytest.raises(SitsiAccessError) as exc:
        api.scrape_queue(max_images=50)
    assert "cf_clearance" in str(exc.value)


def test_queue_zero_match_logs_warning(api, requests_mock, sitsi_html, caplog):
    """A 200 page with no recognisable entries logs a loud, specific warning."""
    _serve_queue_pages(requests_mock, {1: sitsi_html("queue_anonymous.html")}, sitsi_html("queue_empty.html"))

    with caplog.at_level("WARNING", logger="image_cropper.sitsi"):
        api.scrape_queue(max_images=50)

    assert any("no entries matched" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# _scrape_collection
# ---------------------------------------------------------------------------


def _serve_collection_pages(requests_mock, url: str, pages: dict[int, str], empty_html: str) -> None:
    def _cb(request, context):
        page = int(request.qs.get("page", ["1"])[0])
        return pages.get(page, empty_html)

    requests_mock.get(url, text=_cb)


def test_collection_default_like_statuses(api, requests_mock, sitsi_html):
    _serve_collection_pages(
        requests_mock, COLLECTION_URL, {1: sitsi_html("collection_p1.html")}, sitsi_html("collection_empty.html")
    )

    pairs = api.scrape_collection(COLLECTION_URL, statuses={"pending", "in_progress"}, max_images=50)

    metas = [m for _, m in pairs]
    # pending Foxtrot + in-progress Golf; completed/rejected filtered out,
    # game_ready excluded, row without an <img> skipped.
    assert [m["submission_id"] for m in metas] == [8000001, 8000002]
    assert [m["status"] for m in metas] == ["pending", "in_progress"]
    assert [m["person_id"] for m in metas] == [601, 602]

    entries = [e for e, _ in pairs]
    # width/height params are stripped on the collection path
    assert entries[0]["url"] == "https://sortitoutsi.b-cdn.net/uploads/sources/foxtrot.png"
    # relative src is prefixed with the site base URL
    assert entries[1]["url"] == "https://sortitoutsi.net/uploads/sources/golf.jpg"


def test_collection_single_status_filter(api, requests_mock, sitsi_html):
    _serve_collection_pages(
        requests_mock, COLLECTION_URL, {1: sitsi_html("collection_p1.html")}, sitsi_html("collection_empty.html")
    )

    pairs = api.scrape_collection(COLLECTION_URL, statuses={"completed"}, max_images=50)

    assert [m["submission_id"] for _, m in pairs] == [8000003]
    assert pairs[0][1]["status"] == "completed"


def test_collection_anchor_fallback_rows(api, requests_mock, sitsi_html):
    url = "https://sortitoutsi.net/graphics/submissions/collection/60000"
    _serve_collection_pages(
        requests_mock, url, {1: sitsi_html("collection_anchor_fallback.html")}, sitsi_html("collection_empty.html")
    )

    pairs = api.scrape_collection(url, statuses={"pending"}, max_images=50)

    assert [m["submission_id"] for _, m in pairs] == [7000001]
    assert pairs[0][0]["alt"] == "Lima Legacy"


def test_collection_pagination_urls(api, requests_mock, sitsi_html):
    _serve_collection_pages(
        requests_mock, COLLECTION_URL, {1: sitsi_html("collection_p1.html")}, sitsi_html("collection_empty.html")
    )

    api.scrape_collection(COLLECTION_URL, statuses={"pending", "in_progress"}, max_images=50)

    history = requests_mock.request_history
    assert len(history) == 2
    assert "page" not in history[0].qs  # page 1 is the bare collection URL
    assert history[1].qs["page"] == ["2"]


def test_collection_empty_returns_empty(api, requests_mock, sitsi_html):
    _serve_collection_pages(
        requests_mock, COLLECTION_URL, {1: sitsi_html("collection_empty.html")}, sitsi_html("collection_empty.html")
    )

    assert api.scrape_collection(COLLECTION_URL, statuses={"pending"}, max_images=50) == []


def test_collection_http_error_returns_empty(api, requests_mock, sitsi_html):
    requests_mock.get(COLLECTION_URL, status_code=404, text="not found")

    assert api.scrape_collection(COLLECTION_URL, statuses={"pending"}, max_images=50) == []
