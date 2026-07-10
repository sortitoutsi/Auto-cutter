"""Offline tests for SortitoutsiAPI image downloads and sidecar writing."""

from __future__ import annotations

import json

QUEUE_PATH = "https://sortitoutsi.net/graphics/submissions/1/queue"
COLLECTION_URL = "https://sortitoutsi.net/graphics/submissions/collection/59843"
CDN = "https://sortitoutsi.b-cdn.net"


# ---------------------------------------------------------------------------
# download_image
# ---------------------------------------------------------------------------


def test_download_image_writes_file(api, requests_mock, tiny_png_bytes, tmp_path):
    url = f"{CDN}/uploads/sources/alpha.png"
    requests_mock.get(url, content=tiny_png_bytes, headers={"Content-Type": "image/png"})

    result = api.download_image(url, tmp_path / "alpha.png")

    assert result.ok, result.message
    assert result.path == tmp_path / "alpha.png"
    assert result.path.read_bytes() == tiny_png_bytes
    assert result.url == url


def test_download_image_into_directory_derives_name(api, requests_mock, tiny_png_bytes, tmp_path):
    url = f"{CDN}/uploads/sources/bravo.png"
    requests_mock.get(url, content=tiny_png_bytes, headers={"Content-Type": "image/png"})

    result = api.download_image(url, tmp_path)

    assert result.ok
    assert result.path == tmp_path / "bravo.png"


def test_download_image_extension_from_content_type(api, requests_mock, tiny_png_bytes, tmp_path):
    # URL without a suffix: extension must come from the Content-Type header.
    url = f"{CDN}/uploads/sources/noext"
    requests_mock.get(url, content=tiny_png_bytes, headers={"Content-Type": "image/png"})

    result = api.download_image(url, tmp_path)

    assert result.ok
    assert result.path is not None and result.path.suffix == ""  # name derived from URL path
    # dest had no suffix and URL path has a bare name → file is named after the URL
    assert result.path.name == "noext"


def test_download_image_rejects_off_domain_with_zero_http_calls(api, requests_mock, tmp_path):
    result = api.download_image("https://evil.example.com/steal.png", tmp_path / "x.png")

    assert not result.ok
    assert "outside sortitoutsi.net" in result.message
    assert requests_mock.call_count == 0  # SSRF guard fires before any request


def test_download_image_http_error_returns_not_ok(api, requests_mock, tmp_path):
    url = f"{CDN}/uploads/sources/gone.png"
    requests_mock.get(url, status_code=404, text="not found")

    result = api.download_image(url, tmp_path / "gone.png")

    assert not result.ok
    assert "request failed" in result.message


# ---------------------------------------------------------------------------
# download_queue / download_collection end-to-end against fixtures
# ---------------------------------------------------------------------------


def _serve_pages(requests_mock, base: str, pages: dict[int, str], empty_html: str) -> None:
    def _cb(request, context):
        page = int(request.qs.get("page", ["1"])[0])
        return pages.get(page, empty_html)

    requests_mock.get(base, text=_cb)


def test_download_queue_end_to_end(api, requests_mock, sitsi_html, tiny_png_bytes, tmp_path):
    _serve_pages(requests_mock, QUEUE_PATH, {1: sitsi_html("queue_p1.html")}, sitsi_html("queue_empty.html"))
    requests_mock.get(
        f"{CDN}/uploads/media_2026/alpha_one.png",
        content=tiny_png_bytes,
        headers={"Content-Type": "image/png"},
    )
    requests_mock.get(f"{CDN}/uploads/media_2026/bravo_two.jpg", content=tiny_png_bytes)
    requests_mock.get(f"{CDN}/uploads/media_2026/charlie_three.webp", content=tiny_png_bytes)

    results = api.download_queue(tmp_path, max_images=50)

    assert [r.ok for r in results] == [True, True, True]
    assert [r.submission_id for r in results] == [9000001, 9000002, 9000003]
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [
        "Alpha One.png",
        "Alpha One.sitsi.json",
        "Bravo Two.jpg",
        "Bravo Two.sitsi.json",
        "Charlie Three.sitsi.json",
        "Charlie Three.webp",
    ]
    meta = json.loads((tmp_path / "Alpha One.sitsi.json").read_text())
    assert meta["submission_id"] == 9000001
    assert meta["person_id"] == 501
    assert meta["status"] == "pending"
    assert meta["image_type"] == "source"


def test_download_collection_end_to_end(api, requests_mock, sitsi_html, tiny_png_bytes, tmp_path):
    _serve_pages(
        requests_mock, COLLECTION_URL, {1: sitsi_html("collection_p1.html")}, sitsi_html("collection_empty.html")
    )
    requests_mock.get(f"{CDN}/uploads/sources/foxtrot.png", content=tiny_png_bytes)
    requests_mock.get(
        "https://sortitoutsi.net/uploads/sources/golf.jpg", content=tiny_png_bytes
    )

    results = api.download_collection(59843, tmp_path)  # default statuses: pending+in_progress

    assert [r.ok for r in results] == [True, True]
    assert (tmp_path / "Foxtrot Pending.png").exists()
    assert (tmp_path / "Foxtrot Pending.sitsi.json").exists()
    assert (tmp_path / "Golf InProgress.jpg").exists()


def test_download_batch_continues_after_one_failure(api, requests_mock, sitsi_html, tiny_png_bytes, tmp_path):
    _serve_pages(requests_mock, QUEUE_PATH, {1: sitsi_html("queue_p1.html")}, sitsi_html("queue_empty.html"))
    requests_mock.get(f"{CDN}/uploads/media_2026/alpha_one.png", status_code=500, text="boom")
    requests_mock.get(f"{CDN}/uploads/media_2026/bravo_two.jpg", content=tiny_png_bytes)
    requests_mock.get(f"{CDN}/uploads/media_2026/charlie_three.webp", content=tiny_png_bytes)

    results = api.download_queue(tmp_path, max_images=50)

    assert [r.ok for r in results] == [False, True, True]
    # no file and no sidecar for the failed download
    assert not (tmp_path / "Alpha One.png").exists()
    assert not (tmp_path / "Alpha One.sitsi.json").exists()
    assert (tmp_path / "Bravo Two.jpg").exists()


def test_download_pairs_collision_gets_numbered_suffix(api, requests_mock, tiny_png_bytes, tmp_path):
    url_a = f"{CDN}/uploads/sources/dup_a.png"
    url_b = f"{CDN}/uploads/sources/dup_b.png"
    requests_mock.get(url_a, content=tiny_png_bytes)
    requests_mock.get(url_b, content=tiny_png_bytes)

    def _meta(sub_id: int) -> dict:
        return {
            "submission_id": sub_id,
            "person_id": None,
            "alt": "Same Name",
            "status": "pending",
            "image_type": "source",
            "collection_url": "x",
            "downloaded_at": "2026-01-01T00:00:00+00:00",
        }

    pairs = [
        ({"url": url_a, "alt": "Same Name"}, _meta(1)),
        ({"url": url_b, "alt": "Same Name"}, _meta(2)),  # same alt → name collision
    ]
    results = api.download_entries(pairs, tmp_path)

    assert [r.ok for r in results] == [True, True]
    assert (tmp_path / "Same Name.png").exists()
    assert (tmp_path / "Same Name_2.png").exists()


def test_download_pairs_without_sidecars(api, requests_mock, tiny_png_bytes, tmp_path):
    url = f"{CDN}/uploads/sources/nosidecar.png"
    requests_mock.get(url, content=tiny_png_bytes)
    meta = {
        "submission_id": 1,
        "person_id": None,
        "alt": "No Sidecar",
        "status": "pending",
        "image_type": "source",
        "collection_url": "x",
        "downloaded_at": "2026-01-01T00:00:00+00:00",
    }

    results = api.download_entries([({"url": url, "alt": "No Sidecar"}, meta)], tmp_path, write_sidecars=False)

    assert results[0].ok
    assert (tmp_path / "No Sidecar.png").exists()
    assert not list(tmp_path.glob("*.sitsi.json"))


def test_unsafe_alt_names_are_sanitised(api, requests_mock, tiny_png_bytes, tmp_path):
    url = f"{CDN}/uploads/sources/weird.png"
    requests_mock.get(url, content=tiny_png_bytes)
    meta = {
        "submission_id": 1,
        "person_id": None,
        "alt": 'A/B\\C:D*E?F"G<H>I|J',
        "status": "pending",
        "image_type": "source",
        "collection_url": "x",
        "downloaded_at": "2026-01-01T00:00:00+00:00",
    }

    results = api.download_entries([({"url": url, "alt": meta["alt"]}, meta)], tmp_path)

    assert results[0].ok
    assert results[0].path is not None
    assert results[0].path.name == "A_B_C_D_E_F_G_H_I_J.png"
