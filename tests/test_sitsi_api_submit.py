"""Offline tests for SortitoutsiAPI.submit_cutout.

The POST never leaves the process: requests-mock intercepts both the form
GET and the multipart POST, letting us assert the exact request the client
would send to the live site (CSRF token, response_to_id, file payload).
"""

from __future__ import annotations

from pathlib import Path

import requests

CREATE_URL = "https://sortitoutsi.net/graphics/submissions/create/1"
SHOW_URL = "https://sortitoutsi.net/graphics/submissions/show/9000001"


def _make_cutout(tmp_path: Path, tiny_png_bytes: bytes) -> Path:
    p = tmp_path / "cutout.png"
    p.write_bytes(tiny_png_bytes)
    return p


def _post_body_text(requests_mock, index: int = 1) -> str:
    body = requests_mock.request_history[index].body
    if isinstance(body, bytes):
        return body.decode("latin-1")
    return str(body)


def test_submit_posts_multipart_with_csrf_and_file(api, requests_mock, sitsi_html, tiny_png_bytes, tmp_path):
    cutout = _make_cutout(tmp_path, tiny_png_bytes)
    requests_mock.get(CREATE_URL, text=sitsi_html("submit_form.html"))
    requests_mock.post(CREATE_URL, text="Submission created — thank you!")

    result = api.submit_cutout(cutout, 9000001)

    assert result["ok"], result["message"]
    history = requests_mock.request_history
    assert [r.method for r in history] == ["GET", "POST"]
    assert history[0].qs["response_to_id"] == ["9000001"]

    post = history[1]
    assert post.headers["Content-Type"].startswith("multipart/form-data")
    body = _post_body_text(requests_mock)
    # hidden fields extracted from the form
    assert 'name="_token"' in body and "TESTTOKEN" in body
    assert 'name="game_id"' in body
    # the response linkage
    assert 'name="response_to_id"' in body and "9000001" in body
    # file part uses the form's file-field name and carries the PNG bytes
    assert 'name="image"; filename="cutout.png"' in body
    assert "\x89PNG" in body


def test_submit_form_without_action_uses_default_url(api, requests_mock, tiny_png_bytes, tmp_path):
    cutout = _make_cutout(tmp_path, tiny_png_bytes)
    form_html = """
    <html><body>
      <form method="POST" enctype="multipart/form-data">
        <input type="hidden" name="_token" value="TESTTOKEN">
        <input type="file" name="upload_file">
      </form>
    </body></html>
    """
    requests_mock.get(CREATE_URL, text=form_html)
    requests_mock.post(CREATE_URL, text="success — submission created")

    result = api.submit_cutout(cutout, 9000001)

    assert result["ok"]
    assert requests_mock.request_history[1].url == CREATE_URL
    assert 'name="upload_file"' in _post_body_text(requests_mock)


def test_submit_page_without_form_falls_back_to_defaults(api, requests_mock, sitsi_html, tiny_png_bytes, tmp_path):
    cutout = _make_cutout(tmp_path, tiny_png_bytes)
    requests_mock.get(CREATE_URL, text=sitsi_html("submit_form_missing.html"))
    requests_mock.post(CREATE_URL, text="success — submission created")

    result = api.submit_cutout(cutout, 9000001)

    assert result["ok"]
    body = _post_body_text(requests_mock)
    assert 'name="file"; filename="cutout.png"' in body  # default field name
    assert 'name="response_to_id"' in body


def test_submit_missing_local_file_makes_no_http_calls(api, requests_mock, tmp_path):
    result = api.submit_cutout(tmp_path / "nope.png", 9000001)

    assert not result["ok"]
    assert "file not found" in result["message"]
    assert requests_mock.call_count == 0


def test_submit_form_fetch_error_returns_not_ok(api, requests_mock, sitsi_html, tiny_png_bytes, tmp_path):
    cutout = _make_cutout(tmp_path, tiny_png_bytes)
    requests_mock.get(CREATE_URL, status_code=500, text=sitsi_html("error_500.html"))

    result = api.submit_cutout(cutout, 9000001)

    assert not result["ok"]
    assert "could not fetch form" in result["message"]


def test_submit_post_exception_returns_not_ok(api, requests_mock, sitsi_html, tiny_png_bytes, tmp_path):
    cutout = _make_cutout(tmp_path, tiny_png_bytes)
    requests_mock.get(CREATE_URL, text=sitsi_html("submit_form.html"))
    requests_mock.post(CREATE_URL, exc=requests.exceptions.ConnectTimeout)

    result = api.submit_cutout(cutout, 9000001)

    assert not result["ok"]
    assert "upload failed" in result["message"]


# ---------------------------------------------------------------------------
# response parsing
# ---------------------------------------------------------------------------


def test_submit_redirect_to_submission_page_is_success(api, requests_mock, sitsi_html, tiny_png_bytes, tmp_path):
    cutout = _make_cutout(tmp_path, tiny_png_bytes)
    requests_mock.get(CREATE_URL, text=sitsi_html("submit_form.html"))
    requests_mock.post(CREATE_URL, status_code=302, headers={"Location": SHOW_URL})
    requests_mock.get(SHOW_URL, text="Submission accepted — thank you!")

    result = api.submit_cutout(cutout, 9000001)

    assert result["ok"]
    assert result["submission_url"] == SHOW_URL


def test_submit_error_body_is_failure(api, requests_mock, sitsi_html, tiny_png_bytes, tmp_path):
    cutout = _make_cutout(tmp_path, tiny_png_bytes)
    requests_mock.get(CREATE_URL, text=sitsi_html("submit_form.html"))
    requests_mock.post(CREATE_URL, text="Error: invalid file type for submission")

    result = api.submit_cutout(cutout, 9000001)

    assert not result["ok"]


def test_submit_http_500_is_failure(api, requests_mock, sitsi_html, tiny_png_bytes, tmp_path):
    cutout = _make_cutout(tmp_path, tiny_png_bytes)
    requests_mock.get(CREATE_URL, text=sitsi_html("submit_form.html"))
    requests_mock.post(CREATE_URL, status_code=500, text="server error")

    result = api.submit_cutout(cutout, 9000001)

    assert not result["ok"]
    assert "HTTP 500" in result["message"]
