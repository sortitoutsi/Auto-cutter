"""Tests for the low-level sitsi_client session/validator helpers."""

from __future__ import annotations

import pytest

from image_cropper.errors import ValidationError
from image_cropper.sitsi_client import (
    ALLOWED_HOSTS,
    BASE_URL,
    DEFAULT_SESSION_COOKIE_NAME,
    DEFAULT_USER_AGENT,
    get_session,
    is_cloudflare_challenge,
    normalize_cookie_string,
    validate_cookie_string,
    validate_image_url,
    validate_sitsi_url,
)

# ---------------------------------------------------------------------------
# get_session
# ---------------------------------------------------------------------------


def test_session_sets_cookies_on_sitsi_domain() -> None:
    session = get_session("laravel_session=abc123; remember_web_x=yz")

    cookies = {c.name: c for c in session.cookies}
    assert cookies["laravel_session"].value == "abc123"
    assert cookies["remember_web_x"].value == "yz"
    assert all(c.domain.endswith("sortitoutsi.net") for c in session.cookies)


def test_session_has_browser_headers() -> None:
    session = get_session("laravel_session=abc")

    assert "Chrome" in session.headers["User-Agent"]
    assert session.headers["Referer"] == BASE_URL


def test_session_ignores_malformed_segments() -> None:
    session = get_session("laravel_session=abc; garbage-without-equals; b=2")

    names = {c.name for c in session.cookies}
    assert names == {"laravel_session", "b"}


def test_session_empty_string_yields_cookieless_session() -> None:
    session = get_session("")

    assert len(session.cookies) == 0


def test_session_user_agent_override(monkeypatch) -> None:
    monkeypatch.setenv("SITSI_USER_AGENT", "MyBrowser/9.9")
    session = get_session("laravel_session=abc")
    assert session.headers["User-Agent"] == "MyBrowser/9.9"


def test_session_default_user_agent(monkeypatch) -> None:
    monkeypatch.delenv("SITSI_USER_AGENT", raising=False)
    session = get_session("laravel_session=abc")
    assert session.headers["User-Agent"] == DEFAULT_USER_AGENT


def test_session_preserves_cf_clearance_pair() -> None:
    session = get_session("sortitoutsi_session=abc; cf_clearance=xyz123")
    names = {c.name for c in session.cookies}
    assert names == {"sortitoutsi_session", "cf_clearance"}


# ---------------------------------------------------------------------------
# normalize_cookie_string
# ---------------------------------------------------------------------------


def test_normalize_bare_value_gets_session_name() -> None:
    assert normalize_cookie_string("rawvalue123") == f"{DEFAULT_SESSION_COOKIE_NAME}=rawvalue123"


def test_normalize_keeps_named_pairs() -> None:
    raw = "sortitoutsi_session=abc; cf_clearance=xyz"
    assert normalize_cookie_string(raw) == raw


def test_normalize_strips_wrapping_quotes() -> None:
    assert normalize_cookie_string('"sortitoutsi_session=abc"') == "sortitoutsi_session=abc"
    assert normalize_cookie_string("  rawvalue  ") == f"{DEFAULT_SESSION_COOKIE_NAME}=rawvalue"


def test_normalize_empty_stays_empty() -> None:
    assert normalize_cookie_string("") == ""
    assert normalize_cookie_string("   ") == ""


def test_normalize_bare_value_then_validates() -> None:
    # A URL-encoded Laravel value ends with %3D (an encoded '=') but has no
    # literal '=' → treated as a bare value and wrapped with the session name.
    normalized = normalize_cookie_string("FAKEbareVALUE123%3D")
    assert normalized == f"{DEFAULT_SESSION_COOKIE_NAME}=FAKEbareVALUE123%3D"
    assert validate_cookie_string(normalized) == normalized


# ---------------------------------------------------------------------------
# is_cloudflare_challenge
# ---------------------------------------------------------------------------


class _FakeResp:
    def __init__(self, status_code: int, headers: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self.text = text


def test_challenge_detected_by_header() -> None:
    resp = _FakeResp(403, headers={"cf-mitigated": "challenge"}, text="whatever")
    assert is_cloudflare_challenge(resp)


def test_challenge_detected_by_body(sitsi_html) -> None:
    resp = _FakeResp(403, text=sitsi_html("cloudflare_challenge.html"))
    assert is_cloudflare_challenge(resp)


def test_challenge_503_body() -> None:
    resp = _FakeResp(503, text="<title>Just a moment...</title>")
    assert is_cloudflare_challenge(resp)


def test_normal_200_is_not_challenge(sitsi_html) -> None:
    resp = _FakeResp(200, text=sitsi_html("queue_p1.html"))
    assert not is_cloudflare_challenge(resp)


def test_plain_403_without_markers_is_not_challenge() -> None:
    resp = _FakeResp(403, text="<h1>Forbidden</h1>")
    assert not is_cloudflare_challenge(resp)


# ---------------------------------------------------------------------------
# validators
# ---------------------------------------------------------------------------


def test_validate_cookie_string_accepts_pairs() -> None:
    raw = "laravel_session=abc123; remember_web_x=yz"
    assert validate_cookie_string(raw) == raw


def test_validate_cookie_string_rejects_empty() -> None:
    with pytest.raises(ValidationError):
        validate_cookie_string("")
    with pytest.raises(ValidationError):
        validate_cookie_string("   ")


def test_validate_cookie_string_rejects_no_pairs() -> None:
    with pytest.raises(ValidationError):
        validate_cookie_string("just a bare token without equals")


def test_validate_image_url_allows_all_known_hosts() -> None:
    for host in ALLOWED_HOSTS:
        url = f"https://{host}/img.png"
        assert validate_image_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example.com/img.png",
        "ftp://sortitoutsi.net/img.png",
        "file:///etc/passwd",
        "https://sortitoutsi.net.evil.com/img.png",
    ],
)
def test_validate_image_url_rejects(url: str) -> None:
    with pytest.raises(ValidationError):
        validate_image_url(url)


def test_validate_sitsi_url_same_policy() -> None:
    assert validate_sitsi_url(f"{BASE_URL}/graphics/submissions/1/queue")
    with pytest.raises(ValidationError):
        validate_sitsi_url("https://elsewhere.net/queue")
