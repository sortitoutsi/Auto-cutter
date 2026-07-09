"""Tests for the low-level sitsi_client session/validator helpers."""

from __future__ import annotations

import pytest

from image_cropper.errors import ValidationError
from image_cropper.sitsi_client import (
    ALLOWED_HOSTS,
    BASE_URL,
    get_session,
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
