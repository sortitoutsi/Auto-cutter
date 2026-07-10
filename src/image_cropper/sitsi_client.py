"""Shared authenticated HTTP client for sortitoutsi.net.

All network calls that carry the session cookie go through here so
validation and SSRF guards are enforced in one place.
"""

from __future__ import annotations

import os
import re
from urllib.parse import urlparse

import requests

from image_cropper.errors import ValidationError

BASE_URL: str = "https://sortitoutsi.net"
ALLOWED_HOSTS: frozenset[str] = frozenset({
    "sortitoutsi.net",
    "www.sortitoutsi.net",
    "sortitoutsi.b-cdn.net",  # CDN that serves all uploaded media
})

# The Laravel app-session cookie name. Used to wrap a bare cookie value the
# user pastes without a name. sortitoutsi.net is Cloudflare-fronted, so a
# working cookie string usually also needs a browser-issued cf_clearance
# pair — see normalize_cookie_string.
DEFAULT_SESSION_COOKIE_NAME: str = "sortitoutsi_session"

# Default browser User-Agent. Cloudflare binds a cf_clearance cookie to the
# exact User-Agent that solved the challenge, so when the user supplies a
# cf_clearance they must also set SITSI_USER_AGENT to their browser's UA.
DEFAULT_USER_AGENT: str = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

_COOKIE_PAIR_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+=[^;]*$")


def normalize_cookie_string(raw: str, default_name: str = DEFAULT_SESSION_COOKIE_NAME) -> str:
    """Clean a pasted cookie string; wrap a bare value in a ``name=`` pair.

    Users copy cookies in two ways: the full ``name=value; name2=value2``
    header from DevTools, or a single bare value. A bare value (no ``=``) is
    prefixed with *default_name* so ``get_session`` can set it. Surrounding
    whitespace and matching quotes are stripped.
    """
    cleaned = raw.strip()
    if (cleaned.startswith('"') and cleaned.endswith('"')) or (
        cleaned.startswith("'") and cleaned.endswith("'")
    ):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return cleaned
    # A bare token has no '=' in its first segment.
    first_segment = cleaned.split(";", 1)[0]
    if "=" not in first_segment:
        return f"{default_name}={cleaned}"
    return cleaned


def is_cloudflare_challenge(resp: requests.Response) -> bool:
    """True if *resp* is a Cloudflare bot-challenge interstitial, not real content.

    A plain HTTP client cannot solve the JavaScript challenge, so these
    responses carry a 403/503 status plus a tell-tale marker rather than the
    page we asked for.
    """
    if resp.status_code not in (403, 503):
        return False
    if resp.headers.get("cf-mitigated", "").lower() == "challenge":
        return True
    body = resp.text[:4000].lower()
    return "just a moment" in body or "challenges.cloudflare.com" in body


def validate_cookie_string(raw: str) -> str:
    if not raw or not raw.strip():
        raise ValidationError("SITSI_COOKIE is empty")
    parts = [p.strip() for p in raw.split(";") if p.strip()]
    valid = [p for p in parts if _COOKIE_PAIR_RE.match(p)]
    if not valid:
        raise ValidationError(
            f"SITSI_COOKIE has no valid name=value pairs (got {len(parts)} segment(s))"
        )
    return raw


def validate_image_url(url: str) -> str:
    """Reject URLs not on the sortitoutsi.net domain (SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValidationError(f"refusing non-HTTP(S) URL: {url}")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise ValidationError(f"refusing URL outside sortitoutsi.net: {url}")
    return url


def validate_sitsi_url(url: str) -> str:
    """Like validate_image_url but for any sortitoutsi page URL."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValidationError(f"refusing non-HTTP(S) URL: {url}")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise ValidationError(f"refusing URL outside sortitoutsi.net: {url}")
    return url


def get_session(cookie_str: str) -> requests.Session:
    """Build an authenticated session from a cookie string.

    The User-Agent can be overridden with the ``SITSI_USER_AGENT`` env var so
    it matches the browser that issued a ``cf_clearance`` cookie.
    """
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": os.environ.get("SITSI_USER_AGENT", DEFAULT_USER_AGENT),
            "Referer": BASE_URL,
        }
    )
    for part in cookie_str.split(";"):
        part = part.strip()
        if "=" in part:
            name, _, value = part.partition("=")
            session.cookies.set(name.strip(), value.strip(), domain="sortitoutsi.net")
    return session
