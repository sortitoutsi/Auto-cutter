"""Single-point API for all sortitoutsi.net interactions.

Wraps authenticated HTTP requests, HTML scraping, and form posting so
the rest of the codebase never touches raw session management or HTML
directly. Instantiate once with a session cookie string and call methods.

    api = SortitoutsiAPI(os.environ["SITSI_COOKIE"])
    results = api.download_pending(collection_id=59843, dest_dir=Path("input/"))
    result  = api.submit_cutout(Path("output/player.png"), submission_id=3825894)
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup, Tag

from image_cropper.errors import SitsiAccessError, ValidationError
from image_cropper.sitsi_client import (
    BASE_URL,
    get_session,
    is_cloudflare_challenge,
    normalize_cookie_string,
    validate_cookie_string,
    validate_image_url,
    validate_sitsi_url,
)
from image_cropper.types import QueueEntry, SubmissionMeta, SubmitResult

log = logging.getLogger("image_cropper.sitsi")

_CLOUDFLARE_HELP = (
    "sortitoutsi.net returned a Cloudflare bot-challenge instead of the page. "
    "A plain HTTP client cannot solve it. In your logged-in browser open "
    "DevTools -> Application -> Cookies, copy the FULL cookie header (it must "
    "include cf_clearance alongside the session cookie), set it as SITSI_COOKIE, "
    "and set SITSI_USER_AGENT to your browser's exact User-Agent."
)

# ── URL templates (all constructed from IDs/filters; never raw caller input) ───

_QUEUE_BASE: str = f"{BASE_URL}/graphics/submissions/1/queue"
_COLLECTION_URL_TPL: str = f"{BASE_URL}/graphics/submissions/collection/{{collection_id}}"
_SUBMIT_CUTOUT_URL_TPL: str = f"{BASE_URL}/graphics/submissions/create/1?response_to_id={{submission_id}}"

SIDECAR_SUFFIX: str = ".sitsi.json"

# progress(done, total, result) — invoked after each item in download_entries
ProgressFn = Callable[[int, int, "DownloadResult"], None]


@dataclass(frozen=True)
class QueueFilters:
    """Filters for the pending-submissions queue.

    Mirrors the queue page's own query parameters so the GUI's filter
    widgets actually take effect (previously the queue URL was hard-coded to
    ``status=pending`` and any GUI selection was silently ignored).
    """

    status: str = "pending"  # pending | in_progress | completed | rejected
    sort: str = "submitted_at-desc"  # submitted_at-desc | submitted_at-asc
    submitted_by_id: int | None = None

    def to_url(self) -> str:
        return (
            f"{_QUEUE_BASE}?type=source&status={self.status}"
            "&megapack_status=&inpack=&new_player=&game_item_id="
            f"&submitted_by_id={self.submitted_by_id or ''}"
            f"&sort={self.sort}&submit=1"
        )


# ── Result types ───────────────────────────────────────────────────────────────

@dataclass
class DownloadResult:
    """Outcome of a single-image download attempt."""

    ok: bool
    path: Path | None
    submission_id: int | None
    url: str
    message: str


# ── Internal helpers ───────────────────────────────────────────────────────────

def _strip_size_params(url: str) -> str:
    parsed = urlparse(url)
    params = parse_qs(parsed.query, keep_blank_values=True)
    params.pop("width", None)
    params.pop("height", None)
    new_query = "&".join(f"{k}={v[0]}" for k, v in params.items())
    return urlunparse(parsed._replace(query=new_query))


def _safe_filename(name: str) -> str:
    name = name.strip()
    return re.sub(r'[\\/:*?"<>|]', "_", name)


def _guess_extension(url: str, content_type: str) -> str:
    path = urlparse(url).path
    ext = Path(path).suffix
    if ext:
        return ext
    ct = content_type.split(";")[0].strip()
    return {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}.get(ct, ".jpg")


def _parse_submission_id(href: str) -> int | None:
    m = re.search(r"/submissions(?:/[^/]+)?/(\d+)", href)
    return int(m.group(1)) if m else None


def _parse_person_id(href: str) -> int | None:
    m = re.search(r"/browse/\d+/(\d+)", href)
    return int(m.group(1)) if m else None


def _parse_status(text: str) -> str:
    lower = text.lower()
    for status in ("completed", "rejected", "in_progress", "in-progress", "pending"):
        if status.replace("-", "_") in lower or status in lower:
            return status.replace("-", "_")
    return "pending"


def _is_game_ready(text: str) -> bool:
    return "game_ready" in text.lower() or "game-ready" in text.lower()


# ── Main API class ─────────────────────────────────────────────────────────────

class SortitoutsiAPI:
    """Authenticated client for sortitoutsi.net.

    All methods block and return results directly. A 200–500 ms courtesy
    delay is inserted between paginated requests to avoid hammering the
    server.
    """

    def __init__(self, cookie_str: str) -> None:
        cookie_str = normalize_cookie_string(cookie_str)
        validate_cookie_string(cookie_str)
        self._session: requests.Session = get_session(cookie_str)

    def _get(self, url: str, **kwargs: object) -> requests.Response:
        """GET *url*, converting a Cloudflare challenge into a clear error.

        Every scrape/download GET goes through here so the challenge is
        detected in one place and surfaced as an actionable
        :class:`SitsiAccessError` instead of a silently-parsed 403 page.
        """
        resp = self._session.get(url, **kwargs)  # type: ignore[arg-type]
        if is_cloudflare_challenge(resp):
            log.error("Cloudflare challenge on %s (HTTP %s)", url, resp.status_code)
            raise SitsiAccessError(_CLOUDFLARE_HELP)
        return resp

    # ── Single-image download ──────────────────────────────────────────────────

    def download_image(self, url: str, dest: Path) -> DownloadResult:
        """Download one image from a raw CDN/image *url* to *dest*.

        *dest* may be a file path or a directory; when it is a directory the
        filename is derived from the URL path.
        """
        try:
            validate_image_url(url)
        except ValidationError as e:
            return DownloadResult(ok=False, path=None, submission_id=None, url=url, message=str(e))

        try:
            resp = self._session.get(url, timeout=60, stream=True)
            resp.raise_for_status()
        except Exception as e:
            return DownloadResult(ok=False, path=None, submission_id=None, url=url, message=f"request failed: {e}")

        ext = _guess_extension(url, resp.headers.get("Content-Type", ""))
        if dest.is_dir() or not dest.suffix:
            name = Path(urlparse(url).path).name or f"image{ext}"
            dest = dest / name
        dest.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(8192):
                    f.write(chunk)
        except Exception as e:
            return DownloadResult(ok=False, path=None, submission_id=None, url=url, message=f"write failed: {e}")

        return DownloadResult(ok=True, path=dest, submission_id=None, url=url, message=f"saved {dest.stat().st_size // 1024} KB")

    # ── Collection / queue downloads ───────────────────────────────────────────

    def download_collection(
        self,
        collection_id: int,
        dest_dir: Path,
        statuses: set[str] | None = None,
        max_images: int = 50,
        write_sidecars: bool = True,
    ) -> list[DownloadResult]:
        """Download images from a collection, filtered by *statuses*.

        *statuses* defaults to ``{"pending", "in_progress"}`` when ``None``.
        """
        if statuses is None:
            statuses = {"pending", "in_progress"}
        collection_url = _COLLECTION_URL_TPL.format(collection_id=collection_id)
        pairs = self.scrape_collection(collection_url, statuses=statuses, max_images=max_images)
        return self.download_entries(pairs, dest_dir, write_sidecars=write_sidecars)

    def download_queue(
        self, dest_dir: Path, max_images: int = 50, filters: QueueFilters | None = None
    ) -> list[DownloadResult]:
        """Download source images from the submissions queue."""
        pairs = self.scrape_queue(max_images=max_images, filters=filters)
        return self.download_entries(pairs, dest_dir, write_sidecars=True)

    # ── Submit operations ──────────────────────────────────────────────────────

    def submit_cutout(self, image_path: Path, submission_id: int) -> SubmitResult:
        """Upload *image_path* as a cutout response to *submission_id*.

        Fetches the create-submission form, extracts all hidden fields
        (CSRF token, etc.), then POSTs multipart/form-data.
        """
        if not image_path.exists():
            return SubmitResult(ok=False, submission_url=None, message=f"file not found: {image_path}")

        form_url = _SUBMIT_CUTOUT_URL_TPL.format(submission_id=submission_id)
        validate_sitsi_url(form_url)

        try:
            form_resp = self._get(form_url, timeout=30)
            form_resp.raise_for_status()
        except Exception as e:
            return SubmitResult(ok=False, submission_url=None, message=f"could not fetch form: {e}")

        soup = BeautifulSoup(form_resp.text, "html.parser")
        form = next(
            (f for f in soup.find_all("form") if f.find("input", attrs={"type": "file"})),
            soup.find("form"),
        )

        hidden_fields: dict[str, str] = {}
        file_field_name = "file"
        post_url = f"{BASE_URL}/graphics/submissions/create/1"

        if isinstance(form, Tag):
            for inp in form.find_all("input", attrs={"type": "hidden"}):
                if not isinstance(inp, Tag):
                    continue
                name = inp.get("name")
                if name:
                    hidden_fields[str(name)] = str(inp.get("value", ""))
            file_inp = form.find("input", attrs={"type": "file"})
            if isinstance(file_inp, Tag) and file_inp.get("name"):
                file_field_name = str(file_inp.get("name"))
            if form.get("action"):
                action = str(form.get("action"))
                post_url = action if action.startswith("http") else BASE_URL + action

        validate_sitsi_url(post_url)

        try:
            with open(image_path, "rb") as img_f:
                files = {file_field_name: (image_path.name, img_f, "image/png")}
                data = {**hidden_fields, "response_to_id": str(submission_id)}
                post_resp = self._session.post(post_url, data=data, files=files, timeout=60)
        except Exception as e:
            return SubmitResult(ok=False, submission_url=None, message=f"upload failed: {e}")

        return self._parse_submit_response(post_resp)

    # ── Shared response parser ─────────────────────────────────────────────────

    @staticmethod
    def _parse_submit_response(resp: requests.Response) -> SubmitResult:
        """Decide success from the POST response.

        Primary signal: a redirect chain that lands on a submission page
        (``/graphics/submissions/show/<id>`` or ``.../<id>``). Laravel
        redirects to the created record on success, and that wins even if
        the body happens to contain the word "error" somewhere. Falls back
        to a keyword heuristic on a 200/201 body.
        """
        final_url = resp.url
        redirected_to_submission = bool(resp.history) and bool(
            re.search(r"/graphics/submissions/(show/)?\d+", final_url)
        )
        if redirected_to_submission:
            return SubmitResult(
                ok=True,
                submission_url=final_url,
                message=f"submitted successfully (redirected to {final_url})",
            )

        if resp.status_code in (200, 201):
            body = resp.text.lower()
            has_error = any(w in body for w in ("error", "invalid", "failed", "unauthorized", "unauthenticated"))
            has_success = any(w in body for w in ("submission", "thank", "success", "created")) or resp.status_code == 201
            if has_success and not has_error:
                return SubmitResult(
                    ok=True,
                    submission_url=final_url if "submissions" in final_url else None,
                    message=f"submitted successfully (HTTP {resp.status_code})",
                )

        # Failure: include the first inline error message the page shows, if any.
        detail = ""
        with contextlib.suppress(Exception):
            soup = BeautifulSoup(resp.text, "html.parser")
            alert = soup.select_one(".alert, .invalid-feedback, .alert-danger")
            if isinstance(alert, Tag):
                detail = f" — {alert.get_text(strip=True)[:200]}"
        log.info("submit response HTTP %s at %s (%d bytes)", resp.status_code, final_url, len(resp.text))
        return SubmitResult(
            ok=False,
            submission_url=None,
            message=f"unexpected response HTTP {resp.status_code}{detail}",
        )

    # ── Scraping ───────────────────────────────────────────────────────────────

    def scrape_queue(
        self,
        max_images: int = 50,
        skip: int = 0,
        filters: QueueFilters | None = None,
    ) -> list[tuple[QueueEntry, SubmissionMeta]]:
        """Scrape the submissions queue, return up to *max_images* pairs.

        *filters* controls the status/sort/submitter query parameters (the
        GUI passes the user's filter selections here). *skip* entries are
        consumed and discarded before collecting results, letting callers
        page through the queue in batches.
        """
        filters = filters or QueueFilters()
        queue_url = filters.to_url()
        results: list[tuple[QueueEntry, SubmissionMeta]] = []
        seen_urls: set[str] = set()
        skipped = 0
        page = 1
        base_url = queue_url.rstrip("&")

        while len(results) < max_images:
            paged_url = f"{base_url}&page={page}"
            resp = self._get(paged_url, timeout=30)
            if resp.status_code != 200:
                log.warning("queue page %d returned HTTP %d; stopping", page, resp.status_code)
                break

            soup = BeautifulSoup(resp.text, "html.parser")
            found_on_page = 0

            for link in soup.select("a.lightgallery-link"):
                img_url = str(link.get("href", "")).strip()
                if not img_url or img_url in seen_urls:
                    continue
                try:
                    validate_image_url(img_url)
                except ValidationError:
                    continue

                container = link.find_parent("div", class_="flex-md-row")
                if container is None:
                    continue

                submission_id: int | None = None
                sub_link = container.find("a", href=re.compile(r"/submissions/show/\d+"))
                if isinstance(sub_link, Tag):
                    submission_id = _parse_submission_id(str(sub_link.get("href", "")))
                if submission_id is None:
                    continue

                person_id: int | None = None
                person_link = container.find("a", href=re.compile(r"/browse/\d+/\d+"))
                if isinstance(person_link, Tag):
                    person_id = _parse_person_id(str(person_link.get("href", "")))

                name_tag = container.find("span", class_="gameitemname")
                alt = name_tag.get_text(strip=True) if isinstance(name_tag, Tag) else f"submission_{submission_id}"

                seen_urls.add(img_url)
                # Count every parsed entry — including skipped ones — so that
                # paging past a full page of skips still advances to page+1
                # instead of treating the page as empty.
                found_on_page += 1
                if skipped < skip:
                    skipped += 1
                    continue
                entry: QueueEntry = {"url": img_url, "alt": alt}
                meta: SubmissionMeta = {
                    "submission_id": submission_id,
                    "person_id": person_id,
                    "alt": alt,
                    "status": "pending",
                    "image_type": "source",
                    "collection_url": queue_url,
                    "downloaded_at": datetime.now(tz=UTC).isoformat(),
                }
                results.append((entry, meta))
                if len(results) >= max_images:
                    break

            if found_on_page == 0:
                if page == 1:
                    log.warning(
                        "queue page 1 loaded (%d bytes) but no entries matched the "
                        "expected layout — the site markup changed or the session is "
                        "logged out/expired.",
                        len(resp.text),
                    )
                break
            page += 1
            time.sleep(0.5)

        return results[:max_images]

    def scrape_collection(
        self,
        collection_url: str,
        statuses: set[str] | None = None,
        max_images: int = 50,
    ) -> list[tuple[QueueEntry, SubmissionMeta]]:
        """Scrape a collection page, filtering rows by *statuses*.

        *statuses* defaults to ``{"pending", "in_progress"}`` when ``None``.
        """
        validate_sitsi_url(collection_url)
        if statuses is None:
            statuses = {"pending", "in_progress"}
        results: list[tuple[QueueEntry, SubmissionMeta]] = []
        page = 1

        while len(results) < max_images:
            paged_url = collection_url if page == 1 else f"{collection_url}?page={page}"
            resp = self._get(paged_url, timeout=30)
            if resp.status_code != 200:
                log.warning("collection page %d returned HTTP %d; stopping", page, resp.status_code)
                break

            soup = BeautifulSoup(resp.text, "html.parser")
            rows = (
                soup.select(".submission-row")
                or soup.select("tr[data-submission-id]")
                or soup.select("[data-id]")
                or soup.select(".submission")
                or soup.find_all("a", href=re.compile(r"/submissions/\d+"))
            )

            found_on_page = 0
            for row in rows:
                row_html = str(row)

                submission_id: int | None = None
                for attr in ("data-submission-id", "data-id"):
                    val = row.get(attr)
                    if val:
                        with contextlib.suppress(ValueError):
                            submission_id = int(str(val))
                        break
                if submission_id is None:
                    href = row.get("href", "") if row.name == "a" else ""
                    submission_id = _parse_submission_id(str(href))
                    if submission_id is None:
                        link = row.find("a", href=re.compile(r"/submissions/\d+"))
                        if isinstance(link, Tag):
                            submission_id = _parse_submission_id(str(link.get("href", "")))
                if submission_id is None:
                    continue

                status = _parse_status(row_html)
                if status not in statuses or _is_game_ready(row_html):
                    continue

                person_id: int | None = None
                person_link = row.find("a", href=re.compile(r"/browse/\d+/\d+"))
                if isinstance(person_link, Tag):
                    person_id = _parse_person_id(str(person_link.get("href", "")))

                img = row.find("img")
                if not isinstance(img, Tag):
                    continue
                src = str(img.get("src", ""))
                alt = str(img.get("alt", f"submission_{submission_id}")).strip()
                if not src:
                    continue

                full_url = src if src.startswith("http") else BASE_URL + src
                full_url = _strip_size_params(full_url)
                try:
                    validate_image_url(full_url)
                except ValidationError:
                    continue

                entry: QueueEntry = {"url": full_url, "alt": alt}
                meta: SubmissionMeta = {
                    "submission_id": submission_id,
                    "person_id": person_id,
                    "alt": alt,
                    "status": status,
                    "image_type": "source",
                    "collection_url": collection_url,
                    "downloaded_at": datetime.now(tz=UTC).isoformat(),
                }
                results.append((entry, meta))
                found_on_page += 1
                if len(results) >= max_images:
                    break

            if found_on_page == 0:
                if page == 1:
                    log.warning(
                        "collection page 1 loaded (%d bytes) but no rows matched the "
                        "expected layout or status filter — check the collection URL, "
                        "the site markup, or your session.",
                        len(resp.text),
                    )
                break
            page += 1
            time.sleep(0.5)

        return results[:max_images]

    def download_entries(
        self,
        pairs: list[tuple[QueueEntry, SubmissionMeta]],
        dest_dir: Path,
        write_sidecars: bool = True,
        progress: ProgressFn | None = None,
    ) -> list[DownloadResult]:
        """Download every ``(entry, meta)`` pair into *dest_dir*.

        Filenames come from each entry's alt text (collisions get a numeric
        suffix). When *write_sidecars* is true a ``.sitsi.json`` metadata file
        is written next to each successful download. *progress*, if given, is
        called as ``progress(done, total, result)`` after each item — the GUI
        uses it to drive its progress bar and log.
        """
        dest_dir.mkdir(parents=True, exist_ok=True)
        results: list[DownloadResult] = []
        total = len(pairs)

        for i, (entry, meta) in enumerate(pairs, 1):
            url = entry["url"]
            alt = entry["alt"]
            submission_id = meta["submission_id"]

            ext = _guess_extension(url, "")
            base = _safe_filename(alt)
            filename = base if base.lower().endswith(ext.lower()) else base + ext
            dest = dest_dir / filename
            if dest.exists():
                dest = dest_dir / f"{Path(filename).stem}_{i}{ext}"

            result = self.download_image(url, dest)
            result.submission_id = submission_id

            if result.ok and result.path and write_sidecars:
                result.path.with_suffix(SIDECAR_SUFFIX).write_text(json.dumps(meta, indent=2), encoding="utf-8")

            results.append(result)
            if progress is not None:
                progress(i, total, result)
            time.sleep(0.2)

        return results


__all__ = ["SortitoutsiAPI", "DownloadResult", "QueueFilters", "ProgressFn"]
