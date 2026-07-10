"""Tests for the GUI worker threads (DownloadWorker / SubmitWorker).

`image_cropper.gui.SortitoutsiAPI` is monkeypatched with in-process fakes,
so the QThreads run instantly and never touch the network. Signals are
captured with direct connections (thread-safe list appends) plus
qtbot.waitSignal on the terminal `finished` signal.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6", reason="GUI tests need PySide6 (not installed in light CI env)")
pytest.importorskip("pytestqt", reason="GUI tests need pytest-qt")

from PySide6.QtCore import Qt  # noqa: E402

from image_cropper import gui, gui_workers  # noqa: E402
from image_cropper.sitsi_api import DownloadResult, QueueFilters, SortitoutsiAPI  # noqa: E402
from image_cropper.types import SubmitResult  # noqa: E402

QUEUE_URL = "https://sortitoutsi.net/graphics/submissions/1/queue?type=source&status=pending&sort=submitted_at-desc&submit=1"
COLLECTION_URL = "https://sortitoutsi.net/graphics/submissions/collection/59843"


def _meta(sub_id: int, alt: str) -> dict:
    return {
        "submission_id": sub_id,
        "person_id": None,
        "alt": alt,
        "status": "pending",
        "image_type": "source",
        "collection_url": QUEUE_URL,
        "downloaded_at": "2026-01-01T00:00:00+00:00",
    }


def _pairs(*names: str) -> list[tuple]:
    return [
        ({"url": f"https://sortitoutsi.b-cdn.net/uploads/{n}.png", "alt": n}, _meta(9000000 + i, n))
        for i, n in enumerate(names, 1)
    ]


class FakeDownloadAPI:
    """Fake SortitoutsiAPI for DownloadWorker tests."""

    instances: list[FakeDownloadAPI] = []
    pairs: list[tuple] = []
    fail_urls: set[str] = set()
    scrape_exc: Exception | None = None

    def __init__(self, cookie_str: str) -> None:
        self.cookie_str = cookie_str
        self.scrape_calls: list[tuple] = []
        FakeDownloadAPI.instances.append(self)

    def scrape_queue(self, max_images: int = 50, skip: int = 0, filters=None):
        if FakeDownloadAPI.scrape_exc is not None:
            raise FakeDownloadAPI.scrape_exc
        self.scrape_calls.append(("queue", max_images, skip, filters))
        return FakeDownloadAPI.pairs

    def scrape_collection(self, url: str, statuses=None, max_images: int = 50):
        if FakeDownloadAPI.scrape_exc is not None:
            raise FakeDownloadAPI.scrape_exc
        self.scrape_calls.append(("collection", url, frozenset(statuses or set()), max_images))
        return FakeDownloadAPI.pairs

    def download_image(self, url: str, dest: Path) -> DownloadResult:
        if url in FakeDownloadAPI.fail_urls:
            return DownloadResult(ok=False, path=None, submission_id=None, url=url, message="boom")
        dest.write_bytes(b"\x89PNG fake")
        return DownloadResult(ok=True, path=dest, submission_id=None, url=url, message="saved")

    # Exercise the real download loop (filenames, sidecars, progress) against
    # this fake's controllable download_image.
    def download_entries(self, pairs, dest_dir, write_sidecars=True, progress=None):
        return SortitoutsiAPI.download_entries(self, pairs, dest_dir, write_sidecars, progress)


@pytest.fixture
def fake_download_api(monkeypatch: pytest.MonkeyPatch) -> type[FakeDownloadAPI]:
    FakeDownloadAPI.instances = []
    FakeDownloadAPI.pairs = _pairs("alpha", "bravo")
    FakeDownloadAPI.fail_urls = set()
    FakeDownloadAPI.scrape_exc = None
    monkeypatch.setattr(gui_workers, "SortitoutsiAPI", FakeDownloadAPI)
    monkeypatch.setattr("time.sleep", lambda _s: None)  # kill the courtesy delay
    return FakeDownloadAPI


def _run_worker(qtbot, worker) -> tuple[list, list, list]:
    """Start *worker*, wait for finished, return (finished_args, progress, log)."""
    progress: list[tuple[int, int]] = []
    log: list[str] = []
    worker.progress.connect(lambda a, b: progress.append((a, b)), Qt.ConnectionType.DirectConnection)
    worker.log.connect(log.append, Qt.ConnectionType.DirectConnection)
    with qtbot.waitSignal(worker.finished, timeout=5000) as blocker:
        worker.start()
    worker.wait(2000)
    return blocker.args, progress, log


# ---------------------------------------------------------------------------
# DownloadWorker
# ---------------------------------------------------------------------------


def test_download_worker_queue_routing_passes_filters(qtbot, fake_download_api, tmp_path):
    filters = QueueFilters(status="completed", sort="submitted_at-asc", submitted_by_id=42)
    worker = gui.DownloadWorker(
        tmp_path, "laravel_session=abc", mode="queue", filters=filters, skip=7
    )

    args, progress, _log = _run_worker(qtbot, worker)

    assert args == [2, str(tmp_path)]
    (api,) = fake_download_api.instances
    assert api.cookie_str == "laravel_session=abc"
    # the user's filter selection reaches the scraper (previously dropped)
    assert api.scrape_calls == [("queue", 50, 7, filters)]
    assert progress == [(0, 2), (1, 2), (2, 2)]
    # files + sidecars written
    assert (tmp_path / "alpha.png").exists()
    assert (tmp_path / "alpha.sitsi.json").exists()
    assert (tmp_path / "bravo.png").exists()
    assert (tmp_path / "bravo.sitsi.json").exists()


def test_download_worker_collection_routing(qtbot, fake_download_api, tmp_path):
    worker = gui.DownloadWorker(
        tmp_path, "laravel_session=abc", mode="collection", collection_url=COLLECTION_URL
    )

    args, _progress, _log = _run_worker(qtbot, worker)

    assert args[0] == 2
    (api,) = fake_download_api.instances
    assert api.scrape_calls == [("collection", COLLECTION_URL, frozenset({"pending", "in_progress"}), 50)]


def test_download_worker_anonymous_cookie_fallback(qtbot, fake_download_api, tmp_path):
    worker = gui.DownloadWorker(tmp_path, "", mode="queue")

    _run_worker(qtbot, worker)

    (api,) = fake_download_api.instances
    assert api.cookie_str == "session=anonymous"


def test_download_worker_continues_after_item_failure(qtbot, fake_download_api, tmp_path):
    fake_download_api.fail_urls = {"https://sortitoutsi.b-cdn.net/uploads/alpha.png"}
    worker = gui.DownloadWorker(tmp_path, "laravel_session=abc", mode="queue")

    args, progress, log = _run_worker(qtbot, worker)

    assert args == [1, str(tmp_path)]  # one ok, one failed
    assert progress == [(0, 2), (1, 2), (2, 2)]  # progress still advances past the failure
    assert not (tmp_path / "alpha.png").exists()
    assert not (tmp_path / "alpha.sitsi.json").exists()
    assert (tmp_path / "bravo.png").exists()
    assert any("ERROR alpha" in line for line in log)


def test_download_worker_empty_scrape_finishes_zero(qtbot, fake_download_api, tmp_path):
    fake_download_api.pairs = []
    worker = gui.DownloadWorker(tmp_path, "", mode="queue")

    args, _progress, log = _run_worker(qtbot, worker)

    assert args == [0, str(tmp_path)]
    assert any("No downloadable source images found" in line for line in log)


def test_download_worker_exception_finishes_zero(qtbot, fake_download_api, tmp_path):
    fake_download_api.scrape_exc = RuntimeError("scrape blew up")
    worker = gui.DownloadWorker(tmp_path, "", mode="queue")

    args, _progress, log = _run_worker(qtbot, worker)

    assert args == [0, str(tmp_path)]
    assert any("Download error: scrape blew up" in line for line in log)


# ---------------------------------------------------------------------------
# SubmitWorker
# ---------------------------------------------------------------------------


class FakeSubmitAPI:
    instances: list[FakeSubmitAPI] = []
    result: SubmitResult | None = None
    exc: Exception | None = None

    def __init__(self, cookie_str: str) -> None:
        self.cookie_str = cookie_str
        self.calls: list[tuple[Path, int]] = []
        FakeSubmitAPI.instances.append(self)

    def submit_cutout(self, image_path: Path, submission_id: int) -> SubmitResult:
        if FakeSubmitAPI.exc is not None:
            raise FakeSubmitAPI.exc
        self.calls.append((image_path, submission_id))
        assert FakeSubmitAPI.result is not None
        return FakeSubmitAPI.result


@pytest.fixture
def fake_submit_api(monkeypatch: pytest.MonkeyPatch) -> type[FakeSubmitAPI]:
    FakeSubmitAPI.instances = []
    FakeSubmitAPI.exc = None
    FakeSubmitAPI.result = SubmitResult(
        ok=True,
        submission_url="https://sortitoutsi.net/graphics/submissions/show/9000001",
        message="submitted successfully (HTTP 200)",
    )
    monkeypatch.setattr(gui_workers, "SortitoutsiAPI", FakeSubmitAPI)
    return FakeSubmitAPI


def test_submit_worker_success_includes_url(qtbot, fake_submit_api, tmp_path):
    img = tmp_path / "cutout.png"
    img.write_bytes(b"x")
    worker = gui.SubmitWorker(img, 9000001, "laravel_session=abc")

    with qtbot.waitSignal(worker.finished, timeout=5000) as blocker:
        worker.start()
    worker.wait(2000)

    ok, message = blocker.args
    assert ok is True
    assert "show/9000001" in message
    (api,) = fake_submit_api.instances
    assert api.calls == [(img, 9000001)]


def test_submit_worker_failure_passes_message(qtbot, fake_submit_api, tmp_path):
    fake_submit_api.result = SubmitResult(ok=False, submission_url=None, message="unexpected response HTTP 419")
    worker = gui.SubmitWorker(tmp_path / "c.png", 1, "laravel_session=abc")

    with qtbot.waitSignal(worker.finished, timeout=5000) as blocker:
        worker.start()
    worker.wait(2000)

    assert blocker.args == [False, "unexpected response HTTP 419"]


def test_submit_worker_exception_reports_error(qtbot, fake_submit_api, tmp_path):
    fake_submit_api.exc = RuntimeError("cookie rejected")
    worker = gui.SubmitWorker(tmp_path / "c.png", 1, "laravel_session=abc")

    with qtbot.waitSignal(worker.finished, timeout=5000) as blocker:
        worker.start()
    worker.wait(2000)

    assert blocker.args == [False, "cookie rejected"]
