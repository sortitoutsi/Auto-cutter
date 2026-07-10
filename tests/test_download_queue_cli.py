"""Tests for the download_queue CLI wrapper (`main()`).

The SortitoutsiAPI class is monkeypatched with a recording fake, so these
tests cover argument parsing, cookie validation, mode routing, and exit
codes — no HTTP.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from image_cropper.pipeline import download_queue
from image_cropper.sitsi_api import DownloadResult


class FakeAPI:
    """Records constructor + method calls; returns canned results."""

    instances: list[FakeAPI] = []
    queue_results: list[DownloadResult] = []
    collection_results: list[DownloadResult] = []

    def __init__(self, cookie_str: str) -> None:
        self.cookie_str = cookie_str
        self.calls: list[tuple] = []
        FakeAPI.instances.append(self)

    def download_queue(self, dest_dir: Path, max_images: int = 50):
        self.calls.append(("download_queue", dest_dir, max_images))
        return FakeAPI.queue_results

    def download_collection(self, collection_id: int, dest_dir: Path, **kwargs):
        self.calls.append(("download_collection", collection_id, dest_dir))
        return FakeAPI.collection_results


def _ok_result(n: int = 1) -> list[DownloadResult]:
    return [
        DownloadResult(ok=True, path=Path(f"img_{i}.png"), submission_id=i, url="u", message="saved")
        for i in range(n)
    ]


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> type[FakeAPI]:
    FakeAPI.instances = []
    FakeAPI.queue_results = _ok_result(2)
    FakeAPI.collection_results = _ok_result(3)
    monkeypatch.setattr(download_queue, "SortitoutsiAPI", FakeAPI)
    return FakeAPI


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["download_queue", *argv])
    download_queue.main()


def test_queue_mode_default_anonymous(fake_api, monkeypatch, tmp_path):
    monkeypatch.delenv("SITSI_COOKIE", raising=False)

    _run_cli(monkeypatch, "--output", str(tmp_path))

    (api,) = fake_api.instances
    assert api.cookie_str == "session=anonymous"
    assert api.calls == [("download_queue", tmp_path, 50)]


def test_queue_mode_uses_cookie_when_set(fake_api, monkeypatch, tmp_path):
    monkeypatch.setenv("SITSI_COOKIE", "laravel_session=abc123")

    _run_cli(monkeypatch, "--output", str(tmp_path))

    (api,) = fake_api.instances
    assert api.cookie_str == "laravel_session=abc123"


def test_collection_mode_parses_id(fake_api, monkeypatch, tmp_path):
    monkeypatch.setenv("SITSI_COOKIE", "laravel_session=abc123")

    _run_cli(
        monkeypatch,
        "--collection",
        "https://sortitoutsi.net/graphics/submissions/collection/59843",
        "--output",
        str(tmp_path),
    )

    (api,) = fake_api.instances
    assert api.calls == [("download_collection", 59843, tmp_path)]


def test_collection_mode_requires_cookie(fake_api, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("SITSI_COOKIE", raising=False)

    with pytest.raises(SystemExit) as exc:
        _run_cli(
            monkeypatch,
            "--collection",
            "https://sortitoutsi.net/graphics/submissions/collection/59843",
        )

    assert exc.value.code == 1
    assert "SITSI_COOKIE is required" in capsys.readouterr().err
    assert fake_api.instances == []  # bailed before any API construction


def test_collection_mode_rejects_unparseable_url(fake_api, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SITSI_COOKIE", "laravel_session=abc123")

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, "--collection", "https://sortitoutsi.net/graphics/whatever")

    assert exc.value.code == 1
    assert "could not parse collection ID" in capsys.readouterr().err


def test_bare_value_cookie_is_normalized(fake_api, monkeypatch, tmp_path):
    # A pasted bare value (no name) is wrapped with the session-cookie name
    # rather than rejected, so it just works.
    monkeypatch.setenv("SITSI_COOKIE", "rawSessionValue123")

    _run_cli(monkeypatch, "--output", str(tmp_path))

    (api,) = fake_api.instances
    assert api.cookie_str == "sortitoutsi_session=rawSessionValue123"


def test_invalid_cookie_exits(fake_api, monkeypatch, capsys):
    # A named pair whose name is illegal is rejected even after normalization.
    monkeypatch.setenv("SITSI_COOKIE", "bad name=value")

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch)

    assert exc.value.code == 1
    assert "invalid SITSI_COOKIE" in capsys.readouterr().err


def test_empty_results_exits_nonzero(fake_api, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("SITSI_COOKIE", raising=False)
    fake_api.queue_results = []

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, "--output", str(tmp_path))

    assert exc.value.code == 1
    assert "No downloadable source images found" in capsys.readouterr().err


def test_summary_counts_successes(fake_api, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("SITSI_COOKIE", raising=False)
    fake_api.queue_results = [
        DownloadResult(ok=True, path=Path("a.png"), submission_id=1, url="u", message="saved"),
        DownloadResult(ok=False, path=None, submission_id=2, url="u", message="failed"),
    ]

    _run_cli(monkeypatch, "--output", str(tmp_path))

    assert "Downloaded 1/2 images" in capsys.readouterr().out
