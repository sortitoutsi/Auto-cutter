"""Tests for submit_cutout: sidecar metadata loading and the CLI wrapper."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from image_cropper.pipeline import submit_cutout
from image_cropper.pipeline.submit_cutout import load_metadata
from image_cropper.types import SubmitResult

META = {
    "submission_id": 9000001,
    "person_id": 501,
    "alt": "Alpha One",
    "status": "pending",
    "image_type": "source",
    "collection_url": "https://sortitoutsi.net/graphics/submissions/1/queue",
    "downloaded_at": "2026-01-01T00:00:00+00:00",
}


# ---------------------------------------------------------------------------
# load_metadata
# ---------------------------------------------------------------------------


def test_load_metadata_direct_sidecar(tmp_path: Path) -> None:
    img = tmp_path / "alpha.png"
    img.write_bytes(b"x")
    (tmp_path / "alpha.sitsi.json").write_text(json.dumps(META))

    meta = load_metadata(img)

    assert meta is not None
    assert meta["submission_id"] == 9000001
    assert meta["alt"] == "Alpha One"


@pytest.mark.parametrize("suffix", ["_final", "_dg"])
def test_load_metadata_strips_pipeline_suffixes(tmp_path: Path, suffix: str) -> None:
    img = tmp_path / f"alpha{suffix}.png"
    img.write_bytes(b"x")
    (tmp_path / "alpha.sitsi.json").write_text(json.dumps(META))

    meta = load_metadata(img)

    assert meta is not None
    assert meta["submission_id"] == 9000001


def test_load_metadata_missing_returns_none(tmp_path: Path) -> None:
    assert load_metadata(tmp_path / "nothing.png") is None


def test_load_metadata_corrupt_json_returns_none(tmp_path: Path) -> None:
    img = tmp_path / "bad.png"
    img.write_bytes(b"x")
    (tmp_path / "bad.sitsi.json").write_text("{not json")

    assert load_metadata(img) is None


def test_load_metadata_non_dict_json_returns_none(tmp_path: Path) -> None:
    img = tmp_path / "list.png"
    img.write_bytes(b"x")
    (tmp_path / "list.sitsi.json").write_text("[1, 2, 3]")

    assert load_metadata(img) is None


def test_load_metadata_filters_unknown_keys(tmp_path: Path) -> None:
    img = tmp_path / "extra.png"
    img.write_bytes(b"x")
    (tmp_path / "extra.sitsi.json").write_text(json.dumps({**META, "surprise": True}))

    meta = load_metadata(img)

    assert meta is not None
    assert "surprise" not in meta


# ---------------------------------------------------------------------------
# CLI main()
# ---------------------------------------------------------------------------


class FakeAPI:
    instances: list[FakeAPI] = []
    result: SubmitResult = SubmitResult(ok=True, submission_url="https://sortitoutsi.net/graphics/submissions/show/1", message="submitted successfully (HTTP 200)")

    def __init__(self, cookie_str: str) -> None:
        self.cookie_str = cookie_str
        self.calls: list[tuple[Path, int]] = []
        FakeAPI.instances.append(self)

    def submit_cutout(self, image_path: Path, submission_id: int) -> SubmitResult:
        self.calls.append((image_path, submission_id))
        return FakeAPI.result


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> type[FakeAPI]:
    FakeAPI.instances = []
    FakeAPI.result = SubmitResult(
        ok=True,
        submission_url="https://sortitoutsi.net/graphics/submissions/show/1",
        message="submitted successfully (HTTP 200)",
    )
    monkeypatch.setattr(submit_cutout, "SortitoutsiAPI", FakeAPI)
    return FakeAPI


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["submit_cutout", *argv])
    submit_cutout.main()


def test_submit_with_explicit_id(fake_api, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SITSI_COOKIE", "laravel_session=abc123")
    img = tmp_path / "cutout.png"
    img.write_bytes(b"x")

    _run_cli(monkeypatch, str(img), "--submission-id", "1234")

    (api,) = fake_api.instances
    assert api.cookie_str == "laravel_session=abc123"
    assert api.calls == [(img, 1234)]
    out = capsys.readouterr().out
    assert "Success" in out and "show/1" in out


def test_submit_reads_id_from_sidecar(fake_api, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SITSI_COOKIE", "laravel_session=abc123")
    img = tmp_path / "alpha_final.png"
    img.write_bytes(b"x")
    (tmp_path / "alpha.sitsi.json").write_text(json.dumps(META))

    _run_cli(monkeypatch, str(img))

    (api,) = fake_api.instances
    assert api.calls == [(img, 9000001)]
    assert "9000001" in capsys.readouterr().out


def test_submit_without_id_or_sidecar_exits(fake_api, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SITSI_COOKIE", "laravel_session=abc123")
    img = tmp_path / "orphan.png"
    img.write_bytes(b"x")

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, str(img))

    assert exc.value.code == 1
    assert "no .sitsi.json sidecar" in capsys.readouterr().err
    assert fake_api.instances == []


def test_submit_without_cookie_exits(fake_api, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("SITSI_COOKIE", raising=False)
    img = tmp_path / "cutout.png"
    img.write_bytes(b"x")

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, str(img), "--submission-id", "1")

    assert exc.value.code == 1
    assert "SITSI_COOKIE" in capsys.readouterr().err
    assert fake_api.instances == []


def test_submit_failure_exits_nonzero(fake_api, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SITSI_COOKIE", "laravel_session=abc123")
    fake_api.result = SubmitResult(ok=False, submission_url=None, message="unexpected response HTTP 419")
    img = tmp_path / "cutout.png"
    img.write_bytes(b"x")

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, str(img), "--submission-id", "1")

    assert exc.value.code == 1
    assert "HTTP 419" in capsys.readouterr().err
