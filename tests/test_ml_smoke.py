"""Opt-in smoke tests for the ML-backed pipeline steps.

Run with `pytest -m ml` (or `make test-ml`). Each step is executed exactly
the way the GUI runs it — as a `python -m image_cropper.pipeline.<step>`
subprocess — against a real sample image from benchmarks/local_samples/
(skipped when no samples are present).

remove_background is only exercised for CLI wiring (`--help`) unless
RUN_ML_HEAVY=1 is set: real inference downloads multi-GB BiRefNet weights.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.ml

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "benchmarks" / "local_samples"


@pytest.fixture(scope="module")
def sample_image() -> Path:
    samples = sorted(SAMPLES_DIR.glob("*.png")) if SAMPLES_DIR.exists() else []
    if not samples:
        pytest.skip(f"no local sample images in {SAMPLES_DIR}")
    return samples[0]


def _run_step(module: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", f"image_cropper.pipeline.{module}", *args],
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_align_produces_output(sample_image: Path, tmp_path: Path) -> None:
    proc = _run_step("align", str(sample_image), str(tmp_path))

    assert proc.returncode == 0, proc.stderr
    outputs = list(tmp_path.glob("*"))
    assert outputs, f"align produced no output; stdout: {proc.stdout}"


def test_crop_source_produces_output(sample_image: Path, tmp_path: Path) -> None:
    proc = _run_step("crop_source", str(sample_image), str(tmp_path))

    # A sample without a detectable face exits non-zero with a skip note —
    # accept either, but the tool must not crash.
    assert proc.returncode in (0, 1), proc.stderr
    if proc.returncode == 0:
        assert list(tmp_path.glob("*")), "crop_source succeeded but wrote nothing"


def test_remove_background_cli_wiring() -> None:
    proc = _run_step("remove_background", "--help")

    assert proc.returncode == 0
    assert "usage" in proc.stdout.lower()


@pytest.mark.skipif(os.environ.get("RUN_ML_HEAVY") != "1", reason="set RUN_ML_HEAVY=1 to run BiRefNet inference")
def test_remove_background_inference(sample_image: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.png"
    proc = _run_step("remove_background", "--input", str(sample_image), "--output", str(out))

    assert proc.returncode == 0, proc.stderr
    assert out.exists()
