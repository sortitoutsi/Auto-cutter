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
import shutil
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


@pytest.fixture
def input_dir(sample_image: Path, tmp_path: Path) -> Path:
    """A directory containing one sample image (align/crop_source take dirs)."""
    d = tmp_path / "in"
    d.mkdir()
    shutil.copy(sample_image, d / sample_image.name)
    return d


def _run_step(module: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", f"image_cropper.pipeline.{module}", *args],
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_align_produces_output(input_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "aligned"
    proc = _run_step("align", str(input_dir), str(out_dir))

    assert proc.returncode == 0, proc.stderr
    assert list(out_dir.glob("*.*")), f"align produced no output; stdout: {proc.stdout}"


def test_crop_source_produces_output(input_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "cropped"
    proc = _run_step("crop_source", str(input_dir), str(out_dir))

    # A sample without a detectable face still exits 0 but may write nothing
    # (the image is skipped). The tool must not crash.
    assert proc.returncode == 0, proc.stderr


def test_remove_background_cli_wiring() -> None:
    proc = _run_step("remove_background", "--help")

    assert proc.returncode == 0
    assert "usage" in proc.stdout.lower()


@pytest.mark.skipif(os.environ.get("RUN_ML_HEAVY") != "1", reason="set RUN_ML_HEAVY=1 to run BiRefNet inference")
def test_remove_background_inference(input_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "transparent"
    proc = _run_step("remove_background", "--input", str(input_dir), "--output", str(out_dir))

    assert proc.returncode == 0, proc.stderr
    assert list(out_dir.glob("*.png"))
