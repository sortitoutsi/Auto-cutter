#!/usr/bin/env python3
"""GUI worker threads (pipeline / submit / download).

Extracted from gui.py. Each QThread runs off the UI thread and communicates
back via signals. Tests monkeypatch ``gui_workers.SortitoutsiAPI`` to run the
download/submit workers without touching the network.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from PySide6.QtCore import QThread, Signal

from image_cropper.gui_common import (
    IMG_TYPE_FINAL,
    IMG_TYPE_TRANSPARENT,
    PYTHON,
    STATUS_DONE,
    STATUS_ERROR,
    STATUS_RUNNING,
    STATUS_SKIPPED,
    STEP_LABEL,
    STEP_MODULE,
    STEPS,
    TRANSPARENT_SKIP_STEPS,
    ImageEntry,
)
from image_cropper.sitsi_api import QueueFilters, SortitoutsiAPI


# ── worker thread ──────────────────────────────────────────────────────────────
class PipelineWorker(QThread):
    """Background thread that runs pipeline steps for a batch of images.

    Each step is executed by spawning a subprocess running
    ``python -m image_cropper.pipeline.<module>``.  Subprocess isolation means
    GPU/ML memory is released after every step and a crash in one step cannot
    corrupt the GUI process.

    Input chaining: for each image the worker walks backwards through earlier
    steps to find the most recent output and feeds it as input to the next
    step.  This allows non-consecutive step selections (e.g. running only
    steps 4 and 6) to work without requiring every intermediate step to have
    completed first.

    Signals:
        log (str): Human-readable line to append to the UI log pane.
        progress (int, int): ``(current, total)`` task counts for the progress bar.
        image_step_done (str, str, str): ``(image_name, step_id, status)`` — emitted
            once per image per step so list-item icons update immediately.
        finished_all: Emitted once all images and steps have been processed.
    """

    log = Signal(str)
    progress = Signal(int, int)  # current, total
    image_step_done = Signal(str, str, str)  # image_name, step, status
    finished_all = Signal()

    def __init__(
        self,
        entries: list[ImageEntry],
        steps_to_run: list[str],
        session_dir: Path,
        chin_pixels: int,
        show_debug: bool,
        canvas_size: str = "auto",
        parent=None,
    ):
        super().__init__(parent)
        self.entries = entries
        self.steps_to_run = steps_to_run
        self.session_dir = session_dir
        self.chin_pixels = chin_pixels
        self.show_debug = show_debug
        self.canvas_size = canvas_size
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        total = len(self.entries) * len(self.steps_to_run)
        done = 0

        for step in self.steps_to_run:
            if self._cancelled:
                break
            self.log.emit(f"\n── {STEP_LABEL[step]} ──────────────────")
            step_out = self.session_dir / step
            step_out.mkdir(parents=True, exist_ok=True)

            for entry in self.entries:
                if self._cancelled:
                    break

                # Skip steps not applicable to this image type
                if entry.image_type == IMG_TYPE_FINAL:
                    entry.statuses[step] = STATUS_SKIPPED
                    self.image_step_done.emit(entry.name, step, STATUS_SKIPPED)
                    done += 1
                    self.progress.emit(done, total)
                    continue
                if entry.image_type == IMG_TYPE_TRANSPARENT and step in TRANSPARENT_SKIP_STEPS:
                    entry.statuses[step] = STATUS_SKIPPED
                    self.image_step_done.emit(entry.name, step, STATUS_SKIPPED)
                    done += 1
                    self.progress.emit(done, total)
                    continue

                # Determine input for this step.
                # Walk backward through all earlier steps to find the most
                # recent available output; fall back to the original image so
                # that non-consecutive step selections (e.g. steps 4 + 6 on an
                # already-transparent image) work without requiring every
                # intermediate step to have run first.
                if step == "align":
                    in_path = entry.original
                else:
                    step_idx = STEPS.index(step)
                    in_path = None
                    for prev in reversed(STEPS[:step_idx]):
                        if prev in entry.outputs and entry.outputs[prev].exists():
                            in_path = entry.outputs[prev]
                            break
                    if in_path is None:
                        in_path = entry.original

                entry.statuses[step] = STATUS_RUNNING
                self.image_step_done.emit(entry.name, step, STATUS_RUNNING)
                self.log.emit(f"  [{entry.name}]")

                success, out_path = self._run_step(step, in_path, step_out, entry)

                if success and out_path and out_path.exists():
                    entry.outputs[step] = out_path
                    entry.statuses[step] = STATUS_DONE
                    self.image_step_done.emit(entry.name, step, STATUS_DONE)
                elif success is None:
                    entry.statuses[step] = STATUS_SKIPPED
                    self.image_step_done.emit(entry.name, step, STATUS_SKIPPED)
                else:
                    entry.statuses[step] = STATUS_ERROR
                    self.image_step_done.emit(entry.name, step, STATUS_ERROR)

                done += 1
                self.progress.emit(done, total)

        self.finished_all.emit()

    def _run_step(
        self,
        step: str,
        in_path: Path,
        out_dir: Path,
        entry: ImageEntry,
    ) -> tuple[bool | None, Path | None]:
        """Run one step for one image. Returns (success, out_path)."""
        module = STEP_MODULE[step]

        # Build expected output filename
        out_name = in_path.name if step in ("align", "crop_face") else in_path.stem + ".png"

        out_path = out_dir / out_name

        # All scripts process whole directories — copy this one image into a temp dir
        tmp_in = self._make_single_file_dir(in_path, step)

        base_cmd = [PYTHON, "-m", module]
        debug_flag = ["--debug"] if self.show_debug else []

        if step == "align" or step == "crop_face":
            cmd = base_cmd + [str(tmp_in), str(out_dir)] + debug_flag
        elif step == "remove_bg":
            cmd = base_cmd + ["--input", str(tmp_in), "--output", str(out_dir)] + debug_flag
        elif step == "crop_portrait":
            cmd = base_cmd + [str(tmp_in), str(out_dir), "--chin-pixels", str(self.chin_pixels)] + debug_flag
        elif step == "deglow":
            cmd = base_cmd + [str(tmp_in), str(out_dir), "--overwrite"] + debug_flag
        elif step == "center":
            cmd = base_cmd + [str(tmp_in), str(out_dir), "--canvas-size", self.canvas_size] + debug_flag
        else:
            return False, None

        env = os.environ.copy()

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=env,
            )
            stdout = result.stdout.strip()
            stderr = result.stderr.strip()
            for line in (stdout + "\n" + stderr).strip().splitlines():
                if line.strip():
                    self.log.emit(f"    {line}")

            if tmp_in and tmp_in.exists():
                shutil.rmtree(tmp_in, ignore_errors=True)

            if result.returncode != 0:
                return False, None

            # Collect any debug images produced for this step
            if self.show_debug:
                debug_dir = out_dir / "debug"
                if debug_dir.exists():
                    stem = in_path.stem
                    debug_files = sorted(debug_dir.glob(f"{stem}_*.png"))
                    debug_files += sorted(debug_dir.glob(f"{stem}_*.jpg"))
                    if debug_files:
                        entry.debug_images[step] = debug_files

            # Check if output was produced
            if out_path.exists():
                return True, out_path

            # Sometimes output name differs (e.g. stem changes) — scan dir
            candidates = list(out_dir.glob(in_path.stem + "*"))
            candidates = [p for p in candidates if p.is_file() and "debug" not in p.parts]
            if candidates:
                return True, candidates[0]

            # Script may have skipped the image legitimately
            self.log.emit("    (no output — image may have been skipped)")
            return None, None

        except Exception as e:
            self.log.emit(f"    ERROR: {e}")
            if tmp_in and tmp_in.exists():
                shutil.rmtree(tmp_in, ignore_errors=True)
            return False, None

    def _make_single_file_dir(self, in_path: Path, step: str) -> Path:
        """
        Scripts process entire directories. Copy this one image into a temp dir
        so we can run them per-file.
        """
        tmp_dir = self.session_dir / f"_tmp_{step}_{in_path.stem}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        dst = tmp_dir / in_path.name
        if not dst.exists():
            shutil.copy2(in_path, dst)
        return tmp_dir


# ── submit worker ──────────────────────────────────────────────────────────────
class SubmitWorker(QThread):
    """Background thread that posts a finished cutout to sortitoutsi.net.

    Calls ``submit_cutout()`` from ``pipeline.submit_cutout`` and emits
    ``finished`` with the result.  Running in a thread keeps the GUI
    responsive during the HTTP round-trip.

    Signals:
        log (str): Progress / error lines for the UI log pane.
        finished (bool, str): ``(ok, message)`` — True on success; message
            contains a human-readable summary and, on success, the submission URL.
    """

    log = Signal(str)
    finished = Signal(bool, str)  # ok, message

    def __init__(self, image_path: Path, submission_id: int, cookie_str: str, parent=None):
        super().__init__(parent)
        self.image_path = image_path
        self.submission_id = submission_id
        self.cookie_str = cookie_str

    def run(self):
        try:
            api = SortitoutsiAPI(self.cookie_str)
            result = api.submit_cutout(self.image_path, self.submission_id)
            if result["ok"]:
                msg = result["message"]
                if result["submission_url"]:
                    msg += f"\n{result['submission_url']}"
                self.finished.emit(True, msg)
            else:
                self.finished.emit(False, result["message"])
        except Exception as e:
            self.finished.emit(False, str(e))


# ── download worker ────────────────────────────────────────────────────────────
class DownloadWorker(QThread):
    """Background thread that scrapes and downloads source images from sortitoutsi.net.

    Two explicit modes (no URL sniffing):
    - ``mode="queue"``: scrape the pending queue using *filters* (the user's
      status/sort/submitter selections actually take effect here).
    - ``mode="collection"``: scrape the given *collection_url*.

    A ``.sitsi.json`` sidecar is written next to every downloaded image so
    ``submit_cutout()`` can post the finished cutout back without the user
    re-entering the submission ID.

    Signals:
        log (str): Progress / error lines for the UI log pane.
        progress (int, int): ``(done, total)`` for the progress bar.
        finished (int, str): ``(count_downloaded, output_dir_path)``.
    """

    log = Signal(str)
    progress = Signal(int, int)   # done, total
    finished = Signal(int, str)   # count downloaded, out_dir path

    def __init__(
        self,
        out_dir: Path,
        cookie_str: str = "",
        *,
        mode: str = "queue",
        filters: QueueFilters | None = None,
        collection_url: str = "",
        skip: int = 0,
        parent=None,
    ):
        super().__init__(parent)
        self.out_dir = out_dir
        self.cookie_str = cookie_str
        self.mode = mode
        self.filters = filters
        self.collection_url = collection_url
        self.skip = skip

    def run(self):
        try:
            api = SortitoutsiAPI(self.cookie_str or "session=anonymous")

            if self.mode == "queue":
                self.log.emit("Fetching queue…")
                pairs = api.scrape_queue(max_images=50, skip=self.skip, filters=self.filters)
            else:
                self.log.emit("Scraping collection…")
                pairs = api.scrape_collection(
                    self.collection_url, statuses={"pending", "in_progress"}, max_images=50
                )

            if not pairs:
                self.log.emit("  No downloadable source images found.")
                self.finished.emit(0, str(self.out_dir))
                return

            self.log.emit(f"  Found {len(pairs)} source image(s). Downloading…")
            self.progress.emit(0, len(pairs))

            def _on_progress(done: int, total: int, result) -> None:
                if result.ok and result.path:
                    self.log.emit(f"  [{done}/{total}] {result.path.name}")
                else:
                    name = Path(urlparse(result.url).path).name or "image"
                    self.log.emit(f"  [{done}/{total}] ERROR {name}: {result.message}")
                self.progress.emit(done, total)

            results = api.download_entries(pairs, self.out_dir, progress=_on_progress)
            ok = sum(1 for r in results if r.ok)
            self.finished.emit(ok, str(self.out_dir))
        except Exception as e:
            self.log.emit(f"  Download error: {e}")
            self.finished.emit(0, str(self.out_dir))
