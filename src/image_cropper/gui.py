#!/usr/bin/env python3
"""
Image Cropper GUI — PySide6 frontend for the processing pipeline.

Launch:
    ./venv_bg/bin/python gui.py
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import (
    QRectF,
    QSize,
    Qt,
    QThread,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPalette,
    QPixmap,
    QTransform,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from image_cropper.errors import ValidationError
from image_cropper.pipeline.submit_cutout import load_metadata
from image_cropper.sitsi_api import SortitoutsiAPI
from image_cropper.sitsi_client import validate_cookie_string

# ── paths ──────────────────────────────────────────────────────────────────────
PYTHON = sys.executable  # GUI must be launched from the same venv as the scripts

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}

# Default output dir: ~/image-cropper-output (works on any OS,
# no assumption about a writable repo root).
DEFAULT_OUTPUT_DIR = Path.home() / "image-cropper-output"

# ── pipeline step definitions ──────────────────────────────────────────────────
STEPS = ["align", "crop_face", "remove_bg", "crop_portrait", "deglow", "center"]
STEP_LABEL = {
    "align": "1. Align Eyes",
    "crop_face": "2. Crop Face",
    "remove_bg": "3. Remove Background",
    "crop_portrait": "4. Crop Portrait",
    "deglow": "5. Deglow",
    "center": "6. Center on Canvas",
}
# Module names — invoked via `python -m image_cropper.pipeline.<module>`
STEP_MODULE = {
    "align": "image_cropper.pipeline.align",
    "crop_face": "image_cropper.pipeline.crop_source",
    "remove_bg": "image_cropper.pipeline.remove_background",
    "crop_portrait": "image_cropper.pipeline.crop_cutout",
    "deglow": "image_cropper.pipeline.deglow",
    "center": "image_cropper.pipeline.finalize_cutout",
}
# Short labels for the step strip in the viewer toolbar
STEP_SHORT = {
    "align": "Align",
    "crop_face": "Crop",
    "remove_bg": "Remove BG",
    "crop_portrait": "Portrait",
    "deglow": "Deglow",
    "center": "Center",
}

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_SKIPPED = "skipped"
STATUS_ERROR = "error"

STATUS_ICON = {
    STATUS_PENDING: "○",
    STATUS_RUNNING: "⟳",
    STATUS_DONE: "✓",
    STATUS_SKIPPED: "⊘",
    STATUS_ERROR: "✗",
}
STATUS_COLOR = {
    STATUS_PENDING: "#888",
    STATUS_RUNNING: "#4a9fd4",
    STATUS_DONE: "#4caf50",
    STATUS_SKIPPED: "#ff9800",
    STATUS_ERROR: "#f44336",
}

# ── image type categorization ──────────────────────────────────────────────────
IMG_TYPE_TRANSPARENT = "transparent"
IMG_TYPE_NON_TRANSPARENT = "non_transparent"
IMG_TYPE_FINAL = "final"

IMG_TYPE_LABELS = {
    IMG_TYPE_TRANSPARENT: "Transparent Source",
    IMG_TYPE_NON_TRANSPARENT: "Non-transparent Source",
    IMG_TYPE_FINAL: "Final Cutout",
}

IMG_TYPE_BADGE = {
    IMG_TYPE_TRANSPARENT: "[T]",
    IMG_TYPE_NON_TRANSPARENT: "[N]",
    IMG_TYPE_FINAL: "[★]",
}

# Steps that transparent-source images can skip (already have no background)
TRANSPARENT_SKIP_STEPS = frozenset({"align", "crop_face", "remove_bg"})


def _detect_image_type(path: Path) -> str:
    """Auto-detect image type: transparent if image has an alpha channel."""
    try:
        from PIL import Image as PilImage  # noqa: PLC0415
        with PilImage.open(path) as img:
            has_alpha = img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            )
        return IMG_TYPE_TRANSPARENT if has_alpha else IMG_TYPE_NON_TRANSPARENT
    except Exception:
        return IMG_TYPE_NON_TRANSPARENT


# ── image entry ────────────────────────────────────────────────────────────────
class ImageEntry:
    """Per-image state container for one loaded image.

    Tracks the original source path, the output file produced by each completed
    pipeline step, the per-step status strings, and the optional eye-alignment
    debug overlay.  One ImageEntry is created for every file the user loads;
    the GUI list widget holds a reference and updates the entry in-place as
    steps complete.
    """

    def __init__(self, path: Path):
        self.original = path
        self.name = path.name
        self.image_type: str = _detect_image_type(path)
        # step output paths (set after each step runs)
        self.outputs: dict[str, Path] = {}
        # step statuses — transparent images pre-mark skippable steps
        self.statuses: dict[str, str] = {
            s: (
                STATUS_SKIPPED
                if s in TRANSPARENT_SKIP_STEPS and self.image_type == IMG_TYPE_TRANSPARENT
                else STATUS_PENDING
            )
            for s in STEPS
        }
        # per-step debug images: step → sorted list of debug image paths
        self.debug_images: dict[str, list[Path]] = {}
        # approved for upload batches
        self.approved: bool = False

    def latest_output(self) -> Path | None:
        """Most recent step output, or original."""
        for step in reversed(STEPS):
            if step in self.outputs and self.outputs[step].exists():
                return self.outputs[step]
        return self.original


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

    Routes automatically based on the URL:
    - URLs containing ``/queue`` use ``collect_image_entries()`` (no auth needed).
    - Other URLs use ``collect_collection_entries()`` (requires session cookie).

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
        source_url: str,
        out_dir: Path,
        cookie_str: str = "",
        skip: int = 0,
        parent=None,
    ):
        super().__init__(parent)
        self.source_url = source_url
        self.cookie_str = cookie_str
        self.out_dir = out_dir
        self.skip = skip

    def run(self):
        import json
        import time

        try:
            cookie = self.cookie_str or "session=anonymous"
            api = SortitoutsiAPI(cookie)

            is_queue = "/queue" in self.source_url
            if is_queue:
                self.log.emit("Fetching queue…")
                pairs = api._scrape_queue(max_images=50, skip=self.skip)
            else:
                self.log.emit("Scraping collection…")
                pairs = api._scrape_collection(
                    self.source_url, statuses={"pending", "in_progress"}, max_images=50
                )

            if not pairs:
                self.log.emit("  No downloadable source images found.")
                self.finished.emit(0, str(self.out_dir))
                return

            self.log.emit(f"  Found {len(pairs)} source image(s). Downloading…")
            self.progress.emit(0, len(pairs))
            self.out_dir.mkdir(parents=True, exist_ok=True)

            ok = 0
            for i, (entry, meta) in enumerate(pairs, 1):
                url = entry["url"]
                alt = entry["alt"]
                from image_cropper.sitsi_api import _guess_extension, _safe_filename
                ext = _guess_extension(url, "")
                base = _safe_filename(alt)
                filename = base if base.lower().endswith(ext.lower()) else base + ext
                dest = self.out_dir / filename
                if dest.exists():
                    dest = self.out_dir / f"{Path(filename).stem}_{i}{ext}"

                result = api.download_image(url, dest)
                if result.ok and result.path:
                    result.path.with_suffix(".sitsi.json").write_text(
                        json.dumps(meta, indent=2), encoding="utf-8"
                    )
                    self.log.emit(f"  [{i}/{len(pairs)}] {result.path.name}")
                    ok += 1
                else:
                    self.log.emit(f"  [{i}/{len(pairs)}] ERROR {alt}: {result.message}")
                self.progress.emit(i, len(pairs))
                time.sleep(0.2)

            self.finished.emit(ok, str(self.out_dir))
        except Exception as e:
            self.log.emit(f"  Download error: {e}")
            self.finished.emit(0, str(self.out_dir))


# ── image list item ────────────────────────────────────────────────────────────
class ImageListItem(QListWidgetItem):
    """List widget item displaying an image thumbnail and per-step status icons.

    The second text line shows one STATUS_ICON symbol per pipeline step in
    order: ○ pending / ⟳ running / ✓ done / ⊘ skipped / ✗ error.
    Call ``_update()`` after mutating ``entry.statuses`` to refresh the display.
    """

    def __init__(self, entry: ImageEntry):
        super().__init__()
        self.entry = entry
        self._update()

    def _update(self):
        parts = []
        for step in STEPS:
            s = self.entry.statuses.get(step, STATUS_PENDING)
            parts.append(STATUS_ICON[s])
        status_str = " ".join(parts)
        badge = IMG_TYPE_BADGE.get(self.entry.image_type, "")
        self.setText(f"{badge} {self.entry.name}\n{status_str}")
        self.setToolTip(f"{self.entry.name} — {IMG_TYPE_LABELS.get(self.entry.image_type, '')}")
        if self.entry.image_type == IMG_TYPE_FINAL:
            self.setForeground(QColor("#f0c040"))
            flags = self.flags() | Qt.ItemFlag.ItemIsUserCheckable
            self.setFlags(flags)
            self.setCheckState(
                Qt.CheckState.Checked if self.entry.approved else Qt.CheckState.Unchecked
            )
        else:
            self.setForeground(QColor("#cccccc"))
            self.setFlags(self.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)


# ── interactive image canvas ───────────────────────────────────────────────────
_CHECKER_TILE_SIZE = 16  # pixels per checker square


class ImageCanvas(QGraphicsView):
    """Zoomable, pannable image viewer with switchable backgrounds.

    Backgrounds: "dark" (#1a1a1a), "light" (#f0f0f0), "checker" (grey
    checkerboard — standard transparency indicator).

    Zoom via scroll wheel (or Ctrl+scroll); pan via click-drag.
    """

    zoom_changed = Signal(float)

    # Background colours for the two checker colours
    _CHECKER_A = QColor("#808080")
    _CHECKER_B = QColor("#b0b0b0")
    _BG_DARK = QColor("#1a1a1a")
    _BG_LIGHT = QColor("#f0f0f0")

    def __init__(self, parent=None):
        self._scene = QGraphicsScene()  # must be an attribute — local var gets GC'd
        super().__init__(self._scene, parent)

        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.addItem(self._pixmap_item)

        self._bg_mode = "dark"
        self._has_image = False

        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setMinimumSize(300, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("border: none;")
        self._update_bg_brush()

    # ── public API ─────────────────────────────────────────────────────────────

    def set_image(self, path: Path | None) -> None:
        if path is None or not path.exists():
            self._pixmap_item.setPixmap(QPixmap())
            self._has_image = False
            self.scene().setSceneRect(QRectF(0, 0, 300, 300))
            self.viewport().update()
            return
        px = QPixmap(str(path))
        if px.isNull():
            self._pixmap_item.setPixmap(QPixmap())
            self._has_image = False
            return
        self._pixmap_item.setPixmap(px)
        self._has_image = True
        self.scene().setSceneRect(QRectF(px.rect()))
        self.fit_view()

    def set_background(self, mode: str) -> None:
        self._bg_mode = mode
        self._update_bg_brush()
        self.viewport().update()

    def fit_view(self) -> None:
        if not self._has_image:
            return
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self.zoom_changed.emit(self._current_zoom())

    def zoom_to(self, factor: float) -> None:
        factor = max(0.05, min(32.0, factor))
        self.setTransform(self._scale_transform(factor))
        self.zoom_changed.emit(factor)

    def zoom_in(self) -> None:
        self.zoom_to(self._current_zoom() * 1.25)

    def zoom_out(self) -> None:
        self.zoom_to(self._current_zoom() * 0.8)

    def image_size(self) -> tuple[int, int] | None:
        px = self._pixmap_item.pixmap()
        if px.isNull():
            return None
        return px.width(), px.height()

    # ── events ─────────────────────────────────────────────────────────────────

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_to(self._current_zoom() * 1.15)
        elif delta < 0:
            self.zoom_to(self._current_zoom() / 1.15)

    def drawBackground(self, painter: QPainter, rect) -> None:
        if self._bg_mode == "checker":
            # Fill full view with dark, then draw checker only inside the image bounds
            painter.fillRect(rect, self._BG_DARK)
            image_rect = self.scene().sceneRect()
            if not image_rect.isEmpty():
                t = _CHECKER_TILE_SIZE
                left = int(image_rect.left()) - (int(image_rect.left()) % t)
                top = int(image_rect.top()) - (int(image_rect.top()) % t)
                x = left
                while x < image_rect.right():
                    y = top
                    while y < image_rect.bottom():
                        colour = self._CHECKER_A if ((x // t + y // t) % 2 == 0) else self._CHECKER_B
                        cell = QRectF(x, y, t, t).intersected(image_rect)
                        if not cell.isEmpty():
                            painter.fillRect(cell, colour)
                        y += t
                    x += t
        else:
            painter.fillRect(rect, self._BG_DARK if self._bg_mode == "dark" else self._BG_LIGHT)

    # ── internals ──────────────────────────────────────────────────────────────

    def _current_zoom(self) -> float:
        return self.transform().m11()

    @staticmethod
    def _scale_transform(factor: float) -> QTransform:
        return QTransform.fromScale(factor, factor)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._has_image:
            self.fit_view()

    def _update_bg_brush(self) -> None:
        if self._bg_mode == "checker":
            self.setBackgroundBrush(Qt.BrushStyle.NoBrush)
        elif self._bg_mode == "light":
            self.setBackgroundBrush(self._BG_LIGHT)
        else:
            self.setBackgroundBrush(self._BG_DARK)


# ── debug thumbnail strip ───────────────────────────────────────────────────────
class DebugStrip(QScrollArea):
    """Horizontal scrollable row of debug-image thumbnails for the selected pipeline step.

    Clicking a thumbnail emits ``image_selected`` with the Path so the main
    canvas can load it.
    """

    image_selected = Signal(Path)

    _THUMB_SIZE = 64

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFixedHeight(self._THUMB_SIZE + 24)
        self.setWidgetResizable(True)

        self._container = QWidget()
        self._layout = QHBoxLayout(self._container)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self._layout.setSpacing(6)
        self._layout.addStretch()
        self.setWidget(self._container)
        self.setVisible(False)

    def populate(self, paths: list[Path]) -> None:
        # Clear old thumbnails
        while self._layout.count():
            item = self._layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not paths:
            self.setVisible(False)
            return

        for path in paths:
            btn = QPushButton()
            btn.setFixedSize(self._THUMB_SIZE, self._THUMB_SIZE)
            btn.setToolTip(path.name)
            px = QPixmap(str(path))
            if not px.isNull():
                px = px.scaled(
                    self._THUMB_SIZE - 4,
                    self._THUMB_SIZE - 4,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                btn.setIcon(QIcon(px))
                btn.setIconSize(px.size())
            btn.clicked.connect(lambda _checked, p=path: self.image_selected.emit(p))
            self._layout.addWidget(btn)

        self._layout.addStretch()
        self.setVisible(True)

    def clear(self) -> None:
        self.populate([])


# ── step row widget ────────────────────────────────────────────────────────────
class StepRow(QWidget):
    """One row in the pipeline panel: a checkbox (include in batch) and a Run button.

    The checkbox controls whether the step is included when the user clicks
    "Run Checked Steps".  The Run button immediately runs *only* this step on
    all loaded images, regardless of which checkboxes are ticked.

    Signals:
        run_requested (str): Emitted with the step ID when Run is clicked.
    """

    run_requested = Signal(str)  # step id

    def __init__(self, step_id: str, parent=None):
        super().__init__(parent)
        self.step_id = step_id
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)

        self.check = QCheckBox(STEP_LABEL[step_id])
        self.check.setChecked(True)
        layout.addWidget(self.check)
        layout.addStretch()

        btn = QPushButton("Run")
        btn.setFixedWidth(50)
        btn.setFixedHeight(24)
        btn.clicked.connect(lambda: self.run_requested.emit(step_id))
        layout.addWidget(btn)

    def is_checked(self) -> bool:
        return self.check.isChecked()


# ── main window ────────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    """Main application window.

    Layout (horizontal splitter):
      - Left  : image list (ImageListItem rows with thumbnail icons)
      - Centre: preview area with Original / Debug (align overlay) / Latest Output toggle
      - Right : pipeline panel (StepRow widgets, Run / Cancel / Submit buttons)

    Below the splitter: a progress bar and a scrollable log pane.

    Key state:
        _entries (list[ImageEntry]): All loaded images, one entry per file.
        _session_dir (Path): Throwaway temp directory for intermediate step
            outputs created at startup and deleted on window close.
        _worker (PipelineWorker | None): Currently running pipeline worker.
        _current_entry (ImageEntry | None): Image selected in the list.
        _preview_source (str): ``"original"`` or any step name from STEPS.
    """

    def __init__(self, auto_fetch: bool = True):
        super().__init__()
        self.setWindowTitle("Image Cropper")
        self.setMinimumSize(1100, 720)
        self.resize(1280, 800)

        # When False the queue is not fetched on first show — used by tests
        # to keep the GUI hermetic (no network).
        self._auto_fetch = auto_fetch
        self._entries: list[ImageEntry] = []
        self._session_dir = Path(tempfile.mkdtemp(prefix="imgcrop_"))
        self._worker: PipelineWorker | None = None
        self._submit_worker: SubmitWorker | None = None
        self._download_worker: DownloadWorker | None = None
        self._last_collection_url: str = ""  # last manually-entered collection URL
        self._queue_downloaded_count: int = 0
        self._last_download_was_queue: bool = False
        self._current_entry: ImageEntry | None = None
        self._preview_source: str = "original"  # "original" or a step name from STEPS
        self._canvas_bg_modes = ("dark", "light", "checker")
        self._canvas_bg_mode_idx = 0
        self._canvas: ImageCanvas  # assigned in _build_preview_area

        self._setup_ui()
        self._apply_dark_theme()

    # ── UI construction ────────────────────────────────────────────────────────

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Toolbar row
        root.addLayout(self._build_toolbar())

        # Queue filter row
        root.addLayout(self._build_queue_filters())

        # Main splitter: image list | preview | pipeline
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        splitter.addWidget(self._build_image_list())
        splitter.addWidget(self._build_preview_area())
        splitter.addWidget(self._build_pipeline_panel())

        splitter.setSizes([220, 620, 240])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)

        root.addWidget(splitter, 1)

        # Bottom: progress + log
        root.addLayout(self._build_bottom_bar())

    def _build_toolbar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)

        add_files_btn = QPushButton("+ Add Files")
        add_files_btn.clicked.connect(self._add_files)
        row.addWidget(add_files_btn)

        add_folder_btn = QPushButton("📁 Add Folder")
        add_folder_btn.clicked.connect(self._add_folder)
        row.addWidget(add_folder_btn)

        dl_btn = QPushButton("↓ Download from sortitoutsi")
        dl_btn.clicked.connect(self._show_download_dialog)
        row.addWidget(dl_btn)

        clear_btn = QPushButton("✕ Clear All")
        clear_btn.clicked.connect(self._clear_all)
        row.addWidget(clear_btn)

        row.addStretch()

        row.addWidget(QLabel("Output:"))
        self._output_edit = QLineEdit(str(DEFAULT_OUTPUT_DIR))
        self._output_edit.setMinimumWidth(260)
        row.addWidget(self._output_edit)

        browse_btn = QPushButton("…")
        browse_btn.setFixedWidth(30)
        browse_btn.clicked.connect(self._browse_output)
        row.addWidget(browse_btn)

        row.addSpacing(12)
        row.addWidget(QLabel("Cookie:"))
        self._cookie_edit = QLineEdit()
        self._cookie_edit.setPlaceholderText("sortitoutsi_session=<value> (paste from browser)")
        self._cookie_edit.setMinimumWidth(200)
        self._cookie_edit.setText(os.environ.get("SITSI_COOKIE", ""))
        row.addWidget(self._cookie_edit)

        return row

    def _build_queue_filters(self) -> QHBoxLayout:
        """Build the queue filter row: status, sort, submitter ID, and refresh button."""
        row = QHBoxLayout()
        row.setSpacing(6)

        row.addWidget(QLabel("Queue:"))

        self._status_combo = QComboBox()
        self._status_combo.addItem("Pending", "pending")
        self._status_combo.addItem("In Progress", "in_progress")
        self._status_combo.addItem("Completed", "completed")
        self._status_combo.addItem("Rejected", "rejected")
        self._status_combo.setToolTip("Filter by submission status")
        row.addWidget(self._status_combo)

        self._sort_combo = QComboBox()
        self._sort_combo.addItem("Newest first", "submitted_at-desc")
        self._sort_combo.addItem("Oldest first", "submitted_at-asc")
        self._sort_combo.setToolTip("Sort order")
        row.addWidget(self._sort_combo)

        row.addWidget(QLabel("By user:"))
        self._submitter_edit = QLineEdit()
        self._submitter_edit.setPlaceholderText("user ID (optional)")
        self._submitter_edit.setFixedWidth(110)
        self._submitter_edit.setToolTip("Filter by submitter user ID (leave blank for all)")
        row.addWidget(self._submitter_edit)

        refresh_btn = QPushButton("↻ Refresh Queue")
        refresh_btn.setToolTip("Fetch queue with current filters and download to output dir")
        refresh_btn.clicked.connect(self._auto_fetch_queue)
        row.addWidget(refresh_btn)

        self._fetch_more_btn = QPushButton("↓ 50 more")
        self._fetch_more_btn.setToolTip("Download the next 50 images from the queue")
        self._fetch_more_btn.clicked.connect(self._fetch_more_queue)
        self._fetch_more_btn.setEnabled(False)
        row.addWidget(self._fetch_more_btn)

        row.addStretch()
        return row

    def _build_image_list(self) -> QWidget:
        box = QGroupBox("Images")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(4, 8, 4, 4)

        self._image_list = QListWidget()
        self._image_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._image_list.currentItemChanged.connect(self._on_image_selected)
        self._image_list.setAcceptDrops(True)
        self._image_list.setIconSize(QSize(48, 48))
        layout.addWidget(self._image_list)

        # Type selector for the selected image
        type_row = QHBoxLayout()
        type_row.setContentsMargins(0, 2, 0, 0)
        type_row.addWidget(QLabel("Type:"))
        self._type_combo = QComboBox()
        for key in (IMG_TYPE_NON_TRANSPARENT, IMG_TYPE_TRANSPARENT, IMG_TYPE_FINAL):
            self._type_combo.addItem(IMG_TYPE_LABELS[key], key)
        self._type_combo.setEnabled(False)
        self._type_combo.setToolTip(
            "Transparent Source: skips align/crop/remove-BG steps.\n"
            "Final Cutout: skips all pipeline steps."
        )
        self._type_combo.currentIndexChanged.connect(self._on_type_changed)
        type_row.addWidget(self._type_combo, 1)
        layout.addLayout(type_row)

        self._image_count_label = QLabel("0 images")
        self._image_count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_count_label.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(self._image_count_label)

        # ── approve-for-upload controls ────────────────────────────────────────
        approve_row = QHBoxLayout()
        approve_row.setContentsMargins(0, 2, 0, 0)
        self._select_all_final_btn = QPushButton("✓ All Final")
        self._select_all_final_btn.setToolTip("Check all Final Cutout images")
        self._select_all_final_btn.clicked.connect(self._select_all_final)
        approve_row.addWidget(self._select_all_final_btn)
        self._clear_approved_btn = QPushButton("✕ Clear")
        self._clear_approved_btn.setToolTip("Uncheck all images")
        self._clear_approved_btn.clicked.connect(self._clear_approved)
        approve_row.addWidget(self._clear_approved_btn)
        self._approved_count_label = QLabel("0 approved")
        self._approved_count_label.setStyleSheet("color: #888; font-size: 11px;")
        approve_row.addWidget(self._approved_count_label, 1)
        layout.addLayout(approve_row)

        self._export_upload_btn = QPushButton("Export Upload Batches")
        self._export_upload_btn.setToolTip(
            "Copy approved Final images to upload_1/, upload_2/, … (50 per folder)"
        )
        self._export_upload_btn.clicked.connect(self._export_upload_batches)
        self._export_upload_btn.setEnabled(False)
        layout.addWidget(self._export_upload_btn)

        self._image_list.itemChanged.connect(self._on_item_check_changed)

        return box

    def _build_preview_area(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        # ── Row 1: step strip ──────────────────────────────────────────────────
        strip_row = QHBoxLayout()
        strip_row.setSpacing(2)

        self._step_btns: dict[str, QPushButton] = {}

        orig_btn = QPushButton("Original")
        orig_btn.setCheckable(True)
        orig_btn.setChecked(True)
        orig_btn.setFixedHeight(24)
        orig_btn.clicked.connect(lambda: self._set_preview_source("original"))
        strip_row.addWidget(orig_btn)
        self._step_btns["original"] = orig_btn

        for step in STEPS:
            short = STEP_SHORT[step]
            btn = QPushButton(f"○ {short}")
            btn.setCheckable(True)
            btn.setChecked(False)
            btn.setEnabled(False)
            btn.setFixedHeight(24)
            btn.clicked.connect(lambda checked, s=step: self._set_preview_source(s))
            strip_row.addWidget(btn)
            self._step_btns[step] = btn

        strip_row.addStretch()
        layout.addLayout(strip_row)

        # ── Row 2: background + zoom controls ─────────────────────────────────
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(4)

        self._bg_btn = QPushButton("BG: Dark")
        self._bg_btn.setFixedHeight(24)
        self._bg_btn.setFixedWidth(80)
        self._bg_btn.setToolTip("Cycle background: Dark → Light → Checker")
        self._bg_btn.clicked.connect(self._cycle_background)
        ctrl_row.addWidget(self._bg_btn)

        ctrl_row.addSpacing(6)

        zoom_out_btn = QPushButton("−")
        zoom_out_btn.setFixedSize(26, 24)
        zoom_out_btn.setToolTip("Zoom out")
        zoom_out_btn.clicked.connect(lambda: self._canvas.zoom_out())
        ctrl_row.addWidget(zoom_out_btn)

        zoom_in_btn = QPushButton("+")
        zoom_in_btn.setFixedSize(26, 24)
        zoom_in_btn.setToolTip("Zoom in")
        zoom_in_btn.clicked.connect(lambda: self._canvas.zoom_in())
        ctrl_row.addWidget(zoom_in_btn)

        fit_btn = QPushButton("Fit")
        fit_btn.setFixedSize(36, 24)
        fit_btn.setToolTip("Fit image to window")
        fit_btn.clicked.connect(lambda: self._canvas.fit_view())
        ctrl_row.addWidget(fit_btn)

        one_to_one_btn = QPushButton("1:1")
        one_to_one_btn.setFixedSize(36, 24)
        one_to_one_btn.setToolTip("View at 100% (actual pixels)")
        one_to_one_btn.clicked.connect(lambda: self._canvas.zoom_to(1.0))
        ctrl_row.addWidget(one_to_one_btn)

        self._zoom_label = QLabel("100%")
        self._zoom_label.setFixedWidth(46)
        self._zoom_label.setStyleSheet("color: #888; font-size: 11px;")
        ctrl_row.addWidget(self._zoom_label)

        ctrl_row.addStretch()

        self._preview_name_label = QLabel("")
        self._preview_name_label.setStyleSheet("color: #888; font-size: 11px;")
        ctrl_row.addWidget(self._preview_name_label)

        layout.addLayout(ctrl_row)

        # ── Canvas ─────────────────────────────────────────────────────────────
        self._canvas = ImageCanvas()
        self._canvas.zoom_changed.connect(self._on_zoom_changed)
        layout.addWidget(self._canvas, 1)

        # ── Row 3: debug thumbnail strip ───────────────────────────────────────
        self._debug_strip = DebugStrip()
        self._debug_strip.image_selected.connect(self._canvas.set_image)
        layout.addWidget(self._debug_strip)

        return container

    def _build_pipeline_panel(self) -> QWidget:
        box = QGroupBox("Pipeline")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(6, 8, 6, 6)
        layout.setSpacing(4)

        self._step_rows: dict[str, StepRow] = {}
        for step in STEPS:
            row = StepRow(step)
            row.run_requested.connect(self._run_single_step)
            layout.addWidget(row)
            self._step_rows[step] = row

            if step == "align":
                indent = QHBoxLayout()
                indent.setContentsMargins(20, 0, 0, 0)
                self._debug_check = QCheckBox("Show debug overlay")
                self._debug_check.setChecked(True)
                indent.addWidget(self._debug_check)
                layout.addLayout(indent)

            if step == "crop_portrait":
                indent = QHBoxLayout()
                indent.setContentsMargins(20, 0, 0, 4)
                indent.addWidget(QLabel("Chin pixels:"))
                self._chin_spin = QSpinBox()
                self._chin_spin.setRange(0, 100)
                self._chin_spin.setValue(10)
                self._chin_spin.setFixedWidth(60)
                self._chin_spin.setToolTip("Output pixels (at 250×250) included below the chin")
                indent.addWidget(self._chin_spin)
                indent.addStretch()
                layout.addLayout(indent)

            if step == "center":
                indent = QHBoxLayout()
                indent.setContentsMargins(20, 0, 0, 4)
                indent.addWidget(QLabel("Canvas:"))
                self._canvas_size_combo = QComboBox()
                self._canvas_size_combo.addItem("Auto (180 or 250)", "auto")
                self._canvas_size_combo.addItem("Always 250×250", "250")
                self._canvas_size_combo.addItem("Always 180×180", "180")
                self._canvas_size_combo.setToolTip(
                    "Auto: uses 180×180 when the face content fits there, 250×250 otherwise"
                )
                indent.addWidget(self._canvas_size_combo)
                indent.addStretch()
                layout.addLayout(indent)

        layout.addSpacing(8)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #444;")
        layout.addWidget(sep)

        layout.addSpacing(4)

        run_selected_btn = QPushButton("Run Checked Steps\n(selected image)")
        run_selected_btn.clicked.connect(self._run_checked_steps_selected)
        layout.addWidget(run_selected_btn)

        run_all_btn = QPushButton("Run Checked Steps\n(all images)")
        run_all_btn.clicked.connect(self._run_checked_steps_all)
        layout.addWidget(run_all_btn)

        layout.addSpacing(4)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._cancel_worker)
        layout.addWidget(self._cancel_btn)

        layout.addSpacing(8)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("color: #444;")
        layout.addWidget(sep2)

        layout.addSpacing(4)

        self._submit_btn = QPushButton("Submit to sortitoutsi")
        self._submit_btn.setEnabled(False)
        self._submit_btn.setToolTip(
            "Post the finished cutout back to sortitoutsi.net.\n"
            "Requires: center step done + sidecar metadata + session cookie."
        )
        self._submit_btn.clicked.connect(self._submit_current)
        layout.addWidget(self._submit_btn)

        layout.addStretch()

        # Status per-step for selected image
        layout.addWidget(QLabel("Selected image step status:"))
        self._step_status_labels: dict[str, QLabel] = {}
        for step in STEPS:
            lbl = QLabel(f"  {STEP_LABEL[step]}: —")
            lbl.setStyleSheet("font-size: 11px; color: #888;")
            layout.addWidget(lbl)
            self._step_status_labels[step] = lbl

        return box

    def _build_bottom_bar(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.setSpacing(3)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        self._progress.setFixedHeight(14)
        layout.addWidget(self._progress)

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumHeight(160)
        self._log.setFont(QFont("Menlo", 11))
        self._log.setStyleSheet("background: #111; color: #ccc; border-radius: 4px;")
        layout.addWidget(self._log)

        return layout

    # ── dark theme ─────────────────────────────────────────────────────────────

    def _apply_dark_theme(self):
        palette = QPalette()
        bg = QColor("#1e1e1e")
        surface = QColor("#252525")
        text = QColor("#e0e0e0")
        accent = QColor("#4a9fd4")

        palette.setColor(QPalette.ColorRole.Window, bg)
        palette.setColor(QPalette.ColorRole.WindowText, text)
        palette.setColor(QPalette.ColorRole.Base, surface)
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#2a2a2a"))
        palette.setColor(QPalette.ColorRole.Text, text)
        palette.setColor(QPalette.ColorRole.Button, QColor("#303030"))
        palette.setColor(QPalette.ColorRole.ButtonText, text)
        palette.setColor(QPalette.ColorRole.Highlight, accent)
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#fff"))
        palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#666"))
        QApplication.instance().setPalette(palette)

        self.setStyleSheet("""
            QMainWindow { background: #1e1e1e; }
            QGroupBox {
                border: 1px solid #3a3a3a;
                border-radius: 6px;
                margin-top: 6px;
                font-weight: bold;
                color: #bbb;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
            QPushButton {
                background: #303030;
                border: 1px solid #444;
                border-radius: 4px;
                padding: 5px 10px;
                color: #e0e0e0;
            }
            QPushButton:hover { background: #3a3a3a; border-color: #555; }
            QPushButton:pressed { background: #252525; }
            QPushButton:checked { background: #1a4060; border-color: #4a9fd4; color: #7ec8f0; }
            QPushButton:disabled { color: #555; }
            QListWidget {
                background: #1a1a1a;
                border: 1px solid #333;
                border-radius: 4px;
                color: #ccc;
                font-size: 11px;
            }
            QListWidget::item { padding: 4px; border-bottom: 1px solid #2a2a2a; }
            QListWidget::item:selected { background: #1a4060; color: #eee; }
            QListWidget::item:hover { background: #2a2a2a; }
            QTextEdit {
                background: #111;
                border: 1px solid #333;
                border-radius: 4px;
                color: #ccc;
            }
            QLineEdit {
                background: #252525;
                border: 1px solid #444;
                border-radius: 4px;
                padding: 3px 6px;
                color: #e0e0e0;
            }
            QSpinBox {
                background: #252525;
                border: 1px solid #444;
                border-radius: 4px;
                padding: 2px 4px;
                color: #e0e0e0;
            }
            QCheckBox { color: #ccc; }
            QLabel { color: #ccc; }
            QProgressBar {
                background: #252525;
                border: 1px solid #333;
                border-radius: 3px;
                text-align: center;
                color: #ccc;
            }
            QProgressBar::chunk { background: #4a9fd4; border-radius: 3px; }
            QSplitter::handle { background: #333; }
        """)

    # ── file management ────────────────────────────────────────────────────────

    def _add_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Images",
            str(Path.home()),
            "Images (*.jpg *.jpeg *.png *.webp *.bmp *.tiff *.tif)",
        )
        for f in files:
            self._add_entry(Path(f))
        self._refresh_list()

    def _add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder", str(Path.home()))
        if not folder:
            return
        d = Path(folder)
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in SUPPORTED_EXTS:
                self._add_entry(p)
        self._refresh_list()

    def _browse_output(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Output Folder", self._output_edit.text()
        )
        if folder:
            self._output_edit.setText(folder)

    def _add_entry(self, path: Path):
        # Avoid duplicates
        if any(e.original == path for e in self._entries):
            return
        self._entries.append(ImageEntry(path))

    def _clear_all(self):
        self._entries.clear()
        self._image_list.clear()
        self._current_entry = None
        self._canvas.set_image(None)
        self._image_count_label.setText("0 images")
        self._preview_name_label.setText("")
        self._type_combo.setEnabled(False)
        self._update_approved_ui()

    def _refresh_list(self):
        self._image_list.blockSignals(True)
        self._image_list.clear()
        for entry in self._entries:
            item = ImageListItem(entry)
            # Thumbnail
            px = QPixmap(str(entry.original))
            if not px.isNull():
                item.setIcon(
                    QIcon(
                        px.scaled(
                            48,
                            48,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                    )
                )
            self._image_list.addItem(item)
        self._image_list.blockSignals(False)
        self._image_count_label.setText(f"{len(self._entries)} image(s)")
        self._update_approved_ui()
        if self._entries and not self._current_entry:
            self._image_list.setCurrentRow(0)

    def _refresh_item(self, entry: ImageEntry):
        self._image_list.blockSignals(True)
        for i in range(self._image_list.count()):
            item = self._image_list.item(i)
            if isinstance(item, ImageListItem) and item.entry is entry:
                item._update()
                break
        self._image_list.blockSignals(False)
        self._update_approved_ui()

    # ── preview ────────────────────────────────────────────────────────────────

    def _on_image_selected(self, current: QListWidgetItem, _prev):
        if not isinstance(current, ImageListItem):
            self._current_entry = None
            self._update_step_strip(None)
            self._type_combo.setEnabled(False)
            return
        self._current_entry = current.entry
        self._update_step_strip(current.entry)
        self._update_preview()
        self._refresh_debug_strip()
        self._update_step_statuses()
        self._refresh_submit_btn()
        # Sync type combo without triggering _on_type_changed
        self._type_combo.blockSignals(True)
        idx = self._type_combo.findData(current.entry.image_type)
        if idx >= 0:
            self._type_combo.setCurrentIndex(idx)
        self._type_combo.setEnabled(True)
        self._type_combo.blockSignals(False)

    def _on_type_changed(self, _index: int) -> None:
        if self._current_entry is None:
            return
        new_type = self._type_combo.currentData()
        self._current_entry.image_type = new_type
        # Reset only pending/skipped statuses — don't overwrite already-run steps
        for step in STEPS:
            if self._current_entry.statuses[step] in (STATUS_PENDING, STATUS_SKIPPED):
                should_skip = new_type == IMG_TYPE_FINAL or (
                    new_type == IMG_TYPE_TRANSPARENT and step in TRANSPARENT_SKIP_STEPS
                )
                self._current_entry.statuses[step] = STATUS_SKIPPED if should_skip else STATUS_PENDING
        self._refresh_item(self._current_entry)
        self._update_step_strip(self._current_entry)
        self._update_step_statuses()

    def _set_preview_source(self, source: str) -> None:
        self._preview_source = source
        for key, btn in self._step_btns.items():
            btn.setChecked(key == source)
        self._update_preview()
        self._refresh_debug_strip()

    def _refresh_debug_strip(self) -> None:
        entry = self._current_entry
        if entry is None or self._preview_source == "original":
            self._debug_strip.clear()
            return
        debug_files = entry.debug_images.get(self._preview_source, [])
        self._debug_strip.populate(debug_files)

    def _cycle_background(self) -> None:
        self._canvas_bg_mode_idx = (self._canvas_bg_mode_idx + 1) % len(self._canvas_bg_modes)
        mode = self._canvas_bg_modes[self._canvas_bg_mode_idx]
        self._canvas.set_background(mode)
        labels = {"dark": "BG: Dark", "light": "BG: Light", "checker": "BG: Checker"}
        self._bg_btn.setText(labels[mode])

    def _on_zoom_changed(self, factor: float) -> None:
        self._zoom_label.setText(f"{int(factor * 100)}%")

    def _update_step_strip(self, entry: ImageEntry | None) -> None:
        for step, btn in self._step_btns.items():
            if step == "original":
                btn.setEnabled(True)
                continue
            has_output = entry is not None and step in entry.outputs
            btn.setEnabled(has_output)
            if entry is not None:
                s = entry.statuses.get(step, STATUS_PENDING)
                icon = STATUS_ICON[s]
                color = STATUS_COLOR[s]
                short = STEP_SHORT[step]
                btn.setText(f"{icon} {short}")
                btn.setStyleSheet(
                    f"QPushButton {{ color: {color}; }}"
                    "QPushButton:checked { color: #7ec8f0; }"
                    "QPushButton:disabled { color: #555; }"
                )
            else:
                btn.setText(f"○ {STEP_SHORT[step]}")
                btn.setStyleSheet("")

    def _update_preview(self) -> None:
        entry = self._current_entry
        if entry is None:
            self._canvas.set_image(None)
            self._preview_name_label.setText("")
            return

        if self._preview_source == "original":
            path: Path | None = entry.original
        else:
            path = entry.outputs.get(self._preview_source) or entry.original

        self._canvas.set_image(path)
        if path is not None:
            size = self._canvas.image_size()
            dim = f"  {size[0]}×{size[1]}" if size else ""
            self._preview_name_label.setText(f"{path.name}{dim}")
        else:
            self._preview_name_label.setText("")

    def _update_step_statuses(self):
        entry = self._current_entry
        if entry is None:
            for lbl in self._step_status_labels.values():
                lbl.setText("  —")
                lbl.setStyleSheet("font-size: 11px; color: #888;")
            return
        for step, lbl in self._step_status_labels.items():
            s = entry.statuses.get(step, STATUS_PENDING)
            icon = STATUS_ICON[s]
            color = STATUS_COLOR[s]
            lbl.setText(f"  {STEP_LABEL[step]}: {icon}")
            lbl.setStyleSheet(f"font-size: 11px; color: {color};")

    # ── pipeline running ───────────────────────────────────────────────────────

    def _checked_steps(self) -> list[str]:
        return [s for s in STEPS if self._step_rows[s].is_checked()]

    def _run_single_step(self, step: str):
        """Run one specific step on all loaded images."""
        if not self._entries:
            self._log_msg("No images loaded.")
            return
        self._start_worker(self._entries, [step])

    def _run_checked_steps_selected(self):
        """Run all checked pipeline steps on the currently selected image only."""
        if not self._current_entry:
            self._log_msg("No image selected.")
            return
        steps = self._checked_steps()
        if not steps:
            self._log_msg("No steps selected.")
            return
        self._start_worker([self._current_entry], steps)

    def _run_checked_steps_all(self):
        """Run all checked pipeline steps on every loaded image in batch."""
        if not self._entries:
            self._log_msg("No images loaded.")
            return
        steps = self._checked_steps()
        if not steps:
            self._log_msg("No steps selected.")
            return
        self._start_worker(self._entries, steps)

    def _start_worker(self, entries: list[ImageEntry], steps: list[str]):
        """Instantiate and start a PipelineWorker for the given entries and steps."""
        if self._worker and self._worker.isRunning():
            self._log_msg("Already running — cancel first.")
            return

        chin = self._chin_spin.value()
        debug = self._debug_check.isChecked()
        canvas_size = self._canvas_size_combo.currentData()

        self._worker = PipelineWorker(
            entries=entries,
            steps_to_run=steps,
            session_dir=self._session_dir,
            chin_pixels=chin,
            show_debug=debug,
            canvas_size=canvas_size,
        )
        self._worker.log.connect(self._log_msg)
        self._worker.progress.connect(self._on_progress)
        self._worker.image_step_done.connect(self._on_step_done)
        self._worker.finished_all.connect(self._on_worker_finished)

        total = len(entries) * len(steps)
        self._progress.setVisible(True)
        self._progress.setRange(0, total)
        self._progress.setValue(0)
        self._cancel_btn.setEnabled(True)

        self._worker.start()

    def _cancel_worker(self):
        if self._worker:
            self._worker.cancel()
            self._log_msg("Cancelling…")

    def _on_progress(self, done: int, total: int):
        self._progress.setValue(done)

    def _on_step_done(self, image_name: str, step: str, status: str):
        """Refresh the list item and (if selected) the preview when a step completes."""
        entry = next((e for e in self._entries if e.name == image_name), None)
        if entry:
            self._refresh_item(entry)
            if entry is self._current_entry:
                self._update_step_strip(entry)
                self._update_step_statuses()
                self._refresh_submit_btn()
                if status == STATUS_DONE and self._preview_source == step:
                    self._update_preview()
                    self._refresh_debug_strip()

    def _on_worker_finished(self):
        """Handle pipeline completion: hide progress bar and copy final outputs to the output dir."""
        self._progress.setVisible(False)
        self._cancel_btn.setEnabled(False)
        self._log_msg("── Done ──────────────────────────────────")
        self._refresh_submit_btn()
        self._update_preview()

        # Copy final outputs to output_dir/final/
        out_dir = Path(self._output_edit.text())
        final_dir = out_dir / "final"
        copied = 0
        for entry in self._entries:
            src = entry.outputs.get("center") or entry.outputs.get("deglow")
            if src and src.exists():
                final_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, final_dir / src.name)
                # Mark entry as final cutout now that it's been processed
                entry.image_type = IMG_TYPE_FINAL
                self._refresh_item(entry)
                copied += 1
        if copied:
            self._log_msg(f"Copied {copied} final image(s) to {final_dir}")
            # Sync type combo if the selected entry's type changed
            if self._current_entry is not None:
                self._type_combo.blockSignals(True)
                idx = self._type_combo.findData(self._current_entry.image_type)
                if idx >= 0:
                    self._type_combo.setCurrentIndex(idx)
                self._type_combo.blockSignals(False)

    # ── approve-for-upload ────────────────────────────────────────────────────

    def _on_item_check_changed(self, item: QListWidgetItem):
        if not isinstance(item, ImageListItem):
            return
        item.entry.approved = item.checkState() == Qt.CheckState.Checked
        self._update_approved_ui()

    def _update_approved_ui(self):
        approved = sum(1 for e in self._entries if e.approved)
        final = sum(1 for e in self._entries if e.image_type == IMG_TYPE_FINAL)
        self._approved_count_label.setText(f"{approved} of {final} final approved")
        self._export_upload_btn.setEnabled(approved > 0)

    def _select_all_final(self):
        self._image_list.blockSignals(True)
        for i in range(self._image_list.count()):
            item = self._image_list.item(i)
            if isinstance(item, ImageListItem) and item.entry.image_type == IMG_TYPE_FINAL:
                item.entry.approved = True
                item.setCheckState(Qt.CheckState.Checked)
        self._image_list.blockSignals(False)
        self._update_approved_ui()

    def _clear_approved(self):
        self._image_list.blockSignals(True)
        for i in range(self._image_list.count()):
            item = self._image_list.item(i)
            if isinstance(item, ImageListItem):
                item.entry.approved = False
                if item.entry.image_type == IMG_TYPE_FINAL:
                    item.setCheckState(Qt.CheckState.Unchecked)
        self._image_list.blockSignals(False)
        self._update_approved_ui()

    def _export_upload_batches(self):
        from PIL import Image as PilImage  # noqa: PLC0415

        approved = [e for e in self._entries if e.approved]
        if not approved:
            return

        out_dir = Path(self._output_edit.text())
        valid: list[tuple[ImageEntry, Path]] = []
        skipped: list[tuple[str, str]] = []

        for entry in approved:
            src = entry.outputs.get("center") or entry.outputs.get("deglow") or entry.original
            if not src.exists():
                skipped.append((entry.name, "file not found"))
                continue
            if src.suffix.lower() != ".png":
                skipped.append((entry.name, f"not PNG ({src.suffix})"))
                continue
            try:
                with PilImage.open(src) as img:
                    if img.mode != "RGBA":
                        skipped.append((entry.name, f"no transparency (mode={img.mode})"))
                        continue
                    if img.size not in ((180, 180), (250, 250)):
                        skipped.append((entry.name, f"wrong size {img.size}"))
                        continue
            except Exception as e:
                skipped.append((entry.name, str(e)))
                continue
            valid.append((entry, src))

        self._log_msg("\n── Export Upload Batches ──────────────────")
        for name, reason in skipped:
            self._log_msg(f"  skip {name}: {reason}")

        if not valid:
            self._log_msg("  No valid images to export.")
            return

        BATCH = 50
        batch_count = 0
        for batch_idx, start in enumerate(range(0, len(valid), BATCH), 1):
            batch = valid[start : start + BATCH]
            batch_dir = out_dir / f"upload_{batch_idx}"
            batch_dir.mkdir(parents=True, exist_ok=True)
            for _entry, src in batch:
                shutil.copy2(src, batch_dir / src.name)
            self._log_msg(f"  Batch {batch_idx}: {len(batch)} image(s) → {batch_dir}")
            batch_count = batch_idx

        self._log_msg(
            f"  Done — {len(valid)} image(s) exported in {batch_count} batch(es)."
        )

    # ── sortitoutsi download ───────────────────────────────────────────────────

    def showEvent(self, event):
        """Auto-fetch the queue on first show if no images are already loaded."""
        super().showEvent(event)
        if self._auto_fetch and not self._entries and not self._download_worker:
            self._auto_fetch_queue()

    def _build_queue_url(self) -> str:
        """Build the queue URL from the current filter widget values."""
        status = self._status_combo.currentData()
        sort = self._sort_combo.currentData()
        by_id = self._submitter_edit.text().strip()
        url = (
            "https://sortitoutsi.net/graphics/submissions/1/queue"
            f"?type=source&status={status}&sort={sort}&submit=1"
        )
        if by_id:
            url += f"&submitted_by_id={by_id}"
        return url

    def _auto_fetch_queue(self):
        """Fetch the queue with current filter settings and download to the output dir."""
        if self._download_worker and self._download_worker.isRunning():
            self._log_msg("Download already in progress.")
            return
        self._queue_downloaded_count = 0
        self._fetch_more_btn.setEnabled(False)
        out_dir = Path(self._output_edit.text())
        cookie_str = self._cookie_edit.text().strip()
        queue_url = self._build_queue_url()
        self._log_msg("\n── Fetching queue ──────────────────")
        self._log_msg(f"  {queue_url}")
        self._last_download_was_queue = True
        self._download_worker = DownloadWorker(queue_url, out_dir, cookie_str=cookie_str)
        self._download_worker.log.connect(self._log_msg)
        self._download_worker.progress.connect(self._on_progress)
        self._download_worker.finished.connect(self._on_download_finished)
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._download_worker.start()

    def _fetch_more_queue(self):
        """Fetch the next 50 queue images, skipping those already downloaded."""
        if self._download_worker and self._download_worker.isRunning():
            self._log_msg("Download already in progress.")
            return
        out_dir = Path(self._output_edit.text())
        cookie_str = self._cookie_edit.text().strip()
        queue_url = self._build_queue_url()
        skip = self._queue_downloaded_count
        self._log_msg(f"\n── Fetching next 50 (skip {skip}) ──────────────────")
        self._log_msg(f"  {queue_url}")
        self._last_download_was_queue = True
        self._fetch_more_btn.setEnabled(False)
        self._download_worker = DownloadWorker(queue_url, out_dir, cookie_str=cookie_str, skip=skip)
        self._download_worker.log.connect(self._log_msg)
        self._download_worker.progress.connect(self._on_progress)
        self._download_worker.finished.connect(self._on_download_finished)
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._download_worker.start()

    def _show_download_dialog(self):
        """Open a dialog to download from a specific collection URL."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Download from sortitoutsi Collection")
        dlg.setMinimumWidth(520)
        layout = QVBoxLayout(dlg)

        layout.addWidget(QLabel("Collection URL:"))
        url_edit = QLineEdit(self._last_collection_url)
        url_edit.setPlaceholderText(
            "https://sortitoutsi.net/graphics/submissions/collection/…"
        )
        layout.addWidget(url_edit)

        layout.addWidget(QLabel("Download to:"))
        out_row = QHBoxLayout()
        out_edit = QLineEdit(self._output_edit.text())
        out_row.addWidget(out_edit)
        browse_btn = QPushButton("…")
        browse_btn.setFixedWidth(30)

        def _browse():
            d = QFileDialog.getExistingDirectory(dlg, "Select Download Folder", out_edit.text())
            if d:
                out_edit.setText(d)

        browse_btn.clicked.connect(_browse)
        out_row.addWidget(browse_btn)
        layout.addLayout(out_row)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.button(QDialogButtonBox.StandardButton.Ok).setText("Download")
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        layout.addWidget(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        collection_url = url_edit.text().strip()
        out_dir = Path(out_edit.text().strip())
        if not collection_url:
            self._log_msg("Download: no collection URL entered.")
            return

        self._last_collection_url = collection_url
        self._log_msg("\n── Downloading collection ──────────────────")
        self._log_msg(f"  {collection_url}")

        self._last_download_was_queue = False
        cookie_str = self._cookie_edit.text().strip()
        self._download_worker = DownloadWorker(collection_url, out_dir, cookie_str=cookie_str)
        self._download_worker.log.connect(self._log_msg)
        self._download_worker.progress.connect(self._on_progress)
        self._download_worker.finished.connect(self._on_download_finished)

        self._progress.setVisible(True)
        self._progress.setRange(0, 0)  # indeterminate until we know the count
        self._download_worker.start()

    def _on_download_finished(self, count: int, out_dir_str: str):
        self._progress.setVisible(False)
        if count > 0:
            self._log_msg(f"  Downloaded {count} image(s) to {out_dir_str}")
            out_dir = Path(out_dir_str)
            for p in sorted(out_dir.iterdir()):
                if p.suffix.lower() in SUPPORTED_EXTS:
                    self._add_entry(p)
            self._refresh_list()
            self._log_msg(f"  Loaded {count} image(s) into the image list.")
            if self._last_download_was_queue:
                self._queue_downloaded_count += count
                self._fetch_more_btn.setEnabled(True)
        else:
            self._log_msg("  No images downloaded.")

    # ── sortitoutsi submit ─────────────────────────────────────────────────────

    def _refresh_submit_btn(self):
        """Enable the submit button when all conditions are met."""
        entry = self._current_entry
        if entry is None:
            self._submit_btn.setEnabled(False)
            return
        center_done = entry.statuses.get("center") == STATUS_DONE
        has_output = bool(entry.outputs.get("center") or entry.outputs.get("deglow"))
        has_meta = load_metadata(entry.original) is not None
        has_cookie = bool(self._cookie_edit.text().strip())
        self._submit_btn.setEnabled(center_done and has_output and has_meta and has_cookie)

    def _submit_current(self):
        """Validate prerequisites and start a SubmitWorker for the current image.

        Requires: center step done, a valid output file, a ``.sitsi.json``
        sidecar, and a non-empty session cookie.
        """
        entry = self._current_entry
        if entry is None:
            return
        image_path = entry.outputs.get("center") or entry.outputs.get("deglow")
        if image_path is None or not image_path.exists():
            self._log_msg("Submit: no output image found.")
            return
        meta = load_metadata(entry.original)
        if meta is None:
            self._log_msg("Submit: no sortitoutsi metadata (.sitsi.json) found for this image.")
            return
        cookie_str = self._cookie_edit.text().strip()
        if not cookie_str:
            self._log_msg("Submit: enter your session cookie in the Cookie field first.")
            return
        try:
            validate_cookie_string(cookie_str)
        except ValidationError as e:
            self._log_msg(f"Submit: invalid cookie — {e}")
            return

        submission_id = meta["submission_id"]
        self._log_msg(
            f"\n── Submitting to sortitoutsi (submission {submission_id}) ──"
        )
        self._submit_btn.setEnabled(False)

        self._submit_worker = SubmitWorker(image_path, submission_id, cookie_str)
        self._submit_worker.log.connect(self._log_msg)
        self._submit_worker.finished.connect(self._on_submit_finished)
        self._submit_worker.start()

    def _on_submit_finished(self, ok: bool, message: str):
        if ok:
            self._log_msg(f"  ✓ {message}")
        else:
            self._log_msg(f"  ✗ {message}")
        self._refresh_submit_btn()

    # ── logging ────────────────────────────────────────────────────────────────

    def _log_msg(self, msg: str):
        self._log.append(msg)
        sb = self._log.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ── cleanup ────────────────────────────────────────────────────────────────

    def closeEvent(self, event):
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
        with contextlib.suppress(Exception):
            shutil.rmtree(self._session_dir, ignore_errors=True)
        super().closeEvent(event)


# ── entry point ────────────────────────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Image Cropper")
    app.setOrganizationName("imagecropper")

    win = MainWindow()
    win.show()

    # If paths passed as CLI args, load them
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            for f in sorted(p.iterdir()):
                if f.suffix.lower() in SUPPORTED_EXTS:
                    win._add_entry(f)
            win._refresh_list()
        elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            win._add_entry(p)
            win._refresh_list()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
