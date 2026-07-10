#!/usr/bin/env python3
"""Reusable GUI widgets (image list item, canvas, debug strip, step row).

Extracted from gui.py.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap, QTransform, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QWidget,
)

from image_cropper.gui_common import (
    IMG_TYPE_BADGE,
    IMG_TYPE_FINAL,
    IMG_TYPE_LABELS,
    STATUS_ICON,
    STATUS_PENDING,
    STEP_LABEL,
    STEPS,
    ImageEntry,
)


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

