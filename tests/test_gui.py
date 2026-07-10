"""GUI tests for ImageCanvas and MainWindow.

Uses pytest-qt (qtbot fixture) so QApplication is managed automatically.
Images are generated with QImage to avoid PIL as a test dependency.
"""

from pathlib import Path

import pytest

pytest.importorskip("PySide6", reason="GUI tests need PySide6 (not installed in light CI env)")
pytest.importorskip("pytestqt", reason="GUI tests need pytest-qt")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from image_cropper.gui import ImageCanvas, MainWindow  # noqa: E402


def _make_window(qtbot) -> MainWindow:
    """Hermetic MainWindow: auto_fetch=False so tests never touch the network."""
    mw = MainWindow(auto_fetch=False)
    qtbot.addWidget(mw)
    return mw


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_png(path: Path, width: int = 100, height: int = 100) -> Path:
    """Write a solid red PNG and return the path."""
    img = QImage(width, height, QImage.Format.Format_RGB32)
    img.fill(Qt.GlobalColor.red)
    assert img.save(str(path)), f"Failed to save test image to {path}"
    return path


# ---------------------------------------------------------------------------
# ImageCanvas unit tests
# ---------------------------------------------------------------------------


def test_canvas_set_image_loads_pixmap(qtbot, tmp_path):
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 400)
    canvas.show()
    qtbot.waitExposed(canvas)

    path = _make_png(tmp_path / "img.png", 200, 150)
    canvas.set_image(path)

    assert canvas._has_image
    assert not canvas._pixmap_item.pixmap().isNull()
    assert canvas.image_size() == (200, 150)


def test_canvas_set_image_none_clears(qtbot):
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.show()
    qtbot.waitExposed(canvas)

    canvas.set_image(None)

    assert not canvas._has_image
    assert canvas._pixmap_item.pixmap().isNull()


def test_canvas_set_image_missing_file_clears(qtbot, tmp_path):
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.show()
    qtbot.waitExposed(canvas)

    canvas.set_image(tmp_path / "does_not_exist.png")

    assert not canvas._has_image
    assert canvas._pixmap_item.pixmap().isNull()


def test_canvas_fit_view_applies_transform(qtbot, tmp_path):
    """fitInView must produce zoom < 1 for a large image in a small viewport."""
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 400)
    canvas.show()
    qtbot.waitExposed(canvas)

    path = _make_png(tmp_path / "large.png", 1000, 1000)
    canvas.set_image(path)
    QApplication.processEvents()

    zoom = canvas._current_zoom()
    assert zoom < 1.0, (
        f"Expected zoom < 1.0 for 1000×1000 image in 400×400 canvas, got {zoom:.4f}. "
        "fitInView likely ran before the viewport had a real size."
    )


def test_canvas_zoom_in_out(qtbot, tmp_path):
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 400)
    canvas.show()
    qtbot.waitExposed(canvas)

    path = _make_png(tmp_path / "img.png")
    canvas.set_image(path)

    canvas.zoom_to(1.0)
    assert abs(canvas._current_zoom() - 1.0) < 0.01

    canvas.zoom_in()
    assert canvas._current_zoom() > 1.0

    canvas.zoom_to(1.0)
    canvas.zoom_out()
    assert canvas._current_zoom() < 1.0


def test_canvas_zoom_clamped(qtbot, tmp_path):
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.show()
    qtbot.waitExposed(canvas)

    path = _make_png(tmp_path / "img.png")
    canvas.set_image(path)

    canvas.zoom_to(0.0)  # below minimum
    assert canvas._current_zoom() >= 0.05

    canvas.zoom_to(999.0)  # above maximum
    assert canvas._current_zoom() <= 32.0


def test_canvas_set_background_modes(qtbot):
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.show()
    qtbot.waitExposed(canvas)

    for mode in ("checker", "light", "dark"):
        canvas.set_background(mode)
        assert canvas._bg_mode == mode


# ---------------------------------------------------------------------------
# MainWindow integration tests
# ---------------------------------------------------------------------------


def test_mainwindow_loads_and_shows(qtbot):
    mw = _make_window(qtbot)
    mw.show()
    qtbot.waitExposed(mw)

    assert mw.isVisible()
    assert mw._canvas is not None


def test_mainwindow_add_entry_shows_in_preview(qtbot, tmp_path):
    """After adding an image and refreshing the list the canvas must display it."""
    mw = _make_window(qtbot)
    mw.show()
    qtbot.waitExposed(mw)

    path = _make_png(tmp_path / "portrait.png", 250, 250)
    mw._add_entry(path)
    mw._refresh_list()
    QApplication.processEvents()

    assert mw._current_entry is not None
    assert mw._current_entry.original == path
    assert mw._canvas._has_image, (
        "Canvas has no image after loading a file. "
        "Likely fitInView ran before the viewport had a real size — add resizeEvent."
    )


def test_mainwindow_preview_source_switches(qtbot, tmp_path):
    """Switching preview source back to 'original' must keep the image displayed."""
    mw = _make_window(qtbot)
    mw.show()
    qtbot.waitExposed(mw)

    path = _make_png(tmp_path / "portrait.png")
    mw._add_entry(path)
    mw._refresh_list()
    QApplication.processEvents()

    mw._set_preview_source("original")
    QApplication.processEvents()

    assert mw._canvas._has_image
    assert mw._preview_source == "original"


# ---------------------------------------------------------------------------
# submit-button enablement + cookie handling
# ---------------------------------------------------------------------------


def _sidecar_payload() -> str:
    import json

    return json.dumps(
        {
            "submission_id": 9000001,
            "person_id": 501,
            "alt": "Portrait",
            "status": "pending",
            "image_type": "source",
            "collection_url": "https://sortitoutsi.net/graphics/submissions/1/queue",
            "downloaded_at": "2026-01-01T00:00:00+00:00",
        }
    )


def test_submit_button_enablement_matrix(qtbot, tmp_path):
    mw = _make_window(qtbot)
    path = _make_png(tmp_path / "portrait.png")
    (tmp_path / "portrait.sitsi.json").write_text(_sidecar_payload())
    mw._add_entry(path)
    mw._refresh_list()
    QApplication.processEvents()
    entry = mw._current_entry
    assert entry is not None

    # all four conditions met → enabled
    entry.statuses["center"] = "done"
    entry.outputs["center"] = path
    mw._cookie_edit.setText("sortitoutsi_session=abc")
    mw._refresh_submit_btn()
    assert mw._submit_btn.isEnabled()

    # no cookie → disabled
    mw._cookie_edit.setText("")
    mw._refresh_submit_btn()
    assert not mw._submit_btn.isEnabled()
    mw._cookie_edit.setText("sortitoutsi_session=abc")

    # center not done → disabled
    entry.statuses["center"] = "pending"
    mw._refresh_submit_btn()
    assert not mw._submit_btn.isEnabled()
    entry.statuses["center"] = "done"

    # no output file recorded → disabled
    saved = entry.outputs.pop("center")
    mw._refresh_submit_btn()
    assert not mw._submit_btn.isEnabled()
    entry.outputs["center"] = saved

    # deglow output alone also satisfies has_output
    entry.outputs.pop("center")
    entry.outputs["deglow"] = path
    mw._refresh_submit_btn()
    assert mw._submit_btn.isEnabled()


def test_submit_button_disabled_without_sidecar(qtbot, tmp_path):
    mw = _make_window(qtbot)
    path = _make_png(tmp_path / "nometa.png")  # no .sitsi.json next to it
    mw._add_entry(path)
    mw._refresh_list()
    QApplication.processEvents()
    entry = mw._current_entry
    assert entry is not None

    entry.statuses["center"] = "done"
    entry.outputs["center"] = path
    mw._cookie_edit.setText("sortitoutsi_session=abc")
    mw._refresh_submit_btn()

    assert not mw._submit_btn.isEnabled()


def test_cookie_field_prefilled_from_env(qtbot, monkeypatch):
    monkeypatch.setenv("SITSI_COOKIE", "sortitoutsi_session=from-env")
    mw = _make_window(qtbot)

    assert mw._cookie_edit.text() == "sortitoutsi_session=from-env"


# ---------------------------------------------------------------------------
# DebugStrip
# ---------------------------------------------------------------------------


def _strip_buttons(strip):
    """Widgets currently held by the strip's layout (ignores deleteLater zombies)."""
    return [
        w
        for i in range(strip._layout.count())
        if (w := strip._layout.itemAt(i).widget()) is not None
    ]


def test_debug_strip_populate_and_select(qtbot, tmp_path):
    from image_cropper.gui import DebugStrip

    strip = DebugStrip()
    qtbot.addWidget(strip)

    p1 = _make_png(tmp_path / "dbg1.png", 64, 64)
    p2 = _make_png(tmp_path / "dbg2.png", 64, 64)
    strip.populate([p1, p2])

    buttons = _strip_buttons(strip)
    assert len(buttons) == 2
    assert buttons[0].toolTip() == "dbg1.png"

    with qtbot.waitSignal(strip.image_selected, timeout=2000) as blocker:
        buttons[0].click()
    assert blocker.args == [p1]

    strip.clear()
    assert _strip_buttons(strip) == []
