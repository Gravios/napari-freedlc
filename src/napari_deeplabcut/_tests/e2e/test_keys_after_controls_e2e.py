"""A click on a control hands the keyboard back to the canvas (napari_compat.window.keep_keys_on_canvas)."""

from __future__ import annotations

import pytest
from napari.layers import Points
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from napari_deeplabcut.events import unwrap
from napari_deeplabcut.napari_compat.window import canvas_widget, layer_controls_of, main_window, qt_viewer

from ..workspace_utils import FRAMES, labels_long, make_workspace


@pytest.fixture
def shown(viewer, keypoint_controls, qtbot, tmp_path):
    """A workspace video in a shown, active window; the keypoint layer active."""
    viewer.open(str(make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    layer = unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels"))
    viewer.layers.selection.active = layer
    window = main_window(viewer)
    window.show()
    window.activateWindow()
    qtbot.waitExposed(window)
    qtbot.waitUntil(lambda: QApplication.activeWindow() is window, timeout=3_000)
    return layer, canvas_widget(viewer)


def _focus_settles_on(qtbot, widget):
    qtbot.waitUntil(lambda: QApplication.focusWidget() is widget, timeout=2_000)


def test_a_click_on_the_layers_control_gives_the_keys_back_to_the_canvas(viewer, shown, qtbot):
    layer, canvas = shown
    controls = layer_controls_of(viewer, layer)
    slider = next(w for w in controls.findChildren(QSlider) if w.isVisible())
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton)
    _focus_settles_on(qtbot, canvas)

    viewer.dims.set_current_step(0, 2)
    QTest.keyClick(canvas, Qt.Key.Key_D)  # a shortcut works right away: next frame
    assert viewer.dims.current_step[0] == 3


def test_typing_fields_keep_the_focus_and_other_controls_give_it_back(viewer, shown, qtbot):
    _layer, canvas = shown
    panel = QWidget()
    box = QVBoxLayout(panel)
    slider, check, spin, text = QSlider(), QCheckBox("x"), QSpinBox(), QLineEdit()
    for widget in (slider, check, spin, text):
        box.addWidget(widget)
    viewer.window.add_dock_widget(panel, name="probe")

    for widget in (slider, check):
        widget.setFocus()
        _focus_settles_on(qtbot, canvas)
    for widget in (spin, text):
        widget.setFocus()
        qtbot.wait(30)
        assert QApplication.focusWidget() in (widget, getattr(widget, "lineEdit", lambda: None)())


def _hand_press(qtbot, button) -> None:
    """Press, hold as a hand does (the event loop runs meanwhile), release."""
    QTest.mousePress(button, Qt.MouseButton.LeftButton)
    qtbot.wait(90)
    QTest.mouseRelease(button, Qt.MouseButton.LeftButton)


def test_a_button_pressed_at_hand_speed_clicks_then_gives_the_keys_back(viewer, shown, qtbot):
    # The focus went back to the canvas before the release, which let the button go:
    # Label frame with fdlc and napari's delete-layer button did nothing on a normal press.
    _layer, canvas = shown
    button = QPushButton("probe")
    viewer.window.add_dock_widget(button, name="probe")
    clicks = []
    button.clicked.connect(lambda *_: clicks.append(1))
    _hand_press(qtbot, button)
    assert clicks == [1]
    _focus_settles_on(qtbot, canvas)


def test_napari_s_delete_layer_button_works_at_hand_speed(viewer, shown, qtbot):
    layer, _canvas = shown
    viewer.layers.selection = {layer}
    _hand_press(qtbot, qt_viewer(viewer).layerButtons.deleteButton)
    qtbot.waitUntil(lambda: layer not in viewer.layers, timeout=2_000)


def test_the_focus_a_disabled_button_passes_on_comes_back_to_the_canvas(viewer, shown, qtbot):
    # Label frame disables itself while it runs; Qt passed the focus to the P field
    # beside it, and the arrow keys changed P instead of the frame.
    _layer, canvas = shown
    panel = QWidget()
    box = QVBoxLayout(panel)
    button, field = QPushButton("run"), QDoubleSpinBox()
    box.addWidget(button)
    box.addWidget(field)
    button.clicked.connect(lambda *_: button.setEnabled(False))
    viewer.window.add_dock_widget(panel, name="probe")
    _hand_press(qtbot, button)
    _focus_settles_on(qtbot, canvas)
