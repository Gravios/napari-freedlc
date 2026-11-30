"""Clicking a bodypart in the color legend selects its markers (ui/color_scheme_display.py)."""

from __future__ import annotations

import numpy as np
import pytest
from napari.layers import Points

from napari_deeplabcut.events import unwrap

from ..workspace_utils import FRAMES, labels_long, make_workspace


@pytest.fixture
def legend(viewer, keypoint_controls, qtbot, tmp_path, monkeypatch):
    """A workspace video labeled on frames 0 and 3, with its legend filled in."""
    viewer.open(str(make_workspace(tmp_path, labels=labels_long([FRAMES[0], FRAMES[3]]))), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    layer = unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels"))
    viewer.layers.selection.active = layer
    viewer.dims.set_current_step(0, 0)
    panel = keypoint_controls._color_scheme_panel
    monkeypatch.setattr(panel, "_is_effectively_visible", lambda: True)  # no real dock showing offscreen
    panel.update_scheme()
    assert {getattr(w, "part_name", None) for w in panel.display.labels} >= {"snout", "paw", "tail"}
    return layer, panel


def qtbot_click(label):
    """A left click on the legend label, as Qt delivers it."""
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    QTest.mouseClick(label, Qt.MouseButton.LeftButton)


def _click(panel, name):
    entry = next(w for w in panel.display.labels if getattr(w, "part_name", None) == name)
    qtbot_click(entry.part_label)


def _rows(layer, name, frame=None):
    labels = np.asarray(layer.properties["label"], dtype=object)
    keep = labels == name
    if frame is not None:
        keep &= np.asarray(layer.data)[:, 0] == frame
    return {int(i) for i in np.flatnonzero(keep)}


def test_a_click_selects_the_bodypart_on_the_frame_on_screen(viewer, legend):
    layer, panel = legend
    viewer.layers.selection.active = next(ly for ly in viewer.layers if ly is not layer)  # another layer active
    _click(panel, "paw")
    assert layer.selected_data == _rows(layer, "paw", frame=0)
    assert unwrap(viewer.layers.selection.active) is layer  # and the keypoint layer becomes active
    assert str(layer.mode) == "pan_zoom"  # the mouse scheme is not left


def test_on_a_frame_without_it_a_click_goes_to_the_first_frame_with_it(viewer, legend):
    layer, panel = legend
    viewer.dims.set_current_step(0, 2)  # nothing labeled here
    _click(panel, "tail")
    assert viewer.dims.current_step[0] == 0
    assert layer.selected_data == _rows(layer, "tail", frame=0)


def test_a_hidden_marker_is_still_selected_when_no_shown_one_matches(viewer, legend):
    layer, panel = legend
    viewer.dims.set_current_step(0, 3)
    paw = _rows(layer, "paw", frame=3)
    shown = np.ones(len(layer.data), dtype=bool)
    shown[list(paw)] = False
    layer.shown = shown
    _click(panel, "paw")
    assert layer.selected_data == paw


def test_matching_ignores_empty_labels(viewer, legend):
    layer, panel = legend
    match = panel._matching_point_indices(layer=layer, prop="label", category="", current_frame_only=False)
    assert match == []
    assert panel._matching_point_indices(layer=layer, prop="nope", category="paw", current_frame_only=False) == []
