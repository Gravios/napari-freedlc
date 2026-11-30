"""The FreeDLC mouse scheme on a keypoint layer, driven with synthetic mouse events as napari sends them."""

from __future__ import annotations

import numpy as np
import pytest
from napari.layers import Points
from napari.utils._proxies import ReadOnlyWrapper
from napari.utils.events import Event
from napari.utils.interactions import mouse_move_callbacks, mouse_press_callbacks, mouse_release_callbacks

from napari_deeplabcut.core import keypoints
from napari_deeplabcut.events import unwrap

from ..workspace_utils import BODYPARTS, FRAMES, labels_long, make_workspace

LEFT, RIGHT, MIDDLE = 1, 2, 3
PIXELS = 10.0  # canvas pixels per data unit in the synthetic events


def _event(kind, position, button, modifiers):
    position = np.asarray(position, dtype=float)
    event = Event(
        kind,
        is_dragging=kind == "mouse_move",
        modifiers=list(modifiers),
        position=tuple(position),
        pos=position[-2:][::-1] * PIXELS,  # canvas (x, y)
        view_direction=None,
        dims_displayed=[1, 2],
        button=button,
        buttons=[button],
    )
    return ReadOnlyWrapper(event, exceptions=("handled",))


def _mouse(layer, button, start, end=None, modifiers=()):
    """Press at ``start`` (frame, y, x), drag to ``end`` in a few steps, release."""
    layer = unwrap(layer)
    mouse_press_callbacks(layer, _event("mouse_press", start, button, modifiers))
    path = [start] if end is None else [np.asarray(start) + (np.asarray(end) - start) * t for t in (0.3, 0.7, 1.0)]
    for position in path[1:] if end is None else path:
        mouse_move_callbacks(layer, _event("mouse_move", position, button, modifiers))
    mouse_release_callbacks(layer, _event("mouse_release", path[-1], button, modifiers))


@pytest.fixture
def labeled(viewer, keypoint_controls, qtbot, tmp_path):
    """A workspace video with snout, paw and tail labeled on frame 0 (x 10/20/30, y 8/13/18)."""
    viewer.open(str(make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    layer = unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels"))
    viewer.layers.selection.active = layer
    viewer.dims.set_current_step(0, 0)
    return layer, keypoint_controls.get_layer_store(layer)


def _position_of(layer, label):
    index = list(np.asarray(layer.properties["label"])).index(label)
    return np.array(layer.data[index], dtype=float), index  # a copy: moves change the data in place


def test_a_keypoint_layer_is_labeled_in_the_scheme(labeled):
    layer, _ = labeled
    assert str(layer.mode) == "pan_zoom" and not layer.mouse_pan and layer.mouse_zoom
    assert layer.cursor == "crosshair"
    layer.mode = "add"  # napari's modes are a key away...
    layer.mode = "pan_zoom"  # ...and coming back turns mouse panning off again
    assert not layer.mouse_pan and layer.cursor == "crosshair"


def test_left_click_adds_the_current_keypoint_or_selects_a_marker(viewer, labeled):
    layer, store = labeled
    viewer.dims.set_current_step(0, 2)  # an unlabeled frame
    store.current_keypoint = keypoints.Keypoint("paw", "")
    _mouse(layer, LEFT, (2, 30.0, 40.0))
    assert len(layer.data) == 4 and tuple(layer.data[-1]) == (2, 30.0, 40.0)
    assert layer.properties["label"][-1] == "paw"

    viewer.dims.set_current_step(0, 0)
    paw, index = _position_of(layer, "paw")
    _mouse(layer, LEFT, (0, *paw[1:]))  # frame 0's paw: selected, nothing added
    assert len(layer.data) == 4 and layer.selected_data == {index}
    tail, tail_index = _position_of(layer, "tail")
    _mouse(layer, LEFT, (0, *tail[1:]), modifiers=["Shift"])
    assert layer.selected_data == {index, tail_index}


def test_left_drag_selects_with_a_box(labeled):
    layer, _ = labeled
    _mouse(layer, LEFT, (0, 0.0, 0.0), (0, 15.0, 25.0))  # covers snout (8, 10) and paw (13, 20)
    labels = np.asarray(layer.properties["label"])
    assert sorted(labels[list(layer.selected_data)]) == ["paw", "snout"]
    assert len(layer.data) == 3 and not layer._is_selecting


def test_right_drag_moves_a_marker_or_its_selection(labeled):
    layer, _ = labeled
    snout, snout_index = _position_of(layer, "snout")
    paw, paw_index = _position_of(layer, "paw")
    _mouse(layer, RIGHT, snout, snout + (0, 5.0, 3.0))
    np.testing.assert_allclose(layer.data[snout_index], snout + (0, 5.0, 3.0))
    np.testing.assert_allclose(layer.data[paw_index], paw)  # the others stay

    layer.selected_data = {snout_index, paw_index}
    start = np.asarray(layer.data[paw_index])
    _mouse(layer, RIGHT, start, start + (0, -2.0, 1.0))
    np.testing.assert_allclose(layer.data[paw_index], paw + (0, -2.0, 1.0))
    np.testing.assert_allclose(layer.data[snout_index], snout + (0, 3.0, 4.0))


def test_middle_click_deletes_a_marker_and_takes_its_keypoint(labeled):
    layer, store = labeled
    store.current_keypoint = keypoints.Keypoint("snout", "")
    tail, _ = _position_of(layer, "tail")
    _mouse(layer, MIDDLE, tail)
    assert "tail" not in set(layer.properties["label"]) and len(layer.data) == 2
    assert store.current_keypoint.label == "tail"
    _mouse(layer, LEFT, (0, 25.0, 50.0))  # placed again where clicked
    assert layer.properties["label"][-1] == "tail"
    assert set(layer.properties["label"]) == set(BODYPARTS)


def test_ctrl_left_drag_pans_and_keeps_the_grabbed_point_under_the_cursor(viewer, labeled):
    layer, _ = labeled
    before = np.asarray(viewer.camera.center, dtype=float)
    _mouse(layer, LEFT, (0, 20.0, 30.0), (0, 24.0, 27.0), modifiers=["Control"])
    after = np.asarray(viewer.camera.center, dtype=float)
    assert len(layer.data) == 3 and not layer.selected_data  # neither added nor selected
    assert not np.allclose(before[-2:], after[-2:])


def test_turned_off_the_layer_is_napari_s_again(viewer, keypoint_controls, labeled, mouse_scheme_setting):
    layer, _ = labeled
    keypoint_controls._mouse_scheme_cb.setChecked(False)
    assert mouse_scheme_setting["enabled"] is False and layer.mouse_pan and layer.cursor == "standard"
    _mouse(layer, LEFT, (0, 30.0, 40.0))
    assert len(layer.data) == 3  # pan/zoom mode: a click does nothing
    keypoint_controls._mouse_scheme_cb.setChecked(True)
    assert not layer.mouse_pan and str(layer.mode) == "pan_zoom"
