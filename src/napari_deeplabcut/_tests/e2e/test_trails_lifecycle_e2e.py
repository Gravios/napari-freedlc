"""The Show trails checkbox on a workspace video: show, hide (remembered), show again, follow edits."""

from __future__ import annotations

import numpy as np
import pytest
from napari.layers import Points, Tracks

from napari_deeplabcut.core.sidecar import get_trails_config
from napari_deeplabcut.events import unwrap

from ..workspace_utils import FRAMES, labels_long, make_workspace
from .test_mouse_scheme_e2e import RIGHT, _mouse, _press


@pytest.fixture
def video(viewer, keypoint_controls, qtbot, tmp_path):
    """snout, paw and tail labeled on frames 0 and 3."""
    viewer.open(str(make_workspace(tmp_path, labels=labels_long([FRAMES[0], FRAMES[3]]))), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    layer = unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels"))
    viewer.layers.selection.active = layer
    qtbot.waitUntil(lambda: keypoint_controls._trail_cb.isEnabled(), timeout=5_000)
    return layer, keypoint_controls


def _trails(controls) -> Tracks | None:
    return controls._trails_controller.layer


def _tracks_points(trails: Tracks) -> np.ndarray:
    return np.asarray(trails.data)[:, 1:]  # track id dropped: (frame, y, x)


def test_show_hide_and_show_again(viewer, video, qtbot):
    layer, controls = video
    controls._trail_cb.setChecked(True)
    trails = _trails(controls)
    assert isinstance(trails, Tracks) and trails in viewer.layers and trails.visible
    assert len(trails.data) == len(layer.data)

    controls._trail_cb.setChecked(False)
    assert _trails(controls) is trails and not trails.visible
    anchor = controls._trails_controller.current_anchor(layer)
    assert get_trails_config(anchor).visible is False  # remembered for the folder

    controls._trail_cb.setChecked(True)
    assert _trails(controls) is trails and trails.visible  # the same layer, nothing changed


def test_trails_follow_a_moved_marker_and_its_undo(viewer, video, qtbot):
    layer, controls = video
    controls._trail_cb.setChecked(True)
    viewer.dims.set_current_step(0, 3)
    snout = np.array(layer.data[3], copy=True)  # frame 3's snout
    _mouse(layer, RIGHT, snout, snout + (0, 6.0, 2.0))
    qtbot.waitUntil(
        lambda: any(np.allclose(row, snout + (0, 6.0, 2.0)) for row in _tracks_points(_trails(controls))),
        timeout=3_000,
    )
    _press(layer, "Ctrl+Z")
    qtbot.waitUntil(lambda: any(np.allclose(row, snout) for row in _tracks_points(_trails(controls))), timeout=3_000)


def test_hidden_trails_are_left_alone_by_edits(viewer, video, qtbot):
    layer, controls = video
    controls._trail_cb.setChecked(True)
    controls._trail_cb.setChecked(False)
    trails = _trails(controls)
    before = np.array(trails.data, copy=True)
    viewer.dims.set_current_step(0, 3)
    snout = np.array(layer.data[3], copy=True)
    _mouse(layer, RIGHT, snout, snout + (0, 6.0, 2.0))
    qtbot.wait(300)
    assert _trails(controls) is trails
    np.testing.assert_array_equal(trails.data, before)


def test_the_box_stays_ticked_through_a_refresh_and_goes_off_when_the_trails_are_deleted(viewer, video, qtbot):
    layer, controls = video
    controls._trail_cb.setChecked(True)
    first = _trails(controls)
    controls._trails_controller.refresh()  # the plugin rebuilding them
    assert controls._trail_cb.isChecked() and _trails(controls) is not first
    viewer.layers.remove(_trails(controls))  # the user deleting them
    assert not controls._trail_cb.isChecked() and _trails(controls) is None


def test_display_settings_changed_in_napari_survive_hiding_edits_and_rebuilds(viewer, video, qtbot):
    layer, controls = video
    controls._trail_cb.setChecked(True)
    trails = _trails(controls)
    trails.tail_length, trails.opacity = 7, 0.4  # set in napari's layer controls
    anchor = controls._trails_controller.current_anchor(layer)

    controls._trail_cb.setChecked(False)
    stored = get_trails_config(anchor)
    assert (stored.tail_length, stored.opacity, stored.visible) == (7, pytest.approx(0.4), False)

    controls._trail_cb.setChecked(True)
    _trails(controls).tail_length = 9
    viewer.dims.set_current_step(0, 3)
    snout = np.array(layer.data[3], copy=True)
    _mouse(layer, RIGHT, snout, snout + (0, 5.0, 0.0))  # the edit rebuilds the trails
    qtbot.waitUntil(lambda: _trails(controls) is not trails, timeout=3_000)
    assert _trails(controls).tail_length == 9 and _trails(controls).opacity == pytest.approx(0.4)

    viewer.layers.remove(_trails(controls))  # deleted by hand: the next ones start from the folder's settings
    controls._trail_cb.setChecked(True)
    assert _trails(controls).tail_length == 9


def test_closing_the_keypoint_layer_takes_its_trails(viewer, video, qtbot):
    layer, controls = video
    controls._trail_cb.setChecked(True)
    trails = _trails(controls)
    viewer.layers.remove(next(ly for ly in viewer.layers if unwrap(ly) is layer))
    qtbot.wait(20)
    assert _trails(controls) is None and trails not in viewer.layers
