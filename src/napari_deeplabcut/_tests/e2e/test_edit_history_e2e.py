"""Undo and redo on a keypoint layer (core/edit_history.py), with the mouse scheme's edits."""

from __future__ import annotations

import numpy as np
import pytest
from napari.layers import Points

from napari_deeplabcut.core import edit_history, keypoints
from napari_deeplabcut.core.edit_history import history_of
from napari_deeplabcut.events import unwrap

from ..workspace_utils import FRAMES, labels_long, make_workspace
from .test_mouse_scheme_e2e import LEFT, MIDDLE, RIGHT, _mouse, _position_of, _press


@pytest.fixture
def labeled(viewer, keypoint_controls, qtbot, tmp_path):
    """A workspace video with snout, paw and tail labeled on frame 0 (x 10/20/30, y 8/13/18)."""
    viewer.open(str(make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    layer = unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels"))
    viewer.layers.selection.active = layer
    viewer.dims.set_current_step(0, 0)
    qtbot.wait(10)  # let the opening settle: none of it is an edit
    return layer, keypoint_controls.get_layer_store(layer)


def _labels(layer):
    return list(np.asarray(layer.properties["label"], dtype=object))


def _edit(qtbot, action):
    """One user action, then a turn of the event loop, which ends the edit."""
    action()
    qtbot.wait(1)


def test_opening_a_layer_leaves_nothing_to_undo(labeled):
    layer, _ = labeled
    history = history_of(layer)
    assert history is not None and not history.can_undo and not history.can_redo


def test_add_move_and_delete_are_undone_and_redone_step_by_step(qtbot, viewer, labeled):
    layer, store = labeled
    original = np.array(layer.data, copy=True), _labels(layer)
    snout, snout_index = _position_of(layer, "snout")
    tail, _ = _position_of(layer, "tail")

    _edit(qtbot, lambda: _mouse(layer, RIGHT, snout, snout + (0, 4.0, 2.0)))  # one step, however many moves
    moved = np.array(layer.data, copy=True)
    _edit(qtbot, lambda: _mouse(layer, MIDDLE, tail))  # delete (and tail is the current keypoint)
    deleted = np.array(layer.data, copy=True), _labels(layer)
    _edit(qtbot, lambda: _mouse(layer, LEFT, (0, 30.0, 50.0), modifiers=["Alt"]))  # tail placed again
    assert _labels(layer)[-1] == "tail"
    history = history_of(layer)
    assert history.undo_count == 3

    _press(layer, "Ctrl+Z")
    np.testing.assert_array_equal(layer.data, deleted[0])
    assert _labels(layer) == deleted[1]
    _press(layer, "Ctrl+Z")
    np.testing.assert_array_equal(layer.data, moved)
    assert set(_labels(layer)) == {"snout", "paw", "tail"}
    _press(layer, "Ctrl+Z")
    np.testing.assert_array_equal(layer.data, original[0])
    assert _labels(layer) == original[1]
    _press(layer, "Ctrl+Z")  # nothing more
    np.testing.assert_array_equal(layer.data, original[0])
    assert "Nothing to undo" in viewer.status

    _press(layer, "Ctrl+Shift+Z")
    np.testing.assert_array_equal(layer.data, moved)
    _press(layer, "Ctrl+Shift+Z")
    assert _labels(layer) == deleted[1]
    assert history.redo_count == 1

    # a new edit drops what could be redone
    _edit(qtbot, lambda: _mouse(layer, MIDDLE, _position_of(layer, "snout")[0]))
    assert not history.can_redo
    _press(layer, "Ctrl+Shift+Z")
    assert "snout" not in _labels(layer)


def test_undo_goes_to_the_frame_of_the_edit(qtbot, viewer, labeled):
    layer, store = labeled
    viewer.dims.set_current_step(0, 3)
    store.current_keypoint = keypoints.Keypoint("paw", "")
    _edit(qtbot, lambda: _mouse(layer, LEFT, (3, 20.0, 20.0), modifiers=["Alt"]))
    assert len(layer.data) == 4
    viewer.dims.set_current_step(0, 0)
    _press(layer, "Ctrl+Z")
    assert len(layer.data) == 3 and viewer.dims.current_step[0] == 3
    viewer.dims.set_current_step(0, 1)
    _press(layer, "Ctrl+Shift+Z")
    assert len(layer.data) == 4 and viewer.dims.current_step[0] == 3


def test_an_edit_undone_in_the_same_event_loop_turn_is_one_step(labeled):
    layer, _ = labeled
    _mouse(layer, MIDDLE, _position_of(layer, "tail")[0])
    assert len(layer.data) == 2
    _press(layer, "Ctrl+Z")  # before the edit was closed by the event loop
    assert len(layer.data) == 3 and not history_of(layer).can_undo


def test_selecting_is_not_an_edit(qtbot, labeled):
    layer, _ = labeled
    _edit(qtbot, lambda: _mouse(layer, LEFT, _position_of(layer, "paw")[0]))
    _edit(qtbot, lambda: _mouse(layer, LEFT, (0, 0.0, 0.0), (0, 20.0, 30.0)))
    assert not history_of(layer).can_undo


def test_the_history_forgets_its_oldest_steps(qtbot, monkeypatch, labeled):
    layer, _ = labeled
    monkeypatch.setattr(edit_history, "MAX_STEPS", 2)
    for _ in range(4):
        _edit(qtbot, lambda: _mouse(layer, RIGHT, _position_of(layer, "paw")[0], _position_of(layer, "paw")[0] + 1))
    history = history_of(layer)
    assert history.undo_count == 2
    while history.undo():
        pass
    np.testing.assert_allclose(_position_of(layer, "paw")[0], (0, 15.0, 22.0))  # two of four moves undone


def test_undo_gives_each_marker_its_bodyparts_size_again(qtbot, labeled):
    from napari_deeplabcut.core.layers import apply_bodypart_sizes

    layer, _ = labeled
    sizes = {"snout": 20.0, "paw": 5.0, "tail": 11.0}
    layer.metadata["bodypart_sizes"] = sizes
    apply_bodypart_sizes(layer)
    _edit(qtbot, lambda: _mouse(layer, MIDDLE, _position_of(layer, "snout")[0]))  # the first row goes
    _press(layer, "Ctrl+Z")  # napari would give the rows the sizes of the rows before them
    np.testing.assert_array_equal(np.asarray(layer.size), [sizes[str(b)] for b in layer.properties["label"]])


def test_closing_a_layer_drops_its_steps_but_not_other_layers(qtbot, viewer, labeled):
    layer, _ = labeled
    history = history_of(layer)
    _edit(qtbot, lambda: _mouse(layer, MIDDLE, _position_of(layer, "tail")[0]))
    other = unwrap(viewer.add_points(np.array([[0.0, 1.0, 1.0]]), name="scratch"))
    history.track(other)
    _edit(qtbot, lambda: setattr(other, "data", np.array([[0.0, 2.0, 2.0]])))
    assert history.undo_count == 2
    viewer.layers.remove(layer)
    assert history.undo_count == 1  # the scratch layer's edit
    assert history.undo() and np.array_equal(other.data, [[0.0, 1.0, 1.0]])
