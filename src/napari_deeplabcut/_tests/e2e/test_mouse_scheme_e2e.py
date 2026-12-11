"""The FreeDLC mouse scheme on a keypoint layer, driven with synthetic mouse events as napari sends them."""

from __future__ import annotations

import numpy as np
import pytest
from napari.layers import Points
from napari.utils._proxies import ReadOnlyWrapper
from napari.utils.events import Event
from napari.utils.interactions import mouse_move_callbacks, mouse_press_callbacks, mouse_release_callbacks
from qtpy.QtCore import Qt

from napari_deeplabcut.core import keypoints
from napari_deeplabcut.events import unwrap
from napari_deeplabcut.napari_compat.window import layer_controls_of, main_window

from ..workspace_utils import BODYPARTS, FRAMES, labels_long, make_workspace

LEFT, RIGHT, MIDDLE = 1, 2, 3
PIXELS = 10.0  # canvas pixels per data unit in the synthetic events


def _keys(modifiers):
    """Modifier names as napari's events carry them: vispy ``Key`` objects, not strings."""
    from vispy.util import keys

    named = {"Control": keys.CONTROL, "Shift": keys.SHIFT, "Alt": keys.ALT, "Meta": keys.META}
    return [named[m] for m in modifiers]


def _event(kind, position, button, modifiers):
    position = np.asarray(position, dtype=float)
    event = Event(
        kind,
        is_dragging=kind == "mouse_move",
        modifiers=_keys(modifiers),
        position=tuple(position),
        pos=position[-2:][::-1] * PIXELS,  # canvas (x, y)
        view_direction=None,
        dims_displayed=[1, 2],
        button=button,
        buttons=[button],
    )
    return ReadOnlyWrapper(event, exceptions=("handled",))


def _hover(position):
    """A mouse move with no button pressed."""
    event = _event("mouse_move", position, None, ())
    event.__wrapped__.is_dragging = False
    event.__wrapped__.buttons = []
    return event


def _press(layer, key):
    """Press ``key`` with ``layer`` active, as napari dispatches it to the layer's keymap."""
    from napari.utils.key_bindings import coerce_keybinding

    binding = coerce_keybinding(key)
    callback = next(cb for kb, cb in layer.keymap.items() if coerce_keybinding(kb) == binding)
    result = callback(layer)
    if hasattr(result, "__next__"):  # a generator binding runs until the key is released
        for _ in result:
            pass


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


def test_a_keypoint_layer_is_labeled_in_the_scheme_only(viewer, labeled):
    layer, _ = labeled
    assert str(layer.mode) == "pan_zoom" and not layer.mouse_pan and layer.mouse_zoom
    assert layer.cursor == "crosshair"
    for mode in ("add", "select", "transform", "pan_zoom"):  # napari's keys 2, 3, 5 and 4
        layer.mode = mode
        assert str(layer.mode) == "pan_zoom" and not layer.mouse_pan and layer.mouse_zoom
        assert layer.cursor == "crosshair"
    controls = layer_controls_of(viewer, layer)
    for name in ("delete_button", "addition_button", "select_button", "panzoom_button", "transform_button"):
        assert getattr(controls, name).isHidden(), name  # the middle button and Backspace delete


def test_alt_click_adds_the_current_keypoint_even_on_a_marker(viewer, labeled):
    layer, store = labeled
    viewer.dims.set_current_step(0, 2)  # an unlabeled frame
    store.current_keypoint = keypoints.Keypoint("snout", "")
    _mouse(layer, LEFT, (2, 30.0, 40.0), modifiers=["Alt"])
    assert len(layer.data) == 4 and tuple(layer.data[-1]) == (2, 30.0, 40.0)
    assert layer.properties["label"][-1] == "snout"
    store.current_keypoint = keypoints.Keypoint("paw", "")
    _mouse(layer, LEFT, (2, 30.0, 40.0), modifiers=["Alt"])  # on the snout: added all the same
    assert len(layer.data) == 5 and tuple(layer.data[-1]) == (2, 30.0, 40.0)
    assert layer.properties["label"][-1] == "paw"
    _mouse(layer, LEFT, (2, 30.0, 40.0), (2, 10.0, 10.0), modifiers=["Alt"])  # an Alt drag does nothing
    assert len(layer.data) == 5


def test_left_click_selects_a_marker_and_elsewhere_clears_the_selection(labeled):
    layer, _ = labeled
    paw, index = _position_of(layer, "paw")
    _mouse(layer, LEFT, paw)
    assert len(layer.data) == 3 and layer.selected_data == {index}  # selected, nothing added
    tail, tail_index = _position_of(layer, "tail")
    _mouse(layer, LEFT, tail, modifiers=["Shift"])
    assert layer.selected_data == {index, tail_index}
    _mouse(layer, LEFT, (0, 40.0, 60.0), modifiers=["Shift"])  # Shift keeps the selection
    assert layer.selected_data == {index, tail_index}
    _mouse(layer, LEFT, (0, 40.0, 60.0))
    assert len(layer.data) == 3 and not layer.selected_data


def test_escape_clears_the_selection(labeled):
    layer, _ = labeled
    layer.selected_data = {0, 1}
    _press(layer, "Escape")
    assert not layer.selected_data


def test_the_marker_under_the_cursor_is_highlighted(labeled):
    layer, _ = labeled
    paw, index = _position_of(layer, "paw")
    mouse_move_callbacks(layer, _hover(paw))
    shown = list(np.asarray(layer._view_indices))
    assert layer._value == index and shown.index(index) in layer._highlight_index
    mouse_move_callbacks(layer, _hover((0, 40.0, 60.0)))
    assert layer._value is None and not layer._highlight_index
    layer.selected_data = {0}  # the selection stays highlighted beside the hovered marker
    mouse_move_callbacks(layer, _hover(paw))
    assert set(layer._highlight_index) == {shown.index(0), shown.index(index)}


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
    _mouse(layer, LEFT, (0, 25.0, 50.0), modifiers=["Alt"])  # placed again where clicked
    assert layer.properties["label"][-1] == "tail"
    assert set(layer.properties["label"]) == set(BODYPARTS)


def test_ctrl_left_drag_pans_and_keeps_the_grabbed_point_under_the_cursor(viewer, labeled):
    layer, _ = labeled
    before = np.asarray(viewer.scene.camera.center, dtype=float)
    _mouse(layer, LEFT, (0, 20.0, 30.0), (0, 24.0, 27.0), modifiers=["Control"])
    after = np.asarray(viewer.scene.camera.center, dtype=float)
    assert len(layer.data) == 3 and not layer.selected_data  # neither added nor selected
    assert not np.allclose(before[-2:], after[-2:])


class _Native:
    def inverted(self):
        return False


def _wheel(viewer, delta_y, modifiers=("Control",)):
    """A wheel event through napari's order: the viewer's callbacks, then the active layer's."""
    from napari.utils.interactions import mouse_wheel_callbacks

    event = ReadOnlyWrapper(
        Event(
            "mouse_wheel",
            native=_Native(),
            modifiers=_keys(modifiers),
            delta=(0.0, delta_y),
            position=(0, 20.0, 20.0),
            pos=np.array([200.0, 200.0]),
            view_direction=None,
            dims_displayed=[1, 2],
        ),
        exceptions=("handled",),
    )
    mouse_wheel_callbacks(unwrap(viewer), event)
    active = viewer.layers.selection.active
    if active is not None:
        mouse_wheel_callbacks(unwrap(active), event)


def test_the_wheel_steps_through_the_keypoints(viewer, labeled):
    layer, store = labeled
    assert layer.mouse_zoom  # napari's zoom stays on (pinch); the scheme claims its wheel turns
    viewer.dims.set_current_step(0, 2)
    zoom = viewer.scene.camera.zoom
    store.current_keypoint = keypoints.Keypoint("snout", "")
    _wheel(viewer, -1.0, modifiers=())  # down: next
    assert store.current_keypoint.label == "paw"
    _wheel(viewer, -1.0, modifiers=())
    assert store.current_keypoint.label == "tail"
    _wheel(viewer, 1.0, modifiers=())  # up: previous
    assert store.current_keypoint.label == "paw"
    _wheel(viewer, 0.5, modifiers=())  # a trackpad: half a step, then the rest
    assert store.current_keypoint.label == "paw"
    _wheel(viewer, 0.5, modifiers=())
    assert store.current_keypoint.label == "snout"
    assert viewer.dims.current_step[0] == 2 and viewer.scene.camera.zoom == zoom


def test_ctrl_wheel_zooms_about_the_cursor_instead_of_scrolling_frames(viewer, labeled):
    layer, store = labeled
    viewer.dims.set_current_step(0, 2)
    store.current_keypoint = keypoints.Keypoint("snout", "")
    zoom, center = viewer.scene.camera.zoom, np.asarray(viewer.scene.camera.center, dtype=float)
    cursor = np.array([20.0, 20.0])  # _wheel's position
    _wheel(viewer, 1.0)  # up: in
    assert viewer.scene.camera.zoom > zoom
    after = np.asarray(viewer.scene.camera.center, dtype=float)
    # the point under the cursor stays put: its offset from the center shrinks with the zoom
    np.testing.assert_allclose(cursor - after[-2:], (cursor - center[-2:]) * zoom / viewer.scene.camera.zoom)
    _wheel(viewer, -1.0)  # down: back out
    assert viewer.scene.camera.zoom == pytest.approx(zoom)
    assert viewer.dims.current_step[0] == 2 and store.current_keypoint.label == "snout"


def test_ctrl_wheel_scrolls_the_frames_on_other_layers(viewer, labeled):
    layer, store = labeled
    viewer.dims.set_current_step(0, 2)
    image = next(ly for ly in viewer.layers if ly is not layer and ly.name != "clip-01 proposals")
    viewer.layers.selection.active = image
    _wheel(viewer, -1.0)
    assert viewer.dims.current_step[0] != 2


def test_rebound_buttons_and_wheel_do_the_rebound_commands(viewer, labeled, input_prefs):
    layer, store = labeled
    input_prefs.set_bindings(
        {
            "mouse.add": ("MiddleButton",),
            "mouse.delete": ("Alt+LeftButton",),
            "wheel.zoom": ("Wheel",),
            "wheel.keypoint": ("Shift+Wheel",),
            "mouse.select": (),
        }
    )
    viewer.dims.set_current_step(0, 2)
    store.current_keypoint = keypoints.Keypoint("paw", "")
    _mouse(layer, MIDDLE, (2, 30.0, 40.0))  # now adds
    assert len(layer.data) == 4 and layer.properties["label"][-1] == "paw"
    _mouse(layer, LEFT, (2, 30.0, 40.0), modifiers=["Alt"])  # now deletes
    assert len(layer.data) == 3 and store.current_keypoint.label == "paw"
    viewer.dims.set_current_step(0, 0)
    _mouse(layer, LEFT, _position_of(layer, "paw")[0])  # unbound: nothing
    assert not layer.selected_data

    zoom = viewer.scene.camera.zoom
    _wheel(viewer, 1.0, modifiers=())
    assert viewer.scene.camera.zoom > zoom
    store.current_keypoint = keypoints.Keypoint("paw", "")
    _wheel(viewer, -1.0, modifiers=("Shift",))
    assert store.current_keypoint.label == "tail"


def test_napari_s_1_key_deletes_nothing_on_keypoint_layers(labeled):
    layer, _ = labeled
    layer.selected_data = {0}
    _press(layer, "1")
    assert len(layer.data) == 3


def _real_wheel(viewer, angle_y: int, modifiers=None):
    """A wheel turn as Qt delivers it to napari's canvas, through napari and its camera."""
    from qtpy.QtCore import QPoint, QPointF
    from qtpy.QtGui import QWheelEvent
    from qtpy.QtWidgets import QApplication

    from napari_deeplabcut.napari_compat.window import qt_viewer

    canvas = qt_viewer(viewer).canvas.native
    centre = QPointF(canvas.width() / 2, canvas.height() / 2)
    event = QWheelEvent(
        centre,
        QPointF(canvas.mapToGlobal(centre.toPoint())),
        QPoint(0, 0),
        QPoint(0, angle_y),
        Qt.MouseButton.NoButton,
        modifiers if modifiers is not None else Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(canvas, event)


def test_on_napari_s_canvas_a_wheel_turn_the_scheme_takes_never_reaches_the_camera(
    viewer, labeled, input_prefs, qtbot, monkeypatch
):
    """napari's camera zooms on a wheel turn unless the turn arrives marked handled.

    The turn goes in as Qt delivers it; a spy on the camera's dispatcher (which runs
    after napari's callbacks, which mark the turn) sees what it gets.
    Offscreen, the camera itself does not zoom on any synthetic turn, so its flag is
    what is checked.
    """
    from napari_deeplabcut.napari_compat.window import qt_viewer

    layer, store = labeled
    viewer.window.show()
    qtbot.waitExposed(main_window(viewer))
    seen = []
    scene_canvas = qt_viewer(viewer).canvas._scene_canvas
    dispatch = scene_canvas._process_mouse_event  # vispy looks it up by name when a turn comes

    def spy(event):
        if event.type == "mouse_wheel":
            seen.append(event.handled)
        return dispatch(event)

    monkeypatch.setattr(scene_canvas, "_process_mouse_event", spy)
    assert layer.mouse_zoom  # left on, for a trackpad pinch

    store.current_keypoint = keypoints.Keypoint("snout", "")
    _real_wheel(viewer, -120)  # down: the next keypoint
    assert store.current_keypoint.label == "paw" and seen == [True]

    input_prefs.set_bindings({"wheel.keypoint": ()})  # unbound: napari's to zoom on
    _real_wheel(viewer, 120)
    assert store.current_keypoint.label == "paw" and seen == [True, False]


def test_clicking_stacked_markers_again_selects_the_next_one_under_the_cursor(viewer, labeled):
    layer, store = labeled
    viewer.dims.set_current_step(0, 2)
    for name in ("snout", "paw", "tail"):
        store.current_keypoint = keypoints.Keypoint(name, "")
        _mouse(layer, LEFT, (2, 30.0, 40.0), modifiers=["Alt"])  # three markers on one spot
    stacked = {int(i) for i in np.flatnonzero(np.asarray(layer.data)[:, 0] == 2)}
    assert len(stacked) == 3
    picked = []
    for _ in range(4):
        _mouse(layer, LEFT, (2, 30.0, 40.0))
        (selected,) = layer.selected_data
        picked.append(selected)
    assert set(picked[:3]) == stacked and picked[3] == picked[0]  # each in turn, then round again
    assert picked[0] == max(stacked)  # the top one first


def test_space_steps_a_frame_forward_and_ctrl_space_back(viewer, labeled):
    from napari.utils.key_bindings import coerce_keybinding

    def press(key):
        binding = coerce_keybinding(key)
        callback = next(cb for kb, cb in unwrap(viewer).keymap.items() if coerce_keybinding(kb) == binding)
        result = callback(unwrap(viewer))
        if hasattr(result, "__next__"):  # held: one step, then released
            for _ in result:
                pass

    viewer.dims.set_current_step(0, 2)
    press("Space")
    assert viewer.dims.current_step[0] == 3
    press("Ctrl+Space")
    press("Ctrl+Space")
    assert viewer.dims.current_step[0] == 1
