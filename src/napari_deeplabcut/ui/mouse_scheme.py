"""The FreeDLC mouse scheme for keypoint layers: label, select, move and delete without modes.

A keypoint layer is labeled in one state. What each mouse button and the wheel do is
a command of the input preferences (config/keybinds.py ``MOUSE_SHORTCUTS``), so it
can be rebound like a key -- to another button, the wheel, or other modifiers
(Keypoint controls -> Customize shortcuts). The shipped chords:

==========================  ===========================  ======================================
command                     shipped chord                does
==========================  ===========================  ======================================
``mouse.add``               Alt + left button            add the current keypoint where
                                                         clicked, on a marker too
``mouse.select``            left button                  click: select the marker (again: the
                                                         next one under it), or clear the
                                                         selection; drag: select with a box
``mouse.select_toggle``     Shift + left button          click: toggle the marker in the
                                                         selection; drag: add a box
``mouse.move``              right button                 drag a marker, or its selection
``mouse.delete``            middle button                delete the marker clicked; its
                                                         keypoint is the one to place next
``mouse.pan``               Ctrl (Cmd) + left button     pan
``wheel.keypoint``          wheel                        next (down) / previous (up) keypoint
``wheel.zoom``              Ctrl (Cmd) + wheel           zoom about the cursor
==========================  ===========================  ======================================

The marker under the cursor is highlighted, so it is clear which one a click, drag
or middle click will take. A drag is one step of the viewer's edit history
(:mod:`napari_deeplabcut.core.edit_history`).

Underneath, the layer is in napari's pan/zoom mode with mouse panning off (napari
pans on any left drag in that mode and zooms on a right drag); the plugin's drag
and wheel callbacks do the rest. napari's own zooming stays on for a trackpad pinch:
a wheel turn the scheme takes is marked handled, which napari passes back to the
canvas before its camera would zoom on it, so an unbound wheel chord zooms as in
napari. napari's other modes (add, select,
transform) are not used: the layer controls' row of mode buttons is hidden
(``napari_compat.points_layer.apply_points_layer_ui_tweaks``), and a layer put in one
-- by napari's keys 2, 3, 5 or from code -- is put back.

Picking, moving and selecting use napari's public API; the selection box, the hover
highlight and keeping napari's Ctrl + wheel frame scrolling off the layer's chords
are drawn from napari's internals in :mod:`napari_deeplabcut.napari_compat.mouse`.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from contextlib import nullcontext

import numpy as np
from napari.layers import Points
from napari.layers.base import ActionType

from napari_deeplabcut.config.chords import button_chord, display_chord, wheel_chord
from napari_deeplabcut.config.input_prefs import input_preferences
from napari_deeplabcut.core.edit_history import history_of
from napari_deeplabcut.core.keypoints import Keypoint
from napari_deeplabcut.events import event_bus, unwrap
from napari_deeplabcut.napari_compat.mouse import (
    clear_selection_box,
    highlight_hovered_points,
    set_hovered,
    show_selection_box,
    yield_viewer_wheel,
)

logger = logging.getLogger(__name__)

__all__ = ["SCHEME_MODE", "install_mouse_scheme"]

#: the napari mode the scheme works in (its drag callback does nothing)
SCHEME_MODE = "pan_zoom"
_CURSOR = "crosshair"
#: canvas pixels the pointer moves before a press is a drag, not a click
DRAG_PIXELS = 5
#: how much one wheel step zooms: vispy's own rate (a factor of 1.007 per 1/30 step)
_ZOOM_PER_STEP = 1.007**30

_installed: weakref.WeakSet = weakref.WeakSet()


def _in_scheme(layer) -> bool:
    return layer in _installed and str(layer.mode) == SCHEME_MODE


def _keep_scheme(layer: Points) -> None:
    """Put ``layer`` (back) in the scheme's mode, with mouse panning off and the labeling cursor.

    napari turns mouse panning on, and sets its cursor, whenever the mode is set.
    """
    if str(layer.mode) != SCHEME_MODE:
        layer.mode = SCHEME_MODE
    layer.mouse_pan = False
    layer.mouse_zoom = True  # a pinch zooms; the wheel turns the scheme takes are marked handled
    layer.cursor = _CURSOR
    layer.help = scheme_help()  # napari's own (mode keys) does not apply here


# what the status bar's help names, in this order: command id -> what it does, in a word or two
_HELP = (
    ("mouse.add", "add"),
    ("mouse.move", "move"),
    ("mouse.delete", "delete"),
    ("wheel.keypoint", "next keypoint"),
    ("wheel.zoom", "zoom"),
    ("mouse.pan", "pan"),
)


def scheme_help() -> str:
    """The keypoint layers' help in napari's status bar: the scheme's chords as they are bound now."""
    prefs = input_preferences()
    parts = []
    for command_id, does in _HELP:
        keys = prefs.effective_keys(command_id)
        if keys:
            parts.append(f"{display_chord(keys[0])}: {does}")
    return ", ".join(parts)


def install_mouse_scheme(layer: Points, *, viewer, store=None) -> None:
    """Label ``layer`` with the scheme (once): its mouse callbacks, and the layer kept in its mode.

    ``store`` is the layer's :class:`~napari_deeplabcut.core.keypoints.KeypointStore`,
    whose current keypoint the wheel and a delete set.
    """
    layer = unwrap(layer)
    if layer in _installed:
        return
    _installed.add(layer)
    viewer_ref = weakref.ref(viewer)
    store_ref = weakref.ref(store) if store is not None else (lambda: None)
    layer.mouse_drag_callbacks.append(_drag_callback(viewer_ref, store_ref))
    layer.mouse_move_callbacks.append(_hover)
    layer.mouse_wheel_callbacks.append(_wheel_callback(viewer_ref, store_ref))
    yield_viewer_wheel(viewer, _scheme_takes_wheel)
    highlight_hovered_points(layer, lambda: _in_scheme(layer))
    event_bus(viewer).subscribe_layer(layer, ("mode",), lambda event: _keep_scheme(event.layer), owner=layer)
    # napari rewrites a layer's help (its mode keys) after every mode change, and shows the
    # active layer's in the status bar: put the scheme's back each time
    layer_ref = weakref.ref(layer)
    layer.events.help.connect(lambda event: _keep_help(layer_ref(), viewer_ref()))
    _keep_scheme(layer)


def _keep_help(layer, viewer) -> None:
    if layer is None:
        return
    text = scheme_help()
    if layer.help != text:
        layer.help = text  # its event comes back here and stops: the text is the same
    if viewer is not None and unwrap(viewer.layers.selection.active) is layer:
        viewer.help = text


# ---------------------------------------------------------------------------- wheel
def _scheme_takes_wheel(viewer, event) -> bool:
    """Whether a wheel event belongs to the active keypoint layer's scheme (not to napari's viewer)."""
    layer = viewer.layers.selection.active
    if layer is None or not _in_scheme(layer):
        return False
    return input_preferences().resolve_pointer(wheel_chord(event.modifiers)) is not None


def _wheel_callback(viewer_ref: Callable, store_ref: Callable):
    progress = [0.0]  # a trackpad scrolls in fractions of a step

    def keypoint_wheel(layer: Points, event):
        if not _in_scheme(layer):
            return
        command = input_preferences().resolve_pointer(wheel_chord(event.modifiers))
        if command is None:
            return
        event.handled = True
        delta = float(event.delta[1])
        if command == "wheel.zoom":
            _zoom(viewer_ref(), event, delta)
        elif command == "wheel.keypoint":
            store = store_ref()
            if store is None:
                return
            progress[0] += float(np.clip(delta, -1, 1))  # at most one keypoint per event
            while abs(progress[0]) >= 1:
                if progress[0] > 0:  # wheel up: back through the keypoints
                    store.prev_keypoint()
                    progress[0] -= 1
                else:
                    store.next_keypoint()
                    progress[0] += 1

    return keypoint_wheel


def _zoom(viewer, event, delta: float) -> None:
    """Zoom in (wheel up) or out, keeping the point under the cursor where it is."""
    displayed = list(event.dims_displayed)
    if viewer is None or len(displayed) != 2 or not delta:
        return
    camera = viewer.scene.camera
    old = float(camera.zoom)
    new = old * _ZOOM_PER_STEP**delta
    cursor = np.asarray(event.position, dtype=float)[displayed]
    center = np.asarray(camera.center, dtype=float)
    center[-2:] = cursor + (center[-2:] - cursor) * (old / new)
    camera.zoom = new
    camera.center = tuple(center)


# ---------------------------------------------------------------------------- hover
def _hover(layer: Points, event) -> None:
    """Note the marker under the cursor, for the highlight."""
    if _in_scheme(layer) and not event.is_dragging:
        set_hovered(layer, _marker_at(layer, event))


# ------------------------------------------------------------------------- buttons
def _drag_callback(viewer_ref: Callable, store_ref: Callable):
    def mouse_scheme(layer: Points, event):
        if not _in_scheme(layer):
            return
        command = input_preferences().resolve_pointer(button_chord(event.button, event.modifiers))
        if command == "mouse.pan":
            yield from _pan(viewer_ref(), event)
        elif command == "mouse.add":
            yield from _add(layer, event)
        elif command in ("mouse.select", "mouse.select_toggle"):
            yield from _select(layer, event, toggle=command == "mouse.select_toggle")
        elif command == "mouse.move":
            yield from _move(layer, event)
        elif command == "mouse.delete":
            yield from _delete(layer, event, store_ref())

    return mouse_scheme


def _marker_at(layer: Points, event) -> int | None:
    """The index of the marker under the cursor, if any (on the frame shown)."""
    value = layer.get_value(
        event.position, view_direction=event.view_direction, dims_displayed=event.dims_displayed, world=True
    )
    return None if value is None else int(value)


def _drags(event, start: np.ndarray) -> bool:
    return np.linalg.norm(np.asarray(event.pos) - start) >= DRAG_PIXELS


def _consume_moves(event):
    """Let a gesture take the moves of its drag (napari's other callbacks leave them alone)."""
    while event.type == "mouse_move":
        event.handled = True
        yield


def _add(layer: Points, event):
    """Click: add the current keypoint there (a drag does nothing)."""
    start = np.asarray(event.pos)
    yield
    yield from _consume_moves(event)
    if not _drags(event, start):
        layer.add(layer.world_to_data(event.position))


def _select(layer: Points, event, *, toggle: bool):
    """Click: select a marker (toggle it), or clear the selection; drag: a selection box."""
    start = np.asarray(event.pos)
    marker = _marker_at(layer, event)
    corner = np.asarray(layer.world_to_data(event.position), dtype=float)
    displayed = list(event.dims_displayed)
    yield
    boxing = False
    while event.type == "mouse_move":
        boxing = boxing or _drags(event, start)
        if boxing:
            show_selection_box(layer, corner, layer.world_to_data(event.position), displayed)
        event.handled = True
        yield

    if boxing:
        clear_selection_box(layer)
        inside = _in_box(layer, corner, np.asarray(layer.world_to_data(event.position), dtype=float), displayed)
        layer.selected_data = set(layer.selected_data) | inside if toggle else inside
    elif marker is not None and toggle:
        layer.selected_data = set(layer.selected_data) ^ {marker}
    elif marker is not None:
        layer.selected_data = {_next_under(layer, corner, displayed, marker)}
    elif not toggle:
        layer.selected_data = set()


def _next_under(layer: Points, position: np.ndarray, displayed: list[int], top: int) -> int:
    """The marker a click selects: the top one, or -- when one marker under the cursor is
    already the selection -- the next one under the cursor, so stacked markers can be reached."""
    under = _markers_under(layer, position, displayed)
    selected = set(layer.selected_data)
    if len(under) > 1 and len(selected) == 1 and (current := next(iter(selected))) in under:
        return under[(under.index(current) + 1) % len(under)]
    return top


def _markers_under(layer: Points, position: np.ndarray, displayed: list[int]) -> list[int]:
    """The shown markers on the frame on screen that cover ``position`` (data coordinates), top first.

    A marker covers what lies within half its size of its centre; napari draws later
    markers over earlier ones, so the top one is the highest index.
    """
    data = np.asarray(layer.data, dtype=float)
    if not len(data):
        return []
    keep = np.asarray(layer.shown, dtype=bool).copy()
    for axis in range(data.shape[1]):
        if axis not in displayed:
            keep &= np.round(data[:, axis]) == np.round(position[axis])
    distance = np.linalg.norm(data[:, displayed] - np.asarray(position, dtype=float)[displayed], axis=1)
    keep &= distance <= np.asarray(layer.size, dtype=float) / 2
    return [int(i) for i in np.flatnonzero(keep)[::-1]]


def _in_box(layer: Points, corner_a: np.ndarray, corner_b: np.ndarray, displayed: list[int]) -> set[int]:
    """The shown markers on the frame on screen inside the box between two corners (data coordinates)."""
    data = np.asarray(layer.data, dtype=float)
    if not len(data):
        return set()
    keep = np.asarray(layer.shown, dtype=bool).copy()
    for axis in range(data.shape[1]):
        if axis in displayed:
            low, high = sorted((corner_a[axis], corner_b[axis]))
            keep &= (data[:, axis] >= low) & (data[:, axis] <= high)
        else:  # the frame (and any other sliced axis) on screen
            keep &= np.round(data[:, axis]) == np.round(corner_a[axis])
    return {int(i) for i in np.flatnonzero(keep)}


def _move(layer: Points, event):
    """Drag a marker, or the selection it belongs to (one edit, however long the drag)."""
    marker = _marker_at(layer, event)
    if marker is None:
        yield
        yield from _consume_moves(event)
        return
    if marker not in layer.selected_data:
        layer.selected_data = {marker}
    rows = np.fromiter(sorted(layer.selected_data), dtype=int)
    displayed = np.asarray(event.dims_displayed, dtype=int)
    grip = np.asarray(layer.world_to_data(event.position), dtype=float)[displayed]
    origin = np.asarray(layer.data, dtype=float)[np.ix_(rows, displayed)].copy()
    history = history_of(layer)
    with history.transaction() if history is not None else nullcontext():
        yield
        moved = False
        while event.type == "mouse_move":
            if not moved:  # listeners hear once that a move starts, and its end below
                layer.events.data(
                    value=layer.data, action=ActionType.CHANGING, data_indices=tuple(rows), vertex_indices=((),)
                )
                moved = True
            here = np.asarray(layer.world_to_data(event.position), dtype=float)[displayed]
            layer.data[np.ix_(rows, displayed)] = origin + (here - grip)  # in place, as napari moves points
            layer.refresh()
            event.handled = True
            yield
        if moved:
            layer.events.data(
                value=layer.data, action=ActionType.CHANGED, data_indices=tuple(rows), vertex_indices=((),)
            )


def _delete(layer: Points, event, store):
    """Click on a marker: delete it and make its keypoint the current one."""
    marker = _marker_at(layer, event)
    start = np.asarray(event.pos)
    yield
    yield from _consume_moves(event)
    if marker is None or _drags(event, start):
        return
    features = layer.features
    label = str(features["label"].iloc[marker]) if "label" in features else ""
    individual = features["id"].iloc[marker] if "id" in features else ""
    individual = (
        "" if individual is None or (isinstance(individual, float) and np.isnan(individual)) else str(individual)
    )
    layer.selected_data = {marker}
    layer.remove_selected()
    if store is not None:
        try:
            store.current_keypoint = Keypoint(label, individual)
        except Exception:
            logger.debug("Could not make %s/%s the current keypoint", label, individual, exc_info=True)


def _pan(viewer, event):
    """Drag: pan, keeping the point grabbed under the cursor."""
    grabbed = np.asarray(event.position, dtype=float)
    displayed = list(event.dims_displayed)
    yield
    while event.type == "mouse_move":
        if viewer is not None and len(displayed) == 2:
            delta = grabbed[displayed] - np.asarray(event.position, dtype=float)[displayed]
            center = np.asarray(viewer.scene.camera.center, dtype=float)
            center[-2:] += delta
            viewer.scene.camera.center = tuple(center)
        event.handled = True
        yield
