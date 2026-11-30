"""The FreeDLC mouse scheme for keypoint layers: label, select, move and delete without modes.

A keypoint layer is labeled in one state:

==========================  ======================================================
Alt + left click            add the current keypoint there, on a marker too
                            (the labeling mode applies)
left click on a marker      select it (with Shift: add it to / take it out of the
                            selection)
left click elsewhere        clear the selection (as Escape does)
left drag                   selection box: select the markers in it (Shift: add)
right drag on a marker      move it -- or the whole selection, if it is selected
middle click on a marker    delete it, and make its bodypart (and individual) the
                            current keypoint, to place it again with Alt + click
Ctrl + left drag            pan (Ctrl or Cmd on macOS)
scroll wheel                next (down) / previous (up) keypoint to label
Ctrl + scroll wheel         zoom, about the cursor
==========================  ======================================================

The marker under the cursor is highlighted, so it is clear which one a click, drag
or middle click will take. A drag is one step of the viewer's edit history
(:mod:`napari_deeplabcut.core.edit_history`).

Underneath, the layer is in napari's pan/zoom mode with mouse panning and zooming
off (napari pans on any left drag in that mode, zooms on a right drag, and zooms on
the plain wheel -- and a trackpad pinch, which therefore does not zoom here); the
plugin's drag and wheel callbacks do the rest. napari's other modes (add, select,
transform) are not used: their buttons are hidden
(``napari_compat.points_layer.apply_points_layer_ui_tweaks``), and a layer put in one -- by
napari's keys 2, 3, 5 or from code -- is put back.

The selection box, picking the marker under the cursor and moving markers use the
helpers napari's own ``select`` binding uses (``Points._get_value_``,
``_set_drag_start``, ``_move``, ``_select_points_from_drag``); they are present from
napari 0.6.6, the oldest the plugin supports, to 0.8.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from contextlib import nullcontext

import numpy as np
from napari.components._viewer_mouse_bindings import dims_scroll
from napari.layers import Points
from napari.layers.base import ActionType
from napari.layers.points._points_mouse_bindings import (
    DRAG_DIST_THRESHOLD,
    _select_points_from_drag,
    _toggle_selected,
    _update_drag_vectors_from_event,
)

from napari_deeplabcut.core.edit_history import history_of
from napari_deeplabcut.events import event_bus, unwrap

logger = logging.getLogger(__name__)

__all__ = ["SCHEME_MODE", "install_mouse_scheme"]

#: the napari mode the scheme works in (its drag callback does nothing)
SCHEME_MODE = "pan_zoom"
_CURSOR = "crosshair"
#: Ctrl; on macOS Qt reports Cmd as Control and the Ctrl key as Meta, so either pans
_PAN_MODIFIERS = frozenset({"Control", "Meta"})
#: Alt (Option on macOS) adds a keypoint
_ADD_MODIFIER = "Alt"

_installed: weakref.WeakSet = weakref.WeakSet()


def _keep_scheme(layer: Points) -> None:
    """Put ``layer`` (back) in the scheme's mode, with mouse panning off and the labeling cursor.

    napari turns mouse panning on, and sets its cursor, whenever the mode is set.
    """
    if str(layer.mode) != SCHEME_MODE:
        layer.mode = SCHEME_MODE
    layer.mouse_pan = False
    layer.mouse_zoom = False  # the wheel picks keypoints; Ctrl + wheel zooms (_wheel_callback)
    layer.cursor = _CURSOR


def install_mouse_scheme(layer: Points, *, viewer, store=None) -> None:
    """Label ``layer`` with the scheme (once): its drag callback, and the layer kept in its mode.

    ``store`` is the layer's :class:`~napari_deeplabcut.core.keypoints.KeypointStore`,
    whose current keypoint a middle click sets.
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
    _keep_ctrl_wheel_for_keypoints(viewer)
    _highlight_hovered_marker(layer)
    event_bus(viewer).subscribe_layer(layer, ("mode",), lambda event: _keep_scheme(event.layer), owner=layer)
    _keep_scheme(layer)


def _keep_ctrl_wheel_for_keypoints(viewer) -> None:
    """Stop napari's Ctrl + wheel frame scrolling while a keypoint layer is labeled with the scheme (it zooms).

    napari runs the viewer's wheel callbacks before the active layer's, and its
    ``dims_scroll`` does not look at ``event.handled``, so it is replaced in the
    viewer's callbacks by one that leaves Ctrl + wheel to the layer.
    """
    callbacks = unwrap(viewer).mouse_wheel_callbacks  # a plugin's viewer is a proxy
    if _dims_scroll_unless_labeling in callbacks:
        return
    for i, callback in enumerate(callbacks):
        if callback is dims_scroll:
            callbacks[i] = _dims_scroll_unless_labeling
            return
    logger.debug("napari's dims_scroll is not among the viewer's wheel callbacks; Ctrl + wheel may also scroll")


def _dims_scroll_unless_labeling(viewer, event):
    layer = viewer.layers.selection.active
    if layer is not None and layer in _installed and str(layer.mode) == SCHEME_MODE:
        return None
    return dims_scroll(viewer, event)


#: how much one wheel step zooms: vispy's own rate (a factor of 1.007 per 1/30 step)
_ZOOM_PER_STEP = 1.007**30


def _wheel_callback(viewer_ref: Callable, store_ref: Callable):
    progress = [0.0]  # a trackpad scrolls in fractions of a step

    def keypoint_wheel(layer: Points, event):
        if str(layer.mode) != SCHEME_MODE:
            return
        modifiers = set(event.modifiers)
        delta = float(event.delta[1])
        if modifiers & _PAN_MODIFIERS:
            event.handled = True
            _zoom(viewer_ref(), event, delta)
            return
        if modifiers:  # Shift, Alt: napari's
            return
        event.handled = True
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
    camera = viewer.camera
    old = float(camera.zoom)
    new = old * _ZOOM_PER_STEP**delta
    cursor = np.asarray(event.position, dtype=float)[displayed]
    center = np.asarray(camera.center, dtype=float)
    center[-2:] = cursor + (center[-2:] - cursor) * (old / new)
    camera.zoom = new
    camera.center = tuple(center)


def _hover(layer: Points, event) -> None:
    """Note the marker under the cursor, for the highlight."""
    if str(layer.mode) != SCHEME_MODE or event.is_dragging:
        return
    marker = _marker_at(layer, event)
    if marker != layer._value:
        layer._value = marker
        layer._set_highlight()


def _highlight_hovered_marker(layer: Points) -> None:
    """Have napari's highlight include the marker under the cursor, which it does only in select mode."""
    native = layer._set_highlight

    def set_highlight(force: bool = False) -> None:
        native(force=force)
        hovered = layer._value
        if hovered is None or layer._is_selecting or not layer._highlight_visible:
            return
        if str(layer.mode) != SCHEME_MODE:
            return
        shown = np.asarray(layer._indices_view)
        positions = np.flatnonzero(shown == hovered)
        if not positions.size or int(positions[0]) in layer._highlight_index:
            return
        layer._highlight_index = sorted([*layer._highlight_index, int(positions[0])])
        layer.events.highlight()

    layer._set_highlight = set_highlight


def _drag_callback(viewer_ref: Callable, store_ref: Callable):
    def mouse_scheme(layer: Points, event):
        if str(layer.mode) != SCHEME_MODE:
            return
        button, modifiers = event.button, set(event.modifiers)
        if button == 1 and modifiers & _PAN_MODIFIERS:
            yield from _pan(viewer_ref(), event)
        elif button == 1:
            yield from _left(layer, event, toggle="Shift" in modifiers, add=_ADD_MODIFIER in modifiers)
        elif button == 2:
            yield from _move(layer, event)
        elif button == 3:
            yield from _delete(layer, event, store_ref())

    return mouse_scheme


def _marker_at(layer: Points, event) -> int | None:
    """The index of the marker under the cursor, if any (on the frame shown)."""
    return layer._get_value_(
        position=event.position, view_direction=event.view_direction, dims_displayed=event.dims_displayed, world=True
    )


def _drags(event, start: np.ndarray) -> bool:
    return np.linalg.norm(np.asarray(event.pos) - start) >= DRAG_DIST_THRESHOLD


def _left(layer: Points, event, *, toggle: bool, add: bool):
    """Click: select a marker or clear the selection; with Alt, add; drag: selection box."""
    start = np.asarray(event.pos)
    marker = _marker_at(layer, event)
    corner = layer.world_to_data(event.position)
    yield
    boxing = False
    while event.type == "mouse_move":
        boxing = boxing or (not add and _drags(event, start))
        if boxing:
            displayed = layer._slice_input.displayed
            coordinates = layer.world_to_data(event.position)
            layer._is_selecting = True
            layer._drag_box = np.array([[corner[i] for i in displayed], [coordinates[i] for i in displayed]])
            _update_drag_vectors_from_event(layer=layer, event=event)
            layer._set_highlight()
        event.handled = True
        yield

    if boxing:
        layer._is_selecting = False
        _select_points_from_drag(layer=layer, modify_selection=toggle, n_display=len(event.dims_displayed))
        layer._drag_box = layer._drag_normal = layer._drag_up = None
        layer._set_highlight(force=True)
    elif add:
        if not _drags(event, start):  # an Alt drag does nothing
            layer.add(layer.world_to_data(event.position))
    elif marker is not None:
        layer.selected_data = _toggle_selected(layer.selected_data, marker) if toggle else {marker}
        layer._set_highlight()
    elif not toggle:
        layer.selected_data = set()
        layer._set_highlight()


def _move(layer: Points, event):
    """Right drag on a marker: move it, or the selection it belongs to."""
    marker = _marker_at(layer, event)
    if marker is None:
        yield
        while event.type == "mouse_move":
            event.handled = True
            yield
        return
    if marker not in layer.selected_data:
        layer.selected_data = {marker}
        layer._set_highlight()
    indices = set(layer.selected_data)
    layer._set_drag_start(indices, layer.world_to_data(event.position))
    history = history_of(layer)
    with history.transaction() if history is not None else nullcontext():
        yield
        moving = False
        coordinates = None
        while event.type == "mouse_move":
            coordinates = layer.world_to_data(event.position)
            if not moving:  # tell listeners once that a move starts; they hear the end below
                layer.events.data(
                    value=layer.data, action=ActionType.CHANGING, data_indices=tuple(indices), vertex_indices=((),)
                )
                moving = True
            with layer.events.data.blocker():
                layer._move(indices, coordinates)
            event.handled = True
            yield
        if moving:
            layer._move(indices, coordinates)
        layer._drag_start = None


def _delete(layer: Points, event, store):
    """Middle click on a marker: delete it and make its keypoint the current one."""
    marker = _marker_at(layer, event)
    start = np.asarray(event.pos)
    yield
    while event.type == "mouse_move":
        event.handled = True
        yield
    if marker is None or _drags(event, start):
        return
    label = str(np.asarray(layer.properties["label"], dtype=object)[marker])
    individual = str(np.asarray(layer.properties.get("id", [""] * len(layer.data)), dtype=object)[marker])
    layer.selected_data = {marker}
    layer.remove_selected()
    if store is not None:
        from napari_deeplabcut.core.keypoints import Keypoint

        try:
            store.current_keypoint = Keypoint(label, individual)
        except Exception:
            logger.debug("Could not make %s/%s the current keypoint", label, individual, exc_info=True)


def _pan(viewer, event):
    """Ctrl + left drag: pan, keeping the point grabbed under the cursor."""
    grabbed = np.asarray(event.position, dtype=float)
    displayed = list(event.dims_displayed)
    yield
    while event.type == "mouse_move":
        if viewer is not None and len(displayed) == 2:
            delta = grabbed[displayed] - np.asarray(event.position, dtype=float)[displayed]
            center = np.asarray(viewer.camera.center, dtype=float)
            center[-2:] += delta
            viewer.camera.center = tuple(center)
        event.handled = True
        yield
