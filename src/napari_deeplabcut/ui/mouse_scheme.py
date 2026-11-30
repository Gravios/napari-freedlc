"""The FreeDLC mouse scheme for keypoint layers: label, select, move and delete without modes.

With the scheme on (the default; Keypoint controls' **FreeDLC mouse** checkbox), a
keypoint layer is labeled in one state:

==========================  ======================================================
left click                  add the current keypoint (labeling mode applies)
left click on a marker      select it (with Shift: add it to / take it out of the
                            selection)
left drag                   selection box: select the markers in it (Shift: add)
right drag on a marker      move it -- or the whole selection, if it is selected
middle click on a marker    delete it, and make its bodypart (and individual) the
                            current keypoint, to place it again with a left click
Ctrl + left drag            pan (Ctrl or Cmd on macOS)
scroll wheel                zoom
==========================  ======================================================

Underneath, the layer is in napari's pan/zoom mode with mouse panning off (napari
pans on any left drag in that mode, and zooms on a right drag) and wheel zooming on;
one drag callback of the plugin does the rest. napari's own modes stay a key away:
2 (add) and 3 (select) behave as napari's, and 4 brings the scheme back.

The selection box, picking the marker under the cursor and moving markers use the
helpers napari's own ``select`` binding uses (``Points._get_value_``,
``_set_drag_start``, ``_move``, ``_select_points_from_drag``); they are present from
napari 0.6.6, the oldest the plugin supports, to 0.8.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable

import numpy as np
from napari.layers import Points
from napari.layers.base import ActionType
from napari.layers.points._points_mouse_bindings import (
    DRAG_DIST_THRESHOLD,
    _select_points_from_drag,
    _toggle_selected,
    _update_drag_vectors_from_event,
)

from napari_deeplabcut.config import settings
from napari_deeplabcut.events import event_bus

logger = logging.getLogger(__name__)

__all__ = ["SCHEME_MODE", "install_mouse_scheme", "apply_mouse_scheme", "in_scheme"]

#: the napari mode the scheme works in (its drag callback does nothing)
SCHEME_MODE = "pan_zoom"
_CURSOR = "crosshair"
#: Ctrl; on macOS Qt reports Cmd as Control and the Ctrl key as Meta, so either pans
_PAN_MODIFIERS = frozenset({"Control", "Meta"})

_installed: weakref.WeakSet = weakref.WeakSet()


def in_scheme(layer: Points) -> bool:
    """Whether ``layer`` is labeled with the scheme now: it is on, and the layer in its mode."""
    return settings.get_mouse_scheme_enabled() and str(layer.mode) == SCHEME_MODE


def apply_mouse_scheme(layer: Points, *, enter: bool = False) -> None:
    """Bring ``layer`` in line with the scheme setting.

    With the scheme on, a layer in the scheme's mode gets mouse panning off (napari
    turns it on with the mode) and the labeling cursor; ``enter`` first puts the layer
    in that mode. With it off, napari's pan/zoom behaviour is restored.
    """
    if settings.get_mouse_scheme_enabled():
        if enter and str(layer.mode) != SCHEME_MODE:
            layer.mode = SCHEME_MODE
        if str(layer.mode) == SCHEME_MODE:
            layer.mouse_pan = False
            layer.cursor = _CURSOR
    elif str(layer.mode) == SCHEME_MODE:
        layer.mouse_pan = True
        layer.cursor = "standard"


def install_mouse_scheme(layer: Points, *, viewer, store=None) -> None:
    """Add the scheme's drag callback to ``layer`` (once) and enter the scheme if it is on.

    ``store`` is the layer's :class:`~napari_deeplabcut.core.keypoints.KeypointStore`,
    whose current keypoint a middle click sets.
    """
    if layer in _installed:
        return
    _installed.add(layer)
    viewer_ref = weakref.ref(viewer)
    store_ref = weakref.ref(store) if store is not None else (lambda: None)
    layer.mouse_drag_callbacks.append(_drag_callback(viewer_ref, store_ref))
    # napari turns mouse panning back on whenever the mode is set: turn it off again
    event_bus(viewer).subscribe_layer(layer, ("mode",), lambda event: apply_mouse_scheme(event.layer), owner=layer)
    apply_mouse_scheme(layer, enter=True)


def _drag_callback(viewer_ref: Callable, store_ref: Callable):
    def mouse_scheme(layer: Points, event):
        if not in_scheme(layer):
            return
        button, modifiers = event.button, set(event.modifiers)
        if button == 1 and modifiers & _PAN_MODIFIERS:
            yield from _pan(viewer_ref(), event)
        elif button == 1:
            yield from _left(layer, event, toggle="Shift" in modifiers)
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


def _left(layer: Points, event, *, toggle: bool):
    """Click: add (empty spot) or select (marker); drag: selection box."""
    start = np.asarray(event.pos)
    marker = _marker_at(layer, event)
    corner = layer.world_to_data(event.position)
    yield
    boxing = False
    while event.type == "mouse_move":
        boxing = boxing or _drags(event, start)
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
    elif marker is not None:
        layer.selected_data = _toggle_selected(layer.selected_data, marker) if toggle else {marker}
        layer._set_highlight()
    elif not toggle:
        layer.add(layer.world_to_data(event.position))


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
