"""The napari internals the mouse scheme (ui/mouse_scheme.py) needs, and nothing else.

napari (0.10) has public API for what the scheme does to data -- picking the point
under the cursor (``get_value``), moving points (``data``, ``refresh``, the ``data``
event), selecting (``selected_data``) -- but not for three things it draws or
intercepts:

- the **selection box**, which napari draws for a Points layer while its
  ``_is_selecting`` is set, from ``_drag_box``;
- the **hover highlight**, which napari shows only in its select mode: the hovered
  point (``_value``) is added to ``_highlight_index``, positions among the points on
  screen (``_view_indices``), after napari's own ``_set_highlight``;
- **Ctrl + wheel**, which napari's viewer callback ``dims_scroll`` turns into frame
  scrolling before a layer's wheel callbacks run, without looking at
  ``event.handled``.

When napari renames these, this module is the one place to change.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

from napari_deeplabcut.events import unwrap

logger = logging.getLogger(__name__)

__all__ = [
    "clear_selection_box",
    "highlight_hovered_points",
    "set_hovered",
    "show_selection_box",
    "yield_viewer_wheel",
]


# --------------------------------------------------------------------- selection box
def show_selection_box(layer, corner_a, corner_b, displayed) -> None:
    """Draw napari's selection box between two corners (data coordinates, all dims)."""
    layer._is_selecting = True
    layer._drag_box = np.array([[corner_a[i] for i in displayed], [corner_b[i] for i in displayed]])
    layer._set_highlight()


def clear_selection_box(layer) -> None:
    layer._is_selecting = False
    layer._drag_box = None
    layer._set_highlight(force=True)


# ------------------------------------------------------------------- hover highlight
def set_hovered(layer, index: int | None) -> None:
    """Make ``index`` (or no point) the hovered point, and redraw the highlight."""
    if index != layer._value:
        layer._value = index
        layer._set_highlight()


def highlight_hovered_points(layer, active: Callable[[], bool]) -> None:
    """Have napari's highlight include the hovered point while ``active()`` is true (in any mode)."""
    native = layer._set_highlight

    def set_highlight(force: bool = False) -> None:
        native(force=force)
        hovered = layer._value
        if hovered is None or layer._is_selecting or not layer._highlight_visible or not active():
            return
        positions = np.flatnonzero(np.asarray(layer._view_indices) == hovered)
        if not positions.size or int(positions[0]) in layer._highlight_index:
            return
        layer._highlight_index = sorted([*layer._highlight_index, int(positions[0])])
        layer.events.highlight()

    layer._set_highlight = set_highlight


# ---------------------------------------------------------------------------- wheel
def yield_viewer_wheel(viewer, layer_takes: Callable[[object, object], bool]) -> None:
    """Keep napari's viewer wheel callback (Ctrl + wheel: frames) off events a layer takes.

    ``layer_takes(viewer, event)`` decides, per event; napari's ``dims_scroll`` runs
    only when it is false. Installed once per viewer.
    """
    from napari.components._viewer_mouse_bindings import dims_scroll

    callbacks = unwrap(viewer).mouse_wheel_callbacks  # a plugin's viewer is a proxy
    if any(getattr(callback, "_ndlc_yields", False) for callback in callbacks):
        return

    def dims_scroll_unless_taken(viewer, event):
        if layer_takes(viewer, event):
            return None
        return dims_scroll(viewer, event)

    dims_scroll_unless_taken._ndlc_yields = True
    for i, callback in enumerate(callbacks):
        if callback is dims_scroll:
            callbacks[i] = dims_scroll_unless_taken
            return
    logger.debug("napari's dims_scroll is not among the viewer's wheel callbacks; nothing to yield")
