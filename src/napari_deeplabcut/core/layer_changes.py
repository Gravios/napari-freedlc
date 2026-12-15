"""The plugin's own layer additions and removals wait while napari changes the layer list.

napari changes its layer list in steps: it emits ``inserting``/``inserted`` or
``removing``/``removed`` (and the selection's ``active``) while it updates the canvas,
the dimension sliders and the layer controls. A layer added or removed by a listener
of those events -- the trails of a removed labels layer, the skeleton overlay, a
duplicate taken out -- changes the list in the middle of that, and napari's sliders get
out of step (``IndexError`` in ``qt_dims_slider``); from then on layers may not be
deleted. :func:`deferred_while_busy` puts such a change off to the next turn of the event loop
when napari is in the middle of one; otherwise it is made at once.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable

logger = logging.getLogger(__name__)

__all__ = ["deferred_while_busy", "layer_list_busy"]

_LIST_EVENTS = ("inserting", "inserted", "removing", "removed", "moving", "moved", "reordered", "changed")
_SELECTION_EVENTS = ("active", "changed", "_current")


def layer_list_busy(viewer) -> bool:
    """Whether napari is emitting one of the layer list's (or its selection's) events now."""
    layers = getattr(viewer, "layers", None)
    if layers is None:
        return False
    groups = ((layers.events, _LIST_EVENTS), (getattr(layers.selection, "events", None), _SELECTION_EVENTS))
    for group, names in groups:
        for name in names:
            emitter = getattr(group, name, None) if group is not None else None
            if emitter is not None and getattr(emitter, "_emitting", False):
                return True
    return False


def deferred_while_busy(viewer, change: Callable[[], object], *, what: str = "") -> bool:
    """When napari is changing the layer list, run ``change`` on the next event-loop turn and return True.

    Otherwise return False, and the caller makes its change now::

        def remove(self):
            if deferred_while_busy(self._viewer, self.remove):
                return
            self._viewer.layers.remove(self._layer)

    A deferred change that fails is logged (it runs from Qt's event loop, where nothing
    would show it).
    """
    if not layer_list_busy(viewer):
        return False
    from napari_deeplabcut.utils.qt_timers import later as defer

    viewer_ref = weakref.ref(viewer)

    def later() -> None:
        if viewer_ref() is None:
            return
        try:
            change()
        except Exception:
            logger.exception("deferred layer change failed: %s", what or change)

    logger.debug("layer list busy: %s runs on the next event-loop turn", what or change)
    defer(0, later)
    return True
