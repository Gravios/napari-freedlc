"""napari's emitters, translated into the plugin's events.

The adapter is the one place that connects to napari: the viewer's dims, layer list
and selection when it is created, and the data, properties and size of each layer
passed to :meth:`NapariEventAdapter.watch_layer`. Everything else subscribes to the
bus. A watched layer is released when it leaves the viewer.

Viewers without some emitter (test doubles) are tolerated: that event is simply not
published.
"""

from __future__ import annotations

import logging
import weakref
from typing import Any

from .types import ActiveLayerChanged, FrameChanged, LayerEdited, LayerInserted, LayerRemoved, LayersReordered

logger = logging.getLogger(__name__)

__all__ = ["NapariEventAdapter"]

_WATCHED_KINDS = ("data", "properties", "size")


def _emitter(root: Any, *path: str):
    obj = root
    for name in path:
        obj = getattr(obj, name, None)
        if obj is None:
            return None
    return obj if hasattr(obj, "connect") else None


class NapariEventAdapter:
    """Publishes viewer facts on ``bus``; see the module docstring."""

    def __init__(self, viewer: Any, bus: Any) -> None:
        self._viewer_ref = weakref.ref(viewer)
        self._bus = bus
        self._connections: list[tuple[Any, Any]] = []
        self._watched: dict[int, tuple[weakref.ref, list[tuple[Any, Any]]]] = {}

        # dims last, so napari's own handlers (slicing) have run when subscribers see the frame
        self._connect(_emitter(viewer, "dims", "events", "current_step"), self._on_step, position="last")
        self._connect(_emitter(viewer, "layers", "selection", "events", "active"), self._on_active)
        self._connect(_emitter(viewer, "layers", "events", "inserted"), self._on_inserted)
        self._connect(_emitter(viewer, "layers", "events", "removed"), self._on_removed)
        self._connect(_emitter(viewer, "layers", "events", "reordered"), self._on_reordered)

    def _connect(self, emitter, callback, **kwargs) -> None:
        if emitter is None:
            return
        emitter.connect(callback, **kwargs)
        self._connections.append((emitter, callback))

    def close(self) -> None:
        """Disconnect from napari (the viewer is closing)."""
        for layer_id in list(self._watched):
            self._unwatch(layer_id)
        for emitter, callback in self._connections:
            try:
                emitter.disconnect(callback)
            except Exception:
                pass
        self._connections.clear()

    # ------------------------------------------------------------------- viewer
    def _on_step(self, event) -> None:
        step = getattr(event, "value", None)
        if step is None:
            viewer = self._viewer_ref()
            step = getattr(getattr(viewer, "dims", None), "current_step", ()) if viewer is not None else ()
        self._bus.publish(FrameChanged(step=tuple(int(s) for s in step)))

    def _on_active(self, event) -> None:
        self._bus.publish(ActiveLayerChanged(layer=getattr(event, "value", None)))

    def _on_inserted(self, event) -> None:
        self._bus.publish(LayerInserted(layer=getattr(event, "value", None), index=getattr(event, "index", None)))

    def _on_removed(self, event) -> None:
        layer = getattr(event, "value", None)
        self._bus.publish(LayerRemoved(layer=layer, index=getattr(event, "index", None)))
        if layer is not None:
            self._unwatch(id(layer))  # after the subscribers had a last look at it

    def _on_reordered(self, event) -> None:
        self._bus.publish(LayersReordered())

    # ------------------------------------------------------------------- layers
    def watch_layer(self, layer: Any) -> None:
        """Publish :class:`LayerEdited` for ``layer``'s data, properties and size changes."""
        from .bus import unwrap

        layer = unwrap(layer)  # events carry the real layer; key on it
        if id(layer) in self._watched:
            return
        layer_ref = weakref.ref(layer)
        connections = []
        for kind in _WATCHED_KINDS:
            emitter = _emitter(layer, "events", kind)
            if emitter is None:
                continue
            callback = self._edit_callback(layer_ref, kind)
            emitter.connect(callback)
            connections.append((emitter, callback))
        key = id(layer)
        # a collected layer drops its entry (its emitters went with it)
        self._watched[key] = (weakref.ref(layer, lambda _ref: self._watched.pop(key, None)), connections)

    def _edit_callback(self, layer_ref: weakref.ref, kind: str):
        """The napari callback publishing ``LayerEdited(kind)`` for the layer behind ``layer_ref``.

        It holds the layer weakly, so watching does not keep a removed layer alive.
        """

        def callback(event) -> None:
            layer = layer_ref()
            if layer is None:
                return
            action = getattr(event, "action", None)
            action = None if action is None else str(getattr(action, "value", action))
            self._bus.publish(LayerEdited(layer=layer, kind=kind, action=action))

        return callback

    def is_watching(self, layer: Any) -> bool:
        from .bus import unwrap

        return id(unwrap(layer)) in self._watched

    def _unwatch(self, layer_id: int) -> None:
        entry = self._watched.pop(layer_id, None)
        if entry is None:
            return
        for emitter, callback in entry[1]:
            try:
                emitter.disconnect(callback)
            except Exception:
                pass
