"""The plugin's event system: typed events on a per-viewer bus.

- :mod:`.types`: the events, frozen dataclasses stating what happened.
- :mod:`.bus`: :class:`EventBus`, :func:`event_bus` (per viewer) and :func:`app_bus`
  (process-wide): publish and subscribe with owner-scoped lifetimes, filters and
  debouncing.
- :mod:`.adapter`: :class:`NapariEventAdapter`, the one place that listens to napari.

Typical use in a widget::

    bus = event_bus(viewer)
    bus.subscribe(FrameChanged, self._on_frame, owner=self)
    bus.subscribe(LayerEdited, self._refresh, owner=self, debounce_ms=100,
                  where=lambda e: e.finished and e.kind == "data" and e.layer is viewer.layers.selection.active)
    bus.subscribe_layer(layer, ("selection",), self._on_selection, owner=self)  # one layer

A ``LayerEdited`` subscriber names the kinds it wants: other widgets may have asked the
adapter to watch more kinds of the same layer.
"""

from .adapter import DEFAULT_LAYER_KINDS, LAYER_KINDS, NapariEventAdapter
from .bus import EventBus, Subscription, app_bus, event_bus, unwrap
from .types import *  # noqa: F403
from .types import __all__ as _event_names

__all__ = [
    "EventBus",
    "Subscription",
    "NapariEventAdapter",
    "LAYER_KINDS",
    "DEFAULT_LAYER_KINDS",
    "app_bus",
    "event_bus",
    "unwrap",
    *_event_names,
]
