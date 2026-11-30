"""The plugin's event system: typed events on a per-viewer bus.

- :mod:`.types`: the events, frozen dataclasses stating what happened.
- :mod:`.bus`: :class:`EventBus` and :func:`event_bus`, publish and subscribe with
  owner-scoped lifetimes, filters and debouncing.
- :mod:`.adapter`: :class:`NapariEventAdapter`, the one place that listens to napari.

Typical use in a widget::

    bus = event_bus(viewer)
    bus.subscribe(FrameChanged, self._on_frame, owner=self)
    bus.subscribe(LayerEdited, self._refresh, owner=self, debounce_ms=100,
                  where=lambda e: e.finished and e.layer is viewer.layers.selection.active)
"""

from .adapter import NapariEventAdapter
from .bus import EventBus, Subscription, event_bus, unwrap
from .types import *  # noqa: F403
from .types import __all__ as _event_names

__all__ = ["EventBus", "Subscription", "NapariEventAdapter", "event_bus", "unwrap", *_event_names]
