"""The event bus: publish typed events, subscribe by type, with owner-scoped lifetimes.

One bus per viewer (:func:`event_bus`). It is a QObject with a single ``published``
signal, and every subscription is a small QObject connected to it. Qt then gives:

- **ordering and threading**: delivery is synchronous, in subscription order, when an
  event is published on the GUI thread, and queued onto the GUI thread when a worker
  publishes;
- **lifetimes**: a subscription owned by a widget is that widget's child, so it is
  destroyed, and disconnected, with the widget. A subscription owned by a plain
  Python object (a layer) ends when the object is garbage collected, or when
  :meth:`EventBus.cancel_owned` is called for it.

Options per subscription:

- ``where``: a predicate; the handler only sees events it accepts;
- ``debounce_ms``: deliver only the last event of a burst, that many milliseconds
  after the burst ends (one refresh for the data, properties and size events of a
  single added point).

A handler that raises is logged and does not stop delivery to the others. Tests set
:attr:`EventBus.raise_errors` so failures surface.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from typing import Any, TypeVar

from qtpy.QtCore import QObject, QTimer, Signal

from .types import Event

logger = logging.getLogger(__name__)

__all__ = ["EventBus", "Subscription", "event_bus", "unwrap"]

E = TypeVar("E", bound=Event)


class _State:
    """Liveness of a subscription, kept outside the QObject so it is safe to read after Qt deletes it."""

    __slots__ = ("active",)

    def __init__(self) -> None:
        self.active = True


class Subscription(QObject):
    """One handler for one event type on one bus. Cancel it with :meth:`cancel`."""

    def __init__(
        self,
        bus: EventBus,
        event_type: type[E],
        handler: Callable[[E], Any],
        *,
        owner: Any = None,
        where: Callable[[E], bool] | None = None,
        debounce_ms: int | None = None,
    ) -> None:
        super().__init__(owner if isinstance(owner, QObject) else None)
        self.event_type = event_type
        self.handler = handler
        self.where = where
        self.debounce_ms = debounce_ms
        self._bus_ref = weakref.ref(bus)
        self._state = state = _State()
        self._pending: Event | None = None
        self._timer: QTimer | None = None
        if debounce_ms is not None:
            self._timer = QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.timeout.connect(self._flush)

        bus.published.connect(self._deliver)
        token = id(self)
        subscriptions = bus._subscriptions

        def _forget(*_):  # the QObject is going away with its owner
            state.active = False
            subscriptions.pop(token, None)

        self.destroyed.connect(_forget)
        if owner is not None and not isinstance(owner, QObject):
            try:
                weakref.finalize(owner, self.cancel)
            except TypeError:  # not weak-referenceable: lives until cancelled
                pass
        self.owner_ref = _weak_or_none(owner)

    @property
    def active(self) -> bool:
        return self._state.active

    def cancel(self) -> None:
        """Stop delivering. Safe to call more than once, and after the owner is gone."""
        if not self._state.active:
            return
        self._state.active = False
        bus = self._bus_ref()
        if bus is not None:
            bus._subscriptions.pop(id(self), None)
            try:
                bus.published.disconnect(self._deliver)
            except (RuntimeError, TypeError):
                pass
        try:
            if self._timer is not None:
                self._timer.stop()
            self.deleteLater()
        except RuntimeError:  # already deleted on the Qt side
            pass

    # ------------------------------------------------------------------ delivery
    def _deliver(self, event: Event) -> None:
        if not self._state.active or not isinstance(event, self.event_type):
            return
        if self.where is not None:
            try:
                if not self.where(event):
                    return
            except Exception:
                self._report(event, "filter")
                return
        if self._timer is None:
            self._call(event)
        else:
            self._pending = event
            self._timer.start(self.debounce_ms)

    def _flush(self) -> None:
        event, self._pending = self._pending, None
        if event is not None and self._state.active:
            self._call(event)

    def _call(self, event: Event) -> None:
        try:
            self.handler(event)
        except Exception:
            self._report(event, "handler")

    def _report(self, event: Event, what: str) -> None:
        bus = self._bus_ref()
        if bus is not None and bus.raise_errors:
            raise
        logger.exception("Event %s %s %r failed for %r", type(event).__name__, what, self.handler, event)


class EventBus(QObject):
    """Typed publish/subscribe on Qt signals (see the module docstring)."""

    published = Signal(object)

    #: re-raise handler errors instead of logging them (tests)
    raise_errors = False

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._subscriptions: dict[int, Subscription] = {}  # keeps subscriptions without a Qt parent alive

    def publish(self, event: Event) -> None:
        if not isinstance(event, Event):
            raise TypeError(f"not an event: {event!r}")
        logger.debug("event %r", event)
        self.published.emit(event)

    def subscribe(
        self,
        event_type: type[E],
        handler: Callable[[E], Any],
        *,
        owner: Any = None,
        where: Callable[[E], bool] | None = None,
        debounce_ms: int | None = None,
    ) -> Subscription:
        """Call ``handler(event)`` for every published ``event_type`` (subclasses included).

        ``owner`` ties the subscription's lifetime to a widget or other object.
        """
        subscription = Subscription(self, event_type, handler, owner=owner, where=where, debounce_ms=debounce_ms)
        self._subscriptions[id(subscription)] = subscription
        return subscription

    def subscriptions(self) -> list[Subscription]:
        return [s for s in self._subscriptions.values() if s.active]

    def cancel_owned(self, owner: Any) -> int:
        """Cancel every subscription owned by ``owner``; return how many."""
        mine = [s for s in self.subscriptions() if s.owner_ref is not None and s.owner_ref() is owner]
        for subscription in mine:
            subscription.cancel()
        return len(mine)


def unwrap(obj: Any) -> Any:
    """The real object behind a napari ``PublicOnlyProxy`` (what plugins and tests may be handed)."""
    return getattr(obj, "__wrapped__", obj)


def _weak_or_none(obj: Any):
    if obj is None:
        return None
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda: obj


# ----------------------------------------------------------------------------- per viewer
_buses: dict[int, EventBus] = {}


def event_bus(viewer: Any) -> EventBus:
    """The bus of ``viewer``, created with its napari adapter on first use.

    The bus lives as long as the viewer object.
    """
    viewer = unwrap(viewer)  # a proxy and its viewer share one bus
    key = id(viewer)
    bus = _buses.get(key)
    if bus is None:
        from .adapter import NapariEventAdapter

        bus = EventBus()
        bus.adapter = NapariEventAdapter(viewer, bus)
        _buses[key] = bus
        try:
            weakref.finalize(viewer, _buses.pop, key, None)
        except TypeError:
            pass
    return bus
