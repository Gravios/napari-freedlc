"""The event bus: publish typed events, subscribe by type, with owner-scoped lifetimes.

One bus per viewer (:func:`event_bus`), and one for the process (:func:`app_bus`) for
facts that belong to no viewer. A bus is a QObject with a single ``published``
signal, and every subscription is a small QObject connected to it. Qt then gives
**ordering and threading**: delivery is synchronous, in subscription order, when an
event is published on the GUI thread, and queued onto the GUI thread when a worker
publishes.

**Lifetimes.** A subscription holds its ``owner`` weakly and ends when the owner is
gone: a plain Python object (a layer) once it is garbage collected, a Qt object
(a widget) once its C++ side is deleted. The bus notices at the next delivery and
drops the subscription then, in ordinary code. Subscriptions are deliberately *not*
Qt children of their owner: that would run Python from inside Qt destructors,
which happen during Python's garbage collection when the owner is collected, and
PyQt6 crashes there. A handler that is a bound method of its owner is held weakly
too, so subscribing ``owner.refresh`` does not keep the owner alive.
:meth:`EventBus.cancel_owned` ends an owner's subscriptions at once (a widget about
to be deleted).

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

from .types import Event, LayerEdited

logger = logging.getLogger(__name__)

__all__ = ["EventBus", "Subscription", "app_bus", "event_bus", "unwrap"]

E = TypeVar("E", bound=Event)


def _qt_deleted(obj: Any) -> bool:
    """True if ``obj`` is a Qt object whose C++ side has been deleted."""
    if not isinstance(obj, QObject):
        return False
    try:
        obj.objectName()  # any call raises RuntimeError on a deleted wrapper, in every binding
    except RuntimeError:
        return True
    return False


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
        super().__init__(None)  # no Qt parent: the bus keeps it, the owner is watched weakly
        self.event_type = event_type
        if owner is not None and getattr(handler, "__self__", None) is owner:
            self._handler = weakref.WeakMethod(handler)  # owner.method: do not keep the owner alive
        else:
            self._handler = lambda: handler
        self.where = where
        self.debounce_ms = debounce_ms
        self._bus_ref = weakref.ref(bus)
        self._cancelled = False
        self._has_owner = owner is not None
        self.owner_ref = _weak_or_none(owner)
        self._pending: Event | None = None
        self._timer: QTimer | None = None
        if debounce_ms is not None:
            self._timer = QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.timeout.connect(self._flush)
        bus.published.connect(self._deliver)

    @property
    def handler(self) -> Callable[[Any], Any] | None:
        """The handler, or None once it was a method of an owner that is gone."""
        return self._handler()

    @property
    def active(self) -> bool:
        """Not cancelled, and the owner (if any) still exists."""
        if self._cancelled:
            return False
        if self._has_owner:
            owner = self.owner_ref()
            if owner is None or _qt_deleted(owner):
                return False
        return True

    def cancel(self) -> None:
        """Stop delivering. Safe to call more than once, and after the owner is gone."""
        if self._cancelled:
            return
        self._cancelled = True
        self._pending = None
        bus = self._bus_ref()
        if bus is not None:
            bus._subscriptions.pop(id(self), None)
            try:
                bus.published.disconnect(self._deliver)
            except (RuntimeError, TypeError):
                pass
        if self._timer is not None:
            try:
                self._timer.stop()
            except RuntimeError:
                pass

    # ------------------------------------------------------------------ delivery
    def _deliver(self, event: Event) -> None:
        if self._cancelled or not isinstance(event, self.event_type):
            return
        if not self.active:  # the owner went away since the last event
            self.cancel()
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
        if event is None or self._cancelled:
            return
        if not self.active:
            self.cancel()
            return
        self._call(event)

    def _call(self, event: Event) -> None:
        handler = self.handler
        if handler is None:
            self.cancel()
            return
        try:
            handler(event)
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
        self.adapter = None  # a viewer's bus gets its NapariEventAdapter here (see event_bus)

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

    def subscribe_layer(
        self,
        layer: Any,
        kinds: tuple[str, ...],
        handler: Callable[[LayerEdited], Any],
        *,
        owner: Any = None,
        where: Callable[[LayerEdited], bool] | None = None,
        debounce_ms: int | None = None,
    ) -> Subscription:
        """Call ``handler`` for these ``kinds`` of :class:`LayerEdited` of one ``layer``.

        The adapter is asked to watch those kinds. The layer is held weakly: following a
        layer does not keep it alive, and once it is gone nothing more is delivered.
        """
        if self.adapter is None:
            raise RuntimeError("this bus has no napari adapter: subscribe_layer needs a viewer's bus")
        self.adapter.watch_layer(layer, kinds=tuple(kinds))
        layer_ref = weakref.ref(unwrap(layer))
        wanted = frozenset(kinds)

        def accept(event: LayerEdited) -> bool:
            return event.kind in wanted and event.layer is layer_ref() and (where is None or where(event))

        return self.subscribe(LayerEdited, handler, owner=owner, where=accept, debounce_ms=debounce_ms)

    def subscriptions(self) -> list[Subscription]:
        """The live subscriptions; ones whose owner is gone are dropped here."""
        live = []
        for subscription in list(self._subscriptions.values()):
            if subscription.active:
                live.append(subscription)
            else:
                subscription.cancel()
        return live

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
_app_bus: EventBus | None = None


def app_bus() -> EventBus:
    """The process-wide bus, for facts that belong to no viewer (the keyboard shortcuts)."""
    global _app_bus
    if _app_bus is None:
        _app_bus = EventBus()
    return _app_bus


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
