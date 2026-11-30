"""The event bus and the napari adapter."""

from __future__ import annotations

import gc
import threading

import numpy as np
import pytest
from qtpy.QtCore import QObject, QThread
from qtpy.QtWidgets import QApplication, QWidget

from napari_deeplabcut.events import (
    ActiveLayerChanged,
    Event,
    EventBus,
    FrameChanged,
    FrameRangeChanged,
    KeybindingsChanged,
    LayerEdited,
    LayerInserted,
    LayerRemoved,
    SessionConflict,
    ThemeChanged,
    VideoContextChanged,
    app_bus,
    event_bus,
    unwrap,
)


@pytest.fixture
def bus(qapp):
    return EventBus()


def test_handlers_get_their_event_type_and_its_subclasses(bus):
    frames, everything = [], []
    bus.subscribe(FrameChanged, frames.append)
    bus.subscribe(Event, everything.append)
    bus.publish(FrameChanged(step=(3, 0)))
    bus.publish(VideoContextChanged())
    assert [e.frame for e in frames] == [3]
    assert [type(e) for e in everything] == [FrameChanged, VideoContextChanged]
    with pytest.raises(TypeError):
        bus.publish("not an event")


def test_delivery_follows_subscription_order_and_filters(bus):
    seen = []
    bus.subscribe(FrameChanged, lambda e: seen.append(("first", e.frame)))
    bus.subscribe(FrameChanged, lambda e: seen.append(("odd", e.frame)), where=lambda e: e.frame % 2)
    bus.subscribe(FrameChanged, lambda e: seen.append(("last", e.frame)))
    bus.publish(FrameChanged(step=(1,)))
    bus.publish(FrameChanged(step=(2,)))
    assert seen == [("first", 1), ("odd", 1), ("last", 1), ("first", 2), ("last", 2)]


def test_a_debounced_handler_sees_only_the_last_event_of_a_burst(bus, qtbot):
    seen = []
    bus.subscribe(FrameChanged, seen.append, debounce_ms=30)
    for frame in range(5):
        bus.publish(FrameChanged(step=(frame,)))
    assert seen == []
    qtbot.waitUntil(lambda: len(seen) == 1, timeout=1000)
    qtbot.wait(60)
    assert [e.frame for e in seen] == [4]


def test_a_widget_owned_subscription_ends_with_the_widget(bus, qtbot):
    seen = []
    widget = QWidget()
    subscription = bus.subscribe(FrameChanged, seen.append, owner=widget)
    assert subscription.parent() is None  # not a Qt child: no Python runs in Qt destructors
    bus.publish(FrameChanged(step=(1,)))
    widget.deleteLater()
    qtbot.waitUntil(lambda: not subscription.active, timeout=1000)  # the C++ side is gone
    bus.publish(FrameChanged(step=(2,)))
    assert [e.frame for e in seen] == [1] and bus.subscriptions() == []


def test_collecting_many_owners_mid_run_is_safe(bus, qtbot):
    """Owners collected by the garbage collector (as test-scoped managers are) leave
    nothing behind that runs later; PyQt6 crashed when subscriptions were Qt children."""
    import gc as _gc

    seen = []
    for _ in range(200):
        owner = QObject()
        owner.cycle = owner  # reachable only through a cycle: freed by the cyclic collector
        bus.subscribe(FrameChanged, seen.append, owner=owner, debounce_ms=5)
        del owner
    _gc.collect()
    bus.publish(FrameChanged(step=(1,)))
    qtbot.wait(30)
    assert seen == [] and bus.subscriptions() == []


def test_an_object_owned_subscription_ends_when_the_object_is_collected(bus):
    seen = []

    class Layer:
        pass

    layer = Layer()
    bus.subscribe(FrameChanged, seen.append, owner=layer)
    bus.publish(FrameChanged(step=(1,)))
    del layer
    gc.collect()
    bus.publish(FrameChanged(step=(2,)))
    assert [e.frame for e in seen] == [1]


def test_cancel_and_cancel_owned(bus):
    seen = []
    owner = QObject()
    a = bus.subscribe(FrameChanged, seen.append, owner=owner)
    bus.subscribe(SessionConflict, seen.append, owner=owner)
    b = bus.subscribe(FrameChanged, seen.append)
    assert bus.cancel_owned(owner) == 2 and not a.active
    b.cancel()
    b.cancel()  # twice is fine
    bus.publish(FrameChanged(step=(1,)))
    bus.publish(SessionConflict(reason="x"))
    assert seen == [] and bus.subscriptions() == []


def test_a_failing_handler_is_logged_and_the_others_still_run(bus, caplog, monkeypatch):
    monkeypatch.setattr(EventBus, "raise_errors", False)
    seen = []

    def broken(event):
        raise RuntimeError("boom")

    bus.subscribe(FrameChanged, broken)
    bus.subscribe(FrameChanged, seen.append)
    bus.publish(FrameChanged(step=(1,)))
    assert len(seen) == 1 and "boom" in caplog.text


def test_an_event_published_on_a_worker_thread_is_handled_on_the_gui_thread(bus, qtbot):
    threads = []
    bus.subscribe(SessionConflict, lambda e: threads.append(QThread.currentThread()))
    worker = threading.Thread(target=lambda: bus.publish(SessionConflict(reason="from a worker")))
    worker.start()
    worker.join()
    qtbot.waitUntil(lambda: bool(threads), timeout=1000)
    assert threads == [QApplication.instance().thread()]


# ------------------------------------------------------------------------------ adapter
def test_the_adapter_publishes_viewer_facts(viewer, qtbot):
    bus = event_bus(viewer)
    assert event_bus(viewer) is bus and event_bus(unwrap(viewer)) is bus  # proxy and viewer share it
    seen = []
    bus.subscribe(Event, seen.append)
    image = viewer.add_image(np.zeros((5, 8, 8)), name="frames")
    viewer.dims.set_current_step(0, 3)
    viewer.layers.selection.active = image
    viewer.layers.remove(image)
    kinds = [type(e) for e in seen]
    assert LayerInserted in kinds and LayerRemoved in kinds and ActiveLayerChanged in kinds
    inserted = next(e for e in seen if isinstance(e, LayerInserted))
    assert inserted.layer is unwrap(image) and inserted.value is unwrap(image)  # the real layer, not a proxy
    assert any(isinstance(e, FrameChanged) and e.frame == 3 for e in seen)


def test_watched_layers_report_edits_until_they_are_removed(viewer, qtbot):
    bus = event_bus(viewer)
    edits = []
    bus.subscribe(LayerEdited, edits.append)
    layer = viewer.add_points(np.zeros((2, 3)), name="pts")
    bus.adapter.watch_layer(layer)
    bus.adapter.watch_layer(layer)  # once only
    layer.add(np.array([0, 1.0, 1.0]))
    data = [e for e in edits if e.kind == "data"]
    assert data and data[-1].finished and any(not e.finished for e in data)  # "adding" then "added"
    assert all(e.layer is unwrap(layer) for e in edits)

    viewer.layers.remove(layer)
    assert not bus.adapter.is_watching(layer)
    edits.clear()
    layer.data = np.zeros((1, 3))
    assert edits == []


def test_a_handler_that_is_its_owners_method_does_not_keep_it_alive(bus):
    class Owner:
        def __init__(self):
            self.seen = []

        def on_frame(self, event):
            self.seen.append(event.frame)

    owner = Owner()
    subscription = bus.subscribe(FrameChanged, owner.on_frame, owner=owner)
    bus.publish(FrameChanged(step=(1,)))
    assert owner.seen == [1]
    del owner
    gc.collect()
    assert subscription.handler is None and not subscription.active
    bus.publish(FrameChanged(step=(2,)))
    assert subscription not in bus.subscriptions()


def test_the_app_bus_is_one_bus_for_the_process(qapp):
    seen = []
    owner = QObject()
    app_bus().subscribe(KeybindingsChanged, seen.append, owner=owner)
    assert app_bus() is app_bus()
    app_bus().publish(KeybindingsChanged())
    assert len(seen) == 1
    app_bus().cancel_owned(owner)


def test_the_adapter_publishes_frame_range_and_theme(viewer, qtbot):
    bus = event_bus(viewer)
    seen = []
    bus.subscribe(Event, seen.append)
    viewer.add_image(np.zeros((7, 8, 8)), name="frames")
    ranges = [e for e in seen if isinstance(e, FrameRangeChanged)]
    assert ranges and ranges[-1].ranges[0][1] == 6  # frames 0..6
    viewer.theme = "light" if viewer.theme != "light" else "dark"
    assert [e.theme for e in seen if isinstance(e, ThemeChanged)] == [viewer.theme]


def test_watching_more_kinds_adds_to_what_a_layer_reports(make_napari_viewer_proxy, qtbot):
    viewer = make_napari_viewer_proxy()  # no Keypoint controls: nothing else watches the layer
    bus = event_bus(viewer)
    edits = []
    bus.subscribe(LayerEdited, edits.append)
    layer = viewer.add_points(np.zeros((3, 3)), name="pts")
    bus.adapter.watch_layer(layer, kinds=("selection",))
    assert bus.adapter.is_watching(layer, "selection") and not bus.adapter.is_watching(layer, "data")
    bus.adapter.watch_layer(layer, kinds=("data", "selection"))  # selection once only
    assert bus.adapter.is_watching(layer, "data")

    layer.selected_data = {0, 1}
    layer.selected_data = set()  # clearing reports too
    assert [e.kind for e in edits] == ["selection", "selection"] and all(e.finished for e in edits)
    with pytest.raises(ValueError, match="unknown"):
        bus.adapter.watch_layer(layer, kinds=("colour",))


def test_subscribe_layer_follows_one_layer_only(viewer, qtbot):
    bus = event_bus(viewer)
    seen = []
    mine = viewer.add_points(np.zeros((2, 3)), name="mine")
    other = viewer.add_points(np.zeros((2, 3)), name="other")
    subscription = bus.subscribe_layer(mine, ("selection",), seen.append)
    assert bus.adapter.is_watching(mine, "selection")
    bus.adapter.watch_layer(other, kinds=("selection",))
    other.selected_data = {0}
    mine.selected_data = {1}
    mine.data = np.zeros((3, 3))  # a kind it did not ask for
    assert [(e.kind, e.layer.name) for e in seen] == [("selection", "mine")]
    subscription.cancel()

    with pytest.raises(RuntimeError, match="adapter"):
        EventBus().subscribe_layer(other, ("data",), seen.append)  # not a viewer's bus
