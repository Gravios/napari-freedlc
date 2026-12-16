from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
from napari.layers import Points

import napari_deeplabcut.config.keybinds as keybinds


class DummyLayer:
    def __init__(self):
        self.bound = []

    def bind_key(self, key, callback, overwrite=False):
        self.bound.append(
            {
                "key": key,
                "callback": callback,
                "overwrite": overwrite,
            }
        )


def test_iter_shortcuts_returns_registry():
    shortcuts = tuple(keybinds.iter_shortcuts())
    expected = keybinds.SHORTCUTS + keybinds.MOUSE_SHORTCUTS
    if keybinds.TRACKING_SHORTCUTS_ENABLED:
        expected = expected + keybinds.TRACKING_SHORTCUTS

    assert shortcuts == expected
    assert keybinds.SHORTCUTS, "SHORTCUTS should not be empty"


def test_shortcuts_registry_points_layer_entries_have_callbacks():
    for spec in keybinds.SHORTCUTS:
        assert spec.keys
        assert spec.description
        assert spec.group
        assert spec.scope in {"points-layer", "global-points", "viewer"}

        if spec.scope == "points-layer":
            assert spec.get_callback is not None
            assert spec.action is not None


def test_shortcuts_registry_has_no_duplicate_keys_within_scope():
    seen = set()

    for spec in keybinds.SHORTCUTS:
        for key in spec.keys:
            item = (spec.scope, key)
            assert item not in seen, f"Duplicate shortcut declared for scope/key: {item}"
            seen.add(item)


def test_bind_each_key_binds_all_keys():
    layer = DummyLayer()

    def callback():
        return None

    keybinds._bind_each_key(layer, ("A", "B"), callback, overwrite=True)

    assert layer.bound == [
        {"key": "A", "callback": callback, "overwrite": True},
        {"key": "B", "callback": callback, "overwrite": True},
    ]


def test_install_points_layer_keybindings_binds_registry_declared_shortcuts():
    layer = DummyLayer()

    controls = SimpleNamespace(
        cycle_through_label_modes=object(),
        cycle_through_color_modes=object(),
    )
    store = SimpleNamespace(
        next_keypoint=object(),
        prev_keypoint=object(),
        _next_incomplete_frame=object(),
        _previous_incomplete_frame=object(),
    )

    keybinds.install_points_layer_keybindings(layer, controls, store)

    expected = []
    ctx = keybinds.BindingContext(controls=controls, store=store)

    for spec in keybinds.SHORTCUTS:
        if spec.scope != "points-layer":
            continue
        callback = spec.get_callback(ctx)
        for key in spec.keys:
            expected.append(
                {
                    "key": key,
                    "callback": callback,
                    "overwrite": True,  # the input preferences track and restore what they replace
                }
            )

    # napari's delete-selected-points on 1 is shadowed on keypoint layers
    expected.append({"key": "1", "callback": keybinds._nothing, "overwrite": True})

    def same_callbacks(bound):  # a closure is made anew on each install: compare its code
        # (bound with its errors reported: ui/errors.py wraps it)
        def code(callback):
            callback = inspect.unwrap(callback)
            return getattr(callback, "__code__", callback)

        return [{**b, "callback": code(b["callback"])} for b in bound]

    assert same_callbacks(layer.bound) == same_callbacks(expected)


def test_callback_resolvers_return_expected_methods():
    controls = SimpleNamespace(
        cycle_through_label_modes=object(),
        cycle_through_color_modes=object(),
    )
    store = SimpleNamespace(
        next_keypoint=object(),
        prev_keypoint=object(),
        _next_incomplete_frame=object(),
        _previous_incomplete_frame=object(),
    )
    ctx = keybinds.BindingContext(controls=controls, store=store)

    assert keybinds._cycle_label_mode(ctx) is controls.cycle_through_label_modes
    assert keybinds._cycle_color_mode(ctx) is controls.cycle_through_color_modes
    assert keybinds._next_keypoint(ctx) is store.next_keypoint
    assert keybinds._prev_keypoint(ctx) is store.prev_keypoint
    assert keybinds._jump_unlabeled_frame(ctx) is store._next_incomplete_frame
    assert keybinds._jump_unlabeled_frame_back(ctx) is store._previous_incomplete_frame


def test_toggle_edge_color_shows_and_hides_the_plugins_borders():
    layer = Points(np.zeros((2, 3)), border_width=0, border_width_is_relative=False)  # as the plugin's layers
    keybinds.toggle_edge_color(layer)
    np.testing.assert_array_equal(layer.border_width, [2, 2])
    keybinds.toggle_edge_color(layer)
    np.testing.assert_array_equal(layer.border_width, [0, 0])


def test_toggle_edge_color_restores_the_widths_it_hid():
    layer = Points(np.zeros((3, 3)))  # napari's defaults: relative float widths
    before = np.array(layer.border_width)
    assert before.dtype.kind == "f" and np.all(before > 0)
    keybinds.toggle_edge_color(layer)
    np.testing.assert_array_equal(layer.border_width, 0)
    keybinds.toggle_edge_color(layer)
    np.testing.assert_allclose(layer.border_width, before)


def test_toggle_edge_color_gives_points_added_while_hidden_the_widest_border():
    layer = Points(np.zeros((2, 3)), border_width=[0.15, 0.3])
    keybinds.toggle_edge_color(layer)
    layer.add([[1, 1, 1]])
    keybinds.toggle_edge_color(layer)
    np.testing.assert_allclose(layer.border_width, [0.3, 0.3, 0.3])


def test_toggle_edge_color_keeps_the_widths_of_selected_points():
    layer = Points(np.zeros((3, 3)), border_width=[0.1, 0.2, 0.3])
    layer.selected_data = {0}
    keybinds.toggle_edge_color(layer)
    keybinds.toggle_edge_color(layer)
    np.testing.assert_allclose(layer.border_width, [0.1, 0.2, 0.3])


def test_toggle_edge_color_on_a_relative_layer_without_borders_uses_a_tenth():
    layer = Points(np.zeros((2, 3)), border_width=0)
    assert layer.border_width_is_relative
    keybinds.toggle_edge_color(layer)
    np.testing.assert_allclose(layer.border_width, [0.1, 0.1])


def test_install_global_points_keybindings_installs_once(monkeypatch):
    calls = []

    class DummyPoints:
        @staticmethod
        def bind_key(key, callback, overwrite=False):
            calls.append(("bind_key", key, callback))

    monkeypatch.setattr(keybinds, "Points", DummyPoints)
    monkeypatch.setattr(keybinds, "_global_points_bindings_installed", False)

    keybinds.install_global_points_keybindings()
    first_calls = list(calls)

    keybinds.install_global_points_keybindings()
    second_calls = list(calls)

    assert first_calls, "Expected at least one global binding registration"
    assert second_calls == first_calls, "Second install should be a no-op"


def test_global_shortcuts_are_not_missing_install_support():
    """
    Help ensure all global shortcuts have corresponding installation code
    by asserting that all global actions are accounted for.
    """
    global_actions = {spec.action for spec in keybinds.SHORTCUTS if spec.scope == "global-points"}
    assert global_actions == {keybinds.ShortcutAction.TOGGLE_EDGE_COLOR}


def test_mouse_commands_are_chords_of_their_device_and_not_bound_as_keys():
    from napari_deeplabcut.config.chords import chord_device

    assert keybinds.MOUSE_SHORTCUTS
    for spec in keybinds.MOUSE_SHORTCUTS:
        assert spec.device in ("button", "wheel") and spec.get_callback is None
        assert all(chord_device(key) == spec.device for key in spec.keys), spec.id
    ids = [spec.id for spec in keybinds.MOUSE_SHORTCUTS]
    assert len(ids) == len(set(ids))


def test_paste_recolours_the_layer_through_keypoint_controls(monkeypatch):
    """Ctrl+V schedules a recolour of the pasted layer on Keypoint controls' colouring."""
    monkeypatch.setattr(keybinds, "paste", lambda layer, viewer: 2)
    scheduled = []
    controls = SimpleNamespace(coloring=SimpleNamespace(schedule=scheduled.append))
    viewer = SimpleNamespace(status="")
    layer = object()

    keybinds._paste(keybinds.BindingContext(controls=controls, store=None, viewer=viewer))(layer)

    assert scheduled == [layer]
    assert viewer.status == "Pasted 2 marker(s)"
