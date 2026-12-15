"""Input preferences: overrides, layouts, conflicts, and live rebinding."""

from __future__ import annotations

import gc
import inspect

import numpy as np
import pytest
from napari.layers import Points
from napari.utils.key_bindings import KeymapProvider, coerce_keybinding
from qtpy.QtCore import Qt

from napari_deeplabcut._tests.conftest import MemoryInputStore
from napari_deeplabcut.config import keybinds
from napari_deeplabcut.config.input_prefs import (
    Command,
    InputPreferences,
    Layout,
    canonical_key,
    export_layout,
    import_layout,
)


def _keys(provider) -> set[str]:
    return {str(k) for k in provider.keymap}


def test_keys_are_spelled_the_napari_way():
    assert canonical_key("Shift-Right") == canonical_key("Shift+Right") == "Shift+Right"
    assert canonical_key("d") == "D"
    with pytest.raises(ValueError):
        canonical_key("Shift+Nonsense")


def test_only_changes_from_the_defaults_are_stored_and_they_persist(input_prefs):
    prefs = input_prefs
    assert prefs.effective_keys("navigation.next_frame") == ("D", "Space")
    prefs.set_bindings(
        {
            "navigation.next_frame": ["Right", "l"],  # rebound
            "navigation.prev_frame": ["A", "Ctrl+Space"],  # its default: not an override
            "navigation.next_keypoint": [],  # unbound
            "display.cycle_color_mode": ["G", "H", "J"],  # only two keys are kept
            "no.such.command": ["X"],  # dropped
            "annotation.cycle_label_mode": ["Shift+Bogus"],  # unbindable key dropped -> unbound
        }
    )
    assert prefs.overrides() == {
        "navigation.next_frame": ("Right", "L"),
        "navigation.next_keypoint": (),
        "display.cycle_color_mode": ("G", "H"),
        "annotation.cycle_label_mode": (),
    }
    assert prefs.effective_keys("navigation.prev_frame") == ("A", "Ctrl+Space")

    again = InputPreferences(keybinds.all_commands(), store=prefs._store)  # a new session
    assert again.overrides() == prefs.overrides()
    again.reset_all()
    assert again.overrides() == {} and again.effective_keys("navigation.next_frame") == ("D", "Space")


def test_unreadable_stored_preferences_fall_back_to_the_defaults():
    store = MemoryInputStore()
    store.values["napari_deeplabcut/input/overrides"] = "{not json"
    store.values["napari_deeplabcut/input/layouts"] = '{"x": 3}'
    prefs = InputPreferences(keybinds.all_commands(), store=store)
    assert prefs.overrides() == {} and prefs.layouts() == {}


def test_layouts_are_saved_renamed_deleted_and_shared_as_files(input_prefs, tmp_path):
    prefs = input_prefs
    prefs.save_layout(
        Layout("Left hand", {"navigation.next_frame": ["F"], "navigation.prev_frame": ["A", "Ctrl+Space"]}, "WASD")
    )
    assert prefs.layouts()["Left hand"].bindings == {"navigation.next_frame": ("F",)}  # the diff only
    prefs.rename_layout("Left hand", "Lefty")
    assert list(prefs.layouts()) == ["Lefty"]
    with pytest.raises(ValueError):
        prefs.save_layout(Layout("  ", {}))

    path = tmp_path / "lefty.toml"
    export_layout(prefs.layouts()["Lefty"], path)
    back = import_layout(path)
    assert (back.name, back.description, back.bindings) == ("Lefty", "WASD", {"navigation.next_frame": ("F",)})
    prefs.delete_layout("Lefty")
    assert prefs.layouts() == {}

    (tmp_path / "bad.toml").write_text("bindings = 3\n")
    with pytest.raises(ValueError, match="needs a `name`"):
        import_layout(tmp_path / "bad.toml")


def test_conflicts_and_napari_keys_are_reported(input_prefs):
    prefs = input_prefs
    assert prefs.conflicts() == {}  # the shipped keys are distinct
    clash = {**prefs.effective_bindings(), "navigation.next_frame": ("M",)}
    assert prefs.conflicts(clash) == {"M": ["annotation.cycle_label_mode", "navigation.next_frame"]}
    assert any("select" in use.lower() for use in prefs.napari_uses("S"))  # napari's points select mode
    assert prefs.napari_uses("F9") == []


def test_applying_new_keys_moves_the_live_bindings(input_prefs, store):
    prefs = input_prefs
    layer = store.layer
    controls = type(
        "Controls", (), {"cycle_through_label_modes": lambda *a: None, "cycle_through_color_modes": lambda *a: None}
    )()
    keybinds.install_points_layer_keybindings(layer, controls, store)
    assert {"Down", "S", "M"} <= _keys(layer)

    prefs.set_bindings({"navigation.next_keypoint": ["J"], "annotation.cycle_label_mode": []})
    assert "J" in _keys(layer) and not {"Down", "S", "M"} & _keys(layer)
    assert inspect.unwrap(layer.keymap[coerce_keybinding("J")]) == store.next_keypoint  # errors reported

    keybinds.install_points_layer_keybindings(layer, controls, store)  # re-wiring does not duplicate
    assert len(prefs._bindings) == len({(id(b.provider()), b.command_id) for b in prefs._bindings})
    prefs.reset_all()
    assert {"Down", "S", "M"} <= _keys(layer) and "J" not in _keys(layer)


def test_a_key_napari_had_bound_is_given_back_when_the_plugin_lets_go():
    class Provider(KeymapProvider):
        pass

    def napari_own(_):
        return "napari"

    def plugin(_):
        return "plugin"

    Provider.bind_key("X", napari_own)
    prefs = InputPreferences([Command("demo.x", "Demo", "Demo", "viewer", ("X",))], store=MemoryInputStore())
    prefs.bind(Provider, "demo.x", plugin)
    assert Provider.class_keymap[coerce_keybinding("X")] is plugin
    prefs.set_bindings({"demo.x": ["Y"]})
    assert Provider.class_keymap[coerce_keybinding("X")] is napari_own  # restored
    assert Provider.class_keymap[coerce_keybinding("Y")] is plugin


def test_changes_are_published_and_subscribers_are_not_kept_alive(input_prefs, qapp):
    from napari_deeplabcut.events import KeybindingsChanged, app_bus

    heard = []

    class Widget:
        def refresh(self, event):
            heard.append(type(event))

    widget = Widget()
    subscription = app_bus().subscribe(KeybindingsChanged, widget.refresh, owner=widget)
    input_prefs.set_bindings({"navigation.next_frame": ["F"]})
    assert heard == [KeybindingsChanged]
    del widget
    gc.collect()
    input_prefs.set_bindings({})
    assert heard == [KeybindingsChanged] and not subscription.active


def test_the_keypoint_dropdown_passes_on_the_plain_letter_shortcuts(input_prefs):
    assert {Qt.Key.Key_S, Qt.Key.Key_W, Qt.Key.Key_D} <= keybinds.dropdown_skip_keys()
    assert Qt.Key.Key_Right not in keybinds.dropdown_skip_keys()  # Shift+Right has a modifier
    input_prefs.set_bindings({"navigation.next_keypoint": ["Down", "K"]})
    skip = keybinds.dropdown_skip_keys()
    assert Qt.Key.Key_K in skip and Qt.Key.Key_S not in skip


def test_shortcut_listing_and_tracking_tooltips_follow_the_preferences(input_prefs):
    listed = {spec.id: spec.keys for spec in keybinds.iter_shortcuts()}
    assert listed["navigation.next_frame"] == ("D", "Space")
    input_prefs.set_bindings({"navigation.next_frame": ["Right"], "tracking.forward": []})
    listed = {spec.id: spec.keys for spec in keybinds.iter_shortcuts()}
    assert listed["navigation.next_frame"] == ("Right",)
    if keybinds.TRACKING_SHORTCUTS_ENABLED:
        assert keybinds.TRACK_FORWARD.key == "" and keybinds.TRACK_FORWARD.get_display() == "Track forward"
        assert keybinds.TRACK_BACKWARD.get_display() == "Track backward (H)"


def test_class_level_bindings_follow_the_preferences_and_give_keys_back(input_prefs):
    # Points.class_keymap is shared by every test in the process, so compare with what was there
    e_key, b_key = coerce_keybinding("E"), coerce_keybinding("B")
    before_e, before_b = Points.class_keymap.get(e_key), Points.class_keymap.get(b_key)

    def toggle(layer):
        keybinds.toggle_edge_color(layer)

    input_prefs.bind(Points, "display.toggle_edge_color", toggle)
    assert Points.class_keymap[e_key] is toggle
    input_prefs.set_bindings({"display.toggle_edge_color": ["B"]})
    assert Points.class_keymap.get(e_key) is before_e  # given back
    assert Points.class_keymap[b_key] is toggle
    layer = Points(np.zeros((2, 3)), border_width=0, border_width_is_relative=False)  # as the plugin's layers
    Points.class_keymap[b_key](layer)
    np.testing.assert_array_equal(layer.border_width, [2, 2])
    input_prefs.reset_all()
    assert Points.class_keymap.get(b_key) is before_b and Points.class_keymap[e_key] is toggle
