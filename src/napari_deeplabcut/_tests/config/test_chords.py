"""Mouse and wheel chords (config/chords.py) and their place in the input preferences."""

from __future__ import annotations

import pytest

from napari_deeplabcut.config import chords
from napari_deeplabcut.config.input_prefs import canonical_key


@pytest.mark.parametrize(
    "text, canonical",
    [
        ("LeftButton", "LeftButton"),
        ("alt+LeftButton", "Alt+LeftButton"),
        ("Alt-Shift-RightButton", "Shift+Alt+RightButton"),
        ("Control+Wheel", "Ctrl+Wheel"),
        ("Meta+Ctrl+MiddleButton", "Ctrl+Meta+MiddleButton"),
    ],
)
def test_chords_have_one_spelling(text, canonical):
    assert chords.canonical_chord(text) == canonical
    assert canonical_key(text) == canonical  # the preferences store them so


@pytest.mark.parametrize("text", ["Hyper+LeftButton", "Ctrl+X", "", "BackButton"])
def test_what_is_no_pointer_chord(text):
    with pytest.raises(ValueError):
        chords.canonical_chord(text)


def test_devices():
    assert chords.chord_device("Alt+LeftButton") == "button"
    assert chords.chord_device("Ctrl+Wheel") == "wheel"
    assert chords.chord_device("Shift+Right") == "key"
    assert chords.is_pointer_chord("Wheel") and not chords.is_pointer_chord("W")


def test_chords_from_napari_events():
    assert chords.button_chord(1, ["Alt"]) == "Alt+LeftButton"
    assert chords.button_chord(2, ["Shift", "Control"]) == "Ctrl+Shift+RightButton"
    assert chords.button_chord(4, []) is None  # a button no chord names
    assert chords.wheel_chord(["Meta"]) == "Meta+Wheel"
    assert chords.wheel_chord([]) == "Wheel"


def test_display():
    assert chords.display_chord("Alt+LeftButton") == "Alt + Left button"
    assert chords.display_chord("Shift+Right") == "Shift+Right"


def test_mouse_commands_resolve_and_rebind(input_prefs):
    assert input_prefs.resolve_pointer("Alt+LeftButton") == "mouse.add"
    assert input_prefs.resolve_pointer("Meta+Wheel") == "wheel.zoom"
    assert input_prefs.resolve_pointer("Shift+Wheel") is None
    input_prefs.set_bindings({"mouse.add": ("MiddleButton",), "mouse.delete": ("Alt+LeftButton",)})
    assert input_prefs.resolve_pointer("MiddleButton") == "mouse.add"
    assert input_prefs.resolve_pointer("Alt+LeftButton") == "mouse.delete"
    assert input_prefs.overrides() == {"mouse.add": ("MiddleButton",), "mouse.delete": ("Alt+LeftButton",)}


def test_a_command_takes_only_chords_of_its_device(input_prefs):
    clean = input_prefs.diff_from_defaults({"mouse.add": ("A", "Wheel", "Shift+LeftButton"), "edit.undo": ("Wheel",)})
    assert clean == {"mouse.add": ("Shift+LeftButton",), "edit.undo": ()}


def test_two_commands_on_one_chord_conflict(input_prefs):
    bindings = {**input_prefs.effective_bindings(), "wheel.zoom": ("Wheel",)}
    assert input_prefs.conflicts(bindings) == {"Wheel": ["wheel.keypoint", "wheel.zoom"]}
    assert input_prefs.napari_uses("LeftButton") == []  # the scheme owns the pointer


def test_chords_from_napari_events_read_vispy_keys():
    """napari's mouse events carry vispy ``Key`` objects (str() is "<Key 'Control'>"), not names."""
    from vispy.util import keys

    assert chords.wheel_chord((keys.CONTROL,)) == "Ctrl+Wheel"
    assert chords.button_chord(1, (keys.ALT,)) == "Alt+LeftButton"
    assert chords.button_chord(1, (keys.SHIFT, keys.CONTROL)) == "Ctrl+Shift+LeftButton"
    assert chords.wheel_chord(()) == "Wheel"
