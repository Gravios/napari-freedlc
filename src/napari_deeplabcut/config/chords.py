"""Mouse and wheel chords: rebindable like keys, after neurosuite-3's klusters.

In klusters' input system a key press, a mouse-button press and a wheel notch are
one kind of thing, a *chord*: the trigger plus the keyboard modifiers held. A
command is bound to chords, the user's changes are stored as differences from the
shipped chords, and conflicts are found the same way for all three. This module is
the plugin's spelling of the two pointer devices:

- a **button chord** begins a mouse gesture: ``"LeftButton"``, ``"Alt+LeftButton"``,
  ``"Ctrl+Shift+RightButton"``. What the gesture does on release or while dragging
  (a click or a drag) belongs to the command, not to the chord;
- a **wheel chord** is a turn of the wheel: ``"Wheel"``, ``"Ctrl+Wheel"``; its
  direction is the command's to use (up: previous, down: next; up: in, down: out).

Keys keep napari's spelling (:func:`~.input_prefs.canonical_key`). Modifiers are
matched exactly, as for keys: ``"LeftButton"`` does not fire with Shift held.

On macOS Qt reports Cmd as Ctrl and the Ctrl key as Meta; the shipped pointer
chords that use Ctrl list a Meta twin, so either key works there.
"""

from __future__ import annotations

from collections.abc import Iterable

__all__ = [
    "BUTTONS",
    "DEVICES",
    "WHEEL",
    "button_chord",
    "canonical_chord",
    "chord_device",
    "display_chord",
    "is_pointer_chord",
    "wheel_chord",
]

#: the mouse buttons a chord can name, with napari's (vispy's) button numbers
BUTTONS = {"LeftButton": 1, "RightButton": 2, "MiddleButton": 3}
_BUTTON_NAMES = {number: name for name, number in BUTTONS.items()}
WHEEL = "Wheel"
#: the kinds of command input: a key, a mouse button, the wheel
DEVICES = ("key", "button", "wheel")

#: chord modifiers in their written order; their spellings in napari / vispy events
_MODIFIERS = ("Ctrl", "Shift", "Alt", "Meta")
_ALIASES = {
    "ctrl": "Ctrl",
    "control": "Ctrl",
    "shift": "Shift",
    "alt": "Alt",
    "option": "Alt",
    "meta": "Meta",
    "super": "Meta",
}


def _split(text: str) -> tuple[list[str], str]:
    parts = [part.strip() for part in str(text).replace("-", "+").split("+") if part.strip()]
    if not parts:
        raise ValueError(f"empty chord: {text!r}")
    return parts[:-1], parts[-1]


def _modifiers(names: Iterable) -> list[str]:
    """Modifier names in chord order; napari's events give vispy ``Key`` objects, others strings."""
    out = set()
    for name in names:
        modifier = _ALIASES.get(str(getattr(name, "name", name)).strip().lower())
        if modifier is None:
            raise ValueError(f"not a modifier: {name!r}")
        out.add(modifier)
    return [m for m in _MODIFIERS if m in out]


def is_pointer_chord(text: str) -> bool:
    """Whether ``text`` names a mouse button or the wheel (rather than a key)."""
    try:
        _, trigger = _split(text)
    except ValueError:
        return False
    return trigger in BUTTONS or trigger == WHEEL


def chord_device(text: str) -> str:
    """``"button"``, ``"wheel"`` or ``"key"`` for a chord's trigger."""
    try:
        _, trigger = _split(text)
    except ValueError:
        return "key"
    if trigger in BUTTONS:
        return "button"
    return "wheel" if trigger == WHEEL else "key"


def canonical_chord(text: str) -> str:
    """The stored spelling of a pointer chord: modifiers in order, then the trigger.

    Raises:
        ValueError: if ``text`` is not a button or wheel chord.
    """
    modifiers, trigger = _split(text)
    if trigger not in BUTTONS and trigger != WHEEL:
        raise ValueError(f"not a mouse or wheel chord: {text!r}")
    return "+".join([*_modifiers(modifiers), trigger])


def button_chord(button: int, modifiers: Iterable) -> str | None:
    """The chord of a mouse press (napari's button number and modifier names); None for other buttons."""
    name = _BUTTON_NAMES.get(int(button)) if button is not None else None
    if name is None:
        return None
    try:
        return "+".join([*_modifiers(modifiers), name])
    except ValueError:  # a modifier no chord spells (a keypad flag, say): no chord
        return None


def wheel_chord(modifiers: Iterable) -> str | None:
    """The chord of a wheel turn with ``modifiers`` held."""
    try:
        return "+".join([*_modifiers(modifiers), WHEEL])
    except ValueError:
        return None


_SPOKEN = {"LeftButton": "Left button", "RightButton": "Right button", "MiddleButton": "Middle button", WHEEL: "Wheel"}


def display_chord(text: str) -> str:
    """A chord as people read it: ``"Alt + Left button"``; keys as they are."""
    if not is_pointer_chord(text):
        return text
    modifiers, trigger = _split(text)
    return " + ".join([*modifiers, _SPOKEN[trigger]])
