"""A field that records a mouse-button or wheel chord: press the button (or turn the wheel) on it.

Like klusters' ``ButtonChordEdit`` / ``WheelChordEdit``: the field shows the chord;
a press of a mouse button over it, with any modifiers held, sets a button chord, and
a turn of the wheel sets a wheel chord. A field takes only its command's kind of
chord (``device``). ``✕`` beside it (the slot's) clears it.
"""

from __future__ import annotations

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QLineEdit

from napari_deeplabcut.config.chords import button_chord, display_chord, wheel_chord

__all__ = ["ChordEdit", "qt_modifier_names"]

_QT_BUTTONS = {
    Qt.MouseButton.LeftButton: 1,
    Qt.MouseButton.RightButton: 2,
    Qt.MouseButton.MiddleButton: 3,
}


def qt_modifier_names(modifiers) -> list[str]:
    """Qt keyboard modifiers as the names chords use (as napari's events give them)."""
    names = []
    for flag, name in (
        (Qt.KeyboardModifier.ControlModifier, "Control"),
        (Qt.KeyboardModifier.ShiftModifier, "Shift"),
        (Qt.KeyboardModifier.AltModifier, "Alt"),
        (Qt.KeyboardModifier.MetaModifier, "Meta"),
    ):
        if modifiers & flag:
            names.append(name)
    return names


class ChordEdit(QLineEdit):
    """Shows a chord; a mouse press (``device="button"``) or wheel turn (``"wheel"``) on it sets it."""

    chordChanged = Signal(str)

    def __init__(self, device: str, parent=None):
        super().__init__(parent)
        if device not in ("button", "wheel"):
            raise ValueError(f"a chord field records a button or the wheel, not {device!r}")
        self.device = device
        self._chord = ""
        self.setReadOnly(True)
        self.setPlaceholderText("Click here" if device == "button" else "Turn the wheel here")
        self.setToolTip(
            "Press a mouse button here, holding the modifiers you want"
            if device == "button"
            else "Turn the wheel here, holding the modifiers you want"
        )
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)  # the right button is a chord

    def chord(self) -> str:
        return self._chord

    def set_chord(self, chord: str) -> None:
        self._chord = chord or ""
        self.setText(display_chord(self._chord) if self._chord else "")

    def _record(self, chord: str | None) -> None:
        if chord and chord != self._chord:
            self.set_chord(chord)
            self.chordChanged.emit(chord)

    def mousePressEvent(self, event) -> None:
        if self.device != "button":
            return super().mousePressEvent(event)
        button = _QT_BUTTONS.get(event.button())
        if button is not None:
            self._record(button_chord(button, qt_modifier_names(event.modifiers())))
            event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        if self.device == "button":
            event.accept()  # a double click records nothing more
        else:
            super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:
        if self.device != "wheel":
            return super().wheelEvent(event)
        self._record(wheel_chord(qt_modifier_names(event.modifiers())))
        event.accept()
