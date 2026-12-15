"""Clicking as a hand does, for tests of live widgets.

``QTest.mouseClick`` presses and releases in one go, with no event-loop turn between:
focus handoffs, deferred work and timers that run while a real button is held never
see the press. The Label frame and delete-layer buttons once needed three presses for
exactly that reason (ndlc-0010), and synthetic clicks passed. Use :func:`hand_click`
for buttons and labels of a live viewer.
"""

from __future__ import annotations

from qtpy.QtCore import QPoint, Qt
from qtpy.QtTest import QTest

#: how long a hand holds a mouse button down for a click
HOLD_MS = 90


def hand_click(qtbot, widget, button=Qt.MouseButton.LeftButton, *, pos: QPoint | None = None, hold_ms: int = HOLD_MS):
    """Press ``button`` on ``widget``, let the event loop run ``hold_ms``, release."""
    modifiers = Qt.KeyboardModifier.NoModifier
    if pos is None:
        QTest.mousePress(widget, button, modifiers)
    else:
        QTest.mousePress(widget, button, modifiers, pos)
    qtbot.wait(hold_ms)
    if pos is None:
        QTest.mouseRelease(widget, button, modifiers)
    else:
        QTest.mouseRelease(widget, button, modifiers, pos)
