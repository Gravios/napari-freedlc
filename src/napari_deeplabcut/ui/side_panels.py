"""Collapsing napari's side panels, so the frames get the window.

The left side holds napari's layer controls and layer list, the right side Keypoint
controls and the other plugins' panels. Two buttons at the right end of the status bar
(always on screen) collapse and bring back each side; **View > Hide left panels** /
**Hide right panels** do the same, and ``Ctrl+B`` (rebindable) hides both, or brings
back what it hid. A side comes back as it was: the panels hidden by collapsing it show
again, panels closed before stay closed. Floating panels are left alone.
"""

from __future__ import annotations

import logging
import weakref

from qtpy.QtCore import Qt
from qtpy.QtGui import QAction
from qtpy.QtWidgets import QDockWidget, QToolButton

from napari_deeplabcut.config.input_prefs import input_preferences
from napari_deeplabcut.napari_compat.window import main_window

logger = logging.getLogger(__name__)

__all__ = ["LEFT", "RIGHT", "SidePanels", "side_panels_of"]

LEFT, RIGHT = "left", "right"
TOGGLE_COMMAND_ID = "display.toggle_side_panels"
_AREAS = {LEFT: Qt.DockWidgetArea.LeftDockWidgetArea, RIGHT: Qt.DockWidgetArea.RightDockWidgetArea}
# the status-bar buttons: (shown, collapsed); the arrow points where a click moves the panels
_LABELS = {LEFT: ("◀ Layers", "▶ Layers"), RIGHT: ("Controls ▶", "◀ Controls")}

_by_viewer: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def side_panels_of(viewer) -> SidePanels | None:
    """The viewer's side-panel switch, once Keypoint controls have made it."""
    return _by_viewer.get(viewer)


class SidePanels:
    """Collapses and restores the docked panels on each side of the viewer's window."""

    def __init__(self, viewer, *, parent=None) -> None:
        self._viewer = weakref.ref(viewer)
        self._hidden: dict[str, list[weakref.ref]] = {LEFT: [], RIGHT: []}
        self.buttons: dict[str, QToolButton] = {}
        self.actions: dict[str, QAction] = {}
        window = main_window(viewer)
        if window is not None:
            for side in (LEFT, RIGHT):
                button = QToolButton(window)
                button.setAutoRaise(True)
                button.clicked.connect(lambda _checked=False, s=side: self.toggle(s))
                window.statusBar().addPermanentWidget(button)
                self.buttons[side] = button
            view_menu = getattr(viewer.window, "view_menu", None)
            if view_menu is not None:
                view_menu.addSeparator()
                for side in (LEFT, RIGHT):
                    action = QAction(f"Hide {side} panels", view_menu)
                    action.setCheckable(True)
                    action.triggered.connect(lambda checked, s=side: self.set_collapsed(s, checked))
                    view_menu.addAction(action)
                    self.actions[side] = action
        _by_viewer[viewer] = self
        # on the viewer now, not only once a keypoint layer installs the viewer's keys
        input_preferences().bind(viewer, TOGGLE_COMMAND_ID, lambda _viewer: self.toggle_all())
        self._sync()

    # ------------------------------------------------------------------ queries
    def docks(self, side: str) -> list[QDockWidget]:
        """The panels docked on ``side`` (shown or not), not floating ones."""
        viewer = self._viewer()
        window = main_window(viewer) if viewer is not None else None
        if window is None:
            return []
        return [
            dock
            for dock in window.findChildren(QDockWidget)
            if not dock.isFloating() and window.dockWidgetArea(dock) == _AREAS[side]
        ]

    def collapsed(self, side: str) -> bool:
        return any(ref() is not None for ref in self._hidden[side])

    # ------------------------------------------------------------------ changes
    def set_collapsed(self, side: str, collapse: bool) -> None:
        if collapse and not self.collapsed(side):
            shown = [dock for dock in self.docks(side) if not dock.isHidden()]
            for dock in shown:
                dock.hide()
            self._hidden[side] = [weakref.ref(dock) for dock in shown]
            logger.debug("Collapsed the %s panels (%d)", side, len(shown))
        elif not collapse and self.collapsed(side):
            for ref in self._hidden[side]:
                dock = ref()
                if dock is not None:
                    dock.show()
            self._hidden[side] = []
        self._sync()

    def toggle(self, side: str) -> None:
        self.set_collapsed(side, not self.collapsed(side))

    def toggle_all(self) -> None:
        """Hide both sides; or, with a side collapsed, bring back both."""
        collapse = not (self.collapsed(LEFT) or self.collapsed(RIGHT))
        for side in (LEFT, RIGHT):
            self.set_collapsed(side, collapse)

    def _sync(self) -> None:
        keys = input_preferences().effective_keys(TOGGLE_COMMAND_ID)
        for side, button in self.buttons.items():
            collapsed = self.collapsed(side)
            shown_text, collapsed_text = _LABELS[side]
            button.setText(collapsed_text if collapsed else shown_text)
            button.setToolTip(
                f"{'Show' if collapsed else 'Hide'} the {side} panels"
                + (f" ({' or '.join(keys)}: both sides)" if keys else "")
            )
        for side, action in self.actions.items():
            action.setChecked(self.collapsed(side))
