"""The Edit menu: Undo and Redo of the viewer's edit history (core/edit_history.py).

napari has no Edit menu; the plugin puts one after File. Undo and Redo step through
the same history as their keys, whichever layer is active, and show those keys (the
``edit.undo`` and ``edit.redo`` commands of the input preferences, so a rebound key
shows here) without taking them: the keys stay with the keypoint layers' bindings,
and Ctrl+Z in a text field still undoes the typing. Each item is enabled when there
is a step to undo or redo, checked as the menu opens.
"""

from __future__ import annotations

import functools
import weakref

from qtpy.QtWidgets import QMenu

from napari_deeplabcut.config.input_prefs import input_preferences
from napari_deeplabcut.core.edit_history import step_history, viewer_history
from napari_deeplabcut.ui.errors import reports_errors

__all__ = ["EDIT_MENU_NAME", "install_edit_menu"]

#: the menu's object name, by which it is found again (one per window)
EDIT_MENU_NAME = "napari_freedlc_edit_menu"

_ITEMS = (("&Undo", "edit.undo", False), ("&Redo", "edit.redo", True))


def install_edit_menu(viewer) -> QMenu:
    """Put the Edit menu after ``viewer``'s File menu (once) and return it."""
    window = viewer.window
    menu_bar = window.main_menu
    menu = menu_bar.findChild(QMenu, EDIT_MENU_NAME)
    if menu is not None:
        return menu

    menu = QMenu("&Edit", menu_bar)
    menu.setObjectName(EDIT_MENU_NAME)
    viewer_ref = weakref.ref(viewer)  # the menu lives as long as the window: no cycle through the viewer
    actions = []
    for text, command_id, redo in _ITEMS:
        action = menu.addAction(text)
        action.triggered.connect(reports_errors(text.replace("&", ""))(functools.partial(_step, viewer_ref, redo=redo)))
        actions.append((action, text, command_id, redo))

    def refresh() -> None:
        viewer = viewer_ref()
        history = viewer_history(viewer) if viewer is not None else None
        prefs = input_preferences()
        for action, text, command_id, redo in actions:
            keys = prefs.effective_keys(command_id)
            # text after a tab is shown as the item's shortcut, without binding it
            action.setText(f"{text}\t{keys[0]}" if keys else text)
            action.setEnabled(history is not None and (history.can_redo if redo else history.can_undo))

    menu.aboutToShow.connect(refresh)
    refresh()
    menu_bar.insertMenu(window.view_menu.menuAction(), menu)
    return menu


def _step(viewer_ref, *, redo: bool) -> None:
    viewer = viewer_ref()
    if viewer is not None:
        step_history(viewer_history(viewer), redo=redo, viewer=viewer)
