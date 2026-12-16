"""The napari window parts the plugin reaches that napari has no public API for.

napari (0.10) exposes the docked widgets (``Window.dock_widgets``) and adding them,
but not the Qt main window (its status bar, its close event) or the Qt viewer (the
layer controls, the viewer buttons). The plugin reaches those here and nowhere else,
through the real objects behind the proxies napari gives plugins -- so when napari
renames them, this module is the one place to change.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Iterator

from napari_deeplabcut.events import unwrap

logger = logging.getLogger(__name__)

__all__ = [
    "canvas_widget",
    "dock_of",
    "docked_widgets",
    "keep_keys_on_canvas",
    "layer_controls_of",
    "main_window",
    "qt_viewer",
]


def _window(viewer):
    return getattr(unwrap(viewer), "window", None) if viewer is not None else None


def main_window(viewer):
    """The viewer's Qt main window (a ``QMainWindow``), or None without one."""
    return getattr(_window(viewer), "_qt_window", None)


def qt_viewer(viewer):
    """The viewer's Qt viewer (canvas, layer list, layer controls), or None without one."""
    return getattr(_window(viewer), "_qt_viewer", None)


def layer_controls_of(viewer, layer):
    """napari's controls widget for ``layer`` (the panel above the layer list), or None."""
    viewer_widget = qt_viewer(viewer)
    try:
        return viewer_widget.dockLayerControls.widget().widgets[unwrap(layer)]
    except Exception:
        logger.debug("No layer controls for %r", layer, exc_info=True)
        return None


def docked_widgets(viewer) -> Iterator[tuple[str, object]]:
    """``(name, widget)`` for each widget docked in the viewer's window (napari's public mapping)."""
    window = _window(viewer)
    try:
        yield from dict(window.dock_widgets).items()
    except (AttributeError, RuntimeError):
        return


def dock_of(widget):
    """The dock wrapping a docked ``widget`` (to show or raise it), or None."""
    parent = widget.parent() if widget is not None else None
    return parent if parent is not None and hasattr(parent, "setFloating") else None


def canvas_widget(viewer):
    """The Qt widget of the viewer's canvas (where napari's shortcuts are heard), or None."""
    viewer_widget = qt_viewer(viewer)
    try:
        return viewer_widget.canvas.native
    except (AttributeError, RuntimeError):
        return None


#: windows whose controls hand the keyboard back to the canvas (one hook per window)
_keeping: weakref.WeakSet = weakref.WeakSet()
_RELEASE_POLL_MS = 30  # how often focus waits for a held mouse button to be released


def _takes_typing(widget) -> bool:
    """Whether ``widget`` is somewhere people type or move with the keys (it keeps the focus)."""
    from qtpy.QtWidgets import QAbstractItemView, QAbstractSpinBox, QComboBox, QLineEdit, QPlainTextEdit, QTextEdit

    if isinstance(widget, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit, QAbstractItemView)):
        return True
    return isinstance(widget, QComboBox) and widget.isEditable()


def keep_keys_on_canvas(viewer) -> None:
    """After a click on a control in the viewer's window, give the keyboard back to the canvas.

    napari hears its shortcuts on the canvas, and through the window for keys a focused
    widget leaves alone. A clicked slider keeps the arrow keys, a combo box the letters
    (S picks the square symbol), a check box or button Space: the shortcuts seem gone.
    So when the focus lands on such a control, it goes back to the canvas once the click
    is done -- after the mouse button is released: a button takes the focus when pressed,
    and taking it away before the release cancels the click (Qt lets a button go when it
    loses the focus), so a press of a normal length did nothing. A field the focus only
    reached because the control holding it was disabled (Label frame, while it runs) gives
    it back too. Text, number and list fields keep it (people type there), and so does a
    combo box while its list is open. Installed once per window.
    """
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    from napari_deeplabcut.utils.qt_timers import later

    window = main_window(viewer)
    app = QApplication.instance()
    if window is None or app is None or window in _keeping:
        return
    _keeping.add(window)
    window_ref = weakref.ref(window)
    viewer_ref = weakref.ref(unwrap(viewer))

    def give_back(widget_ref) -> None:
        window_, viewer_, widget = window_ref(), viewer_ref(), widget_ref()
        if window_ is None or viewer_ is None or widget is None or app.focusWidget() is not widget:
            return  # gone, or the focus moved on by itself
        if QApplication.activePopupWidget() is not None:
            return  # a combo box's list is open: it gives the focus back when it closes
        if QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            later(_RELEASE_POLL_MS, lambda: give_back(widget_ref))  # still pressed: the click is not done
            return
        canvas = canvas_widget(viewer_)
        if canvas is not None and canvas.isVisible():
            canvas.setFocus()

    def on_focus_changed(old, new) -> None:
        window_, viewer_ = window_ref(), viewer_ref()
        if window_ is None or viewer_ is None or new is None:
            return
        if not window_.isVisible():
            return  # hidden or closing: nothing to give back
        canvas = canvas_widget(viewer_)
        if new is canvas or not window_.isAncestorOf(new):
            return
        passed_on = old is not None and not old.isEnabled() and not _takes_typing(old)
        if _takes_typing(new) and not passed_on:
            return
        new_ref = weakref.ref(new)  # a pending call must not keep a closing window alive
        later(0, lambda: give_back(new_ref))

    def stop(*_args) -> None:
        try:
            app.focusChanged.disconnect(on_focus_changed)
        except (RuntimeError, TypeError):
            pass

    app.focusChanged.connect(on_focus_changed)
    window.destroyed.connect(stop)


def dock_title_bar_layout(dock):
    """The row of a napari panel's title bar (its close, hide and float buttons and name), or None.

    napari gives its docked panels a custom title bar laid out in a box; another title bar,
    or a vertical one, gives None.
    """
    from qtpy.QtWidgets import QHBoxLayout

    title = dock.titleBarWidget() if dock is not None else None
    layout = title.layout() if title is not None else None
    return layout if isinstance(layout, QHBoxLayout) else None
