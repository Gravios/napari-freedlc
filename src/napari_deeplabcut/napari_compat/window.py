"""The napari window parts the plugin reaches that napari has no public API for.

napari (0.10) exposes the docked widgets (``Window.dock_widgets``) and adding them,
but not the Qt main window (its status bar, its close event) or the Qt viewer (the
layer controls, the viewer buttons). The plugin reaches those here and nowhere else,
through the real objects behind the proxies napari gives plugins -- so when napari
renames them, this module is the one place to change.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

from napari_deeplabcut.events import unwrap

logger = logging.getLogger(__name__)

__all__ = ["dock_of", "docked_widgets", "layer_controls_of", "main_window", "qt_viewer"]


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
    except Exception:
        return


def dock_of(widget):
    """The dock wrapping a docked ``widget`` (to show or raise it), or None."""
    parent = widget.parent() if widget is not None else None
    return parent if parent is not None and hasattr(parent, "setFloating") else None
