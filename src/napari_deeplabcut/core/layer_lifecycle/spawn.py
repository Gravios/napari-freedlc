# src/napari_deeplabcut/core/layer_lifecycle/spawn.py
from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from qtpy.QtCore import QObject

from napari_deeplabcut.napari_compat.window import main_window

from ..viewer_context import viewer_context
from .manager import LayerLifecycleManager

if TYPE_CHECKING:
    import napari

_MANAGER_LOCK = threading.RLock()


def _viewer_qparent(viewer: napari.Viewer) -> QObject | None:
    try:
        qt_window = main_window(viewer)
        return qt_window if isinstance(qt_window, QObject) else None
    except (AttributeError, RuntimeError):
        return None


def get_layer_manager(viewer: napari.Viewer) -> LayerLifecycleManager | None:
    """The viewer's lifecycle manager, when made (its :class:`~..viewer_context.ViewerContext` holds it)."""
    context = viewer_context(viewer, create=False)
    return context.manager if context is not None else None


def get_or_create_layer_manager(viewer: napari.Viewer) -> LayerLifecycleManager:
    """The viewer's lifecycle manager, made and attached on the first call."""
    with _MANAGER_LOCK:
        context = viewer_context(viewer)
        if context.manager is None:
            context.manager = LayerLifecycleManager(viewer=viewer, parent=_viewer_qparent(viewer))
            context.manager.attach()
        return context.manager
