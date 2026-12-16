from __future__ import annotations

import logging
import weakref
from weakref import WeakSet

import napari
from napari.layers import Points
from pydantic import ValidationError

from napari_deeplabcut.config.settings import get_auto_open_keypoint_controls
from napari_deeplabcut.core.metadata import read_points_meta
from napari_deeplabcut.events import LayerInserted, event_bus, unwrap
from napari_deeplabcut.utils.qt_timers import later
from napari_deeplabcut.widget_factory import get_existing_keypoint_controls

logger = logging.getLogger(__name__)

# Track viewers where the observer has already been installed.
_INSTALLED_VIEWERS: WeakSet = WeakSet()


def _is_dlc_points_layer(layer) -> bool:
    """Return True if layer looks like a valid DLC Points layer."""
    if not isinstance(layer, Points):
        return False

    res = read_points_meta(layer, migrate_legacy=True, drop_controls=True, drop_header=False)
    if isinstance(res, ValidationError):
        return False
    return res.header is not None


def _ensure_keypoint_controls_open(viewer) -> None:
    """Open Keypoint controls dock widget if enabled in settings."""
    if viewer is None or not get_auto_open_keypoint_controls():
        return
    if get_existing_keypoint_controls(viewer) is not None:
        return
    try:
        # Public API: returns the existing widget if already docked.
        viewer.window.add_plugin_dock_widget(
            "napari-deeplabcut",
            "Keypoint controls",
        )
    except Exception:
        logger.debug("Failed to open Keypoint controls dock widget.", exc_info=True)
        napari.utils.notifications.show_info(
            "Failed to open Keypoint controls. Please open manually from the Plugins menu.",
        )


def _maybe_open_for_inserted_layer(viewer, layer) -> None:
    """Open controls when a qualifying DLC points layer is present."""
    if viewer is None or layer is None:
        return
    if not _is_dlc_points_layer(layer):
        return

    # Defer slightly to avoid re-entrancy during layer insertion.
    later(0, lambda: _ensure_keypoint_controls_open(viewer))


def maybe_install_keypoint_controls_autostart(viewer=None) -> None:
    """
    Install a per-viewer observer that auto-opens Keypoint controls when a valid
    DLC Points layer is inserted.

    Safe to call repeatedly; installation happens once per viewer.
    """
    if viewer is None:
        viewer = napari.current_viewer()
    if viewer is None:
        return
    viewer = unwrap(viewer)  # the real viewer: napari proxies are many and may be short-lived

    if viewer in _INSTALLED_VIEWERS:
        return

    _INSTALLED_VIEWERS.add(viewer)

    # the viewer's bus lives as long as the viewer: hold the viewer weakly from it
    viewer_ref = weakref.ref(viewer)

    def _on_insert(event: LayerInserted) -> None:
        _maybe_open_for_inserted_layer(viewer_ref(), event.layer)

    event_bus(viewer).subscribe(LayerInserted, _on_insert, owner=viewer)

    # Also scan already-present layers in case installation happens late.
    for layer in list(viewer.layers):
        if _is_dlc_points_layer(layer):
            later(0, lambda v=viewer: _ensure_keypoint_controls_open(v))
            break
