"""The layer and marker being labeled, in napari's status bar.

With the side panels collapsed the layer list and Keypoint controls are out of sight, so
the status bar says what a click will act on: the active layer, the keypoint the next
``Alt`` + click places (in its colour) and the frame on screen of the video's frames.
It follows the active layer, the frame and the keypoint to place.
"""

from __future__ import annotations

import html
import logging
import weakref
from collections.abc import Callable
from pathlib import Path

from napari.layers import Points
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QLabel

from napari_deeplabcut.core.keypoints import is_nan_value
from napari_deeplabcut.core.layer_record import frame_names
from napari_deeplabcut.events import ActiveLayerChanged, FrameChanged, LayerRemoved, event_bus, unwrap
from napari_deeplabcut.napari_compat.window import main_window
from napari_deeplabcut.utils.qt_timers import later

logger = logging.getLogger(__name__)

__all__ = ["StatusInfo", "keypoint_name"]


def keypoint_name(keypoint) -> str:
    """``snout``, or ``snout (mouse1)`` with an individual (single-animal ids are empty or NaN)."""
    label = "" if is_nan_value(keypoint.label) else str(keypoint.label or "")
    individual = "" if is_nan_value(keypoint.id) else str(keypoint.id or "")
    return label + (f" ({individual})" if label and individual else "")


class StatusInfo(QLabel):
    """``clip labels · next: ● snout (mouse1) · frame 3/20 img0015.png`` at the left of the status bar's right side.

    ``store_of(layer)`` is the keypoint store of a keypoint layer (None otherwise) and
    ``colour_of(layer, keypoint)`` its marker colour as ``#rrggbb`` (None if unknown).
    """

    def __init__(self, viewer, *, store_of: Callable, colour_of: Callable, parent=None) -> None:
        super().__init__(parent)
        self._viewer = weakref.ref(viewer)
        self._store_of = store_of
        self._colour_of = colour_of
        self._watched: weakref.WeakSet = weakref.WeakSet()
        self._due = False
        self.setObjectName("napari_freedlc_status_info")
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setToolTip("The active layer, the keypoint the next Alt + click places, and the frame on screen")
        window = main_window(viewer)
        if window is not None:
            window.statusBar().addPermanentWidget(self)
        bus = event_bus(viewer)
        for event in (ActiveLayerChanged, FrameChanged, LayerRemoved):
            bus.subscribe(event, lambda e: self.refresh_soon(), owner=self)
        self.refresh_soon()

    def refresh_soon(self) -> None:
        if not self._due:
            self._due = True
            later(0, self.refresh, owner=self)

    def refresh(self) -> None:
        self._due = False
        self.setText(self.text_now())

    def text_now(self) -> str:
        viewer = self._viewer()
        layer = unwrap(viewer.layers.selection.active) if viewer is not None else None
        if layer is None or layer not in viewer.layers:
            return ""
        parts = [f"<b>{html.escape(layer.name)}</b>"]
        store = self._store_of(layer) if isinstance(layer, Points) else None
        if store is not None:
            if layer not in self._watched:  # follow the keypoint to place on this layer
                self._watched.add(layer)
                event_bus(viewer).subscribe_layer(
                    layer, ("current_properties",), lambda e: self.refresh_soon(), owner=self
                )
            keypoint = store.current_keypoint
            if keypoint_name(keypoint):
                name = html.escape(keypoint_name(keypoint))
                colour = self._colour_of(layer, keypoint)
                dot = f"<span style='color:{colour}'>●</span> " if colour else ""
                parts.append(f"next: {dot}{name}")
        step = viewer.dims.current_step
        index = int(step[0]) if len(step) else 0
        names = frame_names(layer) if isinstance(layer, Points) else []
        if names:
            here = Path(str(names[index])).name if 0 <= index < len(names) else ""
            parts.append(f"frame {index + 1}/{len(names)}" + (f" {html.escape(here)}" if here else ""))
        return " · ".join(parts)
