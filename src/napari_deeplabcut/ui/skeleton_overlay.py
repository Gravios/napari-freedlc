"""The skeleton drawn over the frame on screen: Keypoint controls' **Show skeleton**.

The project's ``skeleton`` (pairs of bodyparts, from ``config.yaml`` or ``project.toml``)
reaches a keypoint layer's metadata when it is read. While **Show skeleton** is on, the
active keypoint layer's markers on the frame shown are joined by those edges, per
individual, in a napari Vectors layer named ``skeleton``: drawn only, with nothing to
click or edit, never saved. It follows moves, additions and deletions, the frame and
the active layer, so a swapped pair (left and right hip) shows as crossed lines.

Adding the layer would make it the active one; the keypoint layer is made active again.

The layer is added or removed on the next turn of the event loop when the change comes
from an event (the active layer, the frame, a layer removed): adding or removing a layer
while napari is still handling another removal leaves its dimension sliders out of step
(``IndexError`` in ``qt_dims_slider``), and layers could then no longer be deleted.
Deleting the ``skeleton`` layer by hand turns **Show skeleton** off.
"""

from __future__ import annotations

import logging
import weakref

import numpy as np
from napari.layers import Points, Vectors

from napari_deeplabcut.core.layer_record import marker_style
from napari_deeplabcut.core.layers import keypoint_keys
from napari_deeplabcut.events import ActiveLayerChanged, FrameChanged, event_bus, unwrap
from napari_deeplabcut.utils.qt_timers import later

logger = logging.getLogger(__name__)

__all__ = ["LAYER_NAME", "SkeletonOverlay", "skeleton_vectors"]

LAYER_NAME = "skeleton"
#: marks the overlay's own layer (by its metadata), so nothing else takes it for data
OVERLAY_KEY = "napari_freedlc_skeleton_overlay"


def skeleton_vectors(layer: Points, frame: int) -> np.ndarray:
    """The skeleton of ``layer``'s markers on ``frame`` as napari vectors: ``(N, 2, ndim)``.

    One vector per edge whose two bodyparts are both on the frame, per individual.
    """
    edges = marker_style(layer).skeleton
    data = np.asarray(layer.data, dtype=float)
    ndim = data.shape[1] if data.ndim == 2 else 3
    if not edges or not len(data):
        return np.zeros((0, 2, ndim))
    on_frame = np.flatnonzero(np.round(data[:, 0]).astype(int) == int(frame))
    keys = keypoint_keys(layer.features)
    where = {(keys[i][1], keys[i][0]): data[i] for i in on_frame}  # (individual, bodypart) -> position
    individuals = dict.fromkeys(individual for individual, _ in where)
    vectors = []
    for individual in individuals:
        for a, b in edges:
            start, end = where.get((individual, a)), where.get((individual, b))
            if start is not None and end is not None:
                step = end - start
                step[0] = 0.0  # within the frame
                vectors.append([start, step])
    return np.asarray(vectors, dtype=float).reshape(-1, 2, ndim)


class SkeletonOverlay:
    """Draws the active keypoint layer's skeleton on the frame shown, while it is shown."""

    def __init__(self, viewer):
        self._viewer = weakref.ref(viewer)
        self._shown = False
        self._source: weakref.ref | None = None  # the keypoint layer drawn
        self._layer: Vectors | None = None
        self._removing = False  # the overlay is taking its own layer out
        self._scheduled = False  # an add or removal waits for the next event-loop turn
        #: called when the layer was deleted by hand (Show skeleton is then off)
        self.on_hidden = None
        bus = event_bus(viewer)
        bus.subscribe(ActiveLayerChanged, self.update, owner=self)
        bus.subscribe(FrameChanged, self.update, owner=self)
        viewer.layers.events.removed.connect(self._on_layer_removed)

    @property
    def shown(self) -> bool:
        return self._shown

    def set_shown(self, shown: bool) -> None:
        self._shown = bool(shown)
        self._apply()

    def _on_layer_removed(self, event) -> None:
        if self._removing or self._layer is None or event.value is not self._layer:
            return
        self._layer = None  # deleted by hand: the skeleton is no longer shown
        self._shown = False
        self._follow(None)
        if callable(self.on_hidden):
            self.on_hidden()

    def _keypoint_layer(self) -> Points | None:
        """The active keypoint layer with a skeleton; else the one drawn so far, while it is open."""
        viewer = self._viewer()
        active = unwrap(viewer.layers.selection.active) if viewer is not None else None
        if isinstance(active, Points) and marker_style(active).skeleton:
            return active
        source = self._source() if self._source is not None else None
        return source if source is not None and viewer is not None and source in viewer.layers else None

    def _follow(self, layer: Points | None) -> None:
        """Redraw when ``layer``'s markers change (and stop following the previous one)."""
        previous = self._source() if self._source is not None else None
        if previous is layer:
            return
        if previous is not None:
            previous.events.data.disconnect(self.update)
            if hasattr(previous.events, "features"):
                previous.events.features.disconnect(self.update)
        self._source = weakref.ref(layer) if layer is not None else None
        if layer is not None:
            layer.events.data.connect(self.update)
            if hasattr(layer.events, "features"):
                layer.events.features.connect(self.update)

    def update(self, event=None) -> None:
        """Redraw; an add or removal of the layer waits for the next event-loop turn."""
        viewer = self._viewer()
        if viewer is None:
            return
        source = self._keypoint_layer() if self._shown else None
        present = self._layer is not None and self._layer in viewer.layers
        if (source is None) == present:  # the layer is to be added or removed
            if not self._scheduled:
                self._scheduled = True
                later(0, self._apply_scheduled)
            return
        self._apply()

    def _apply_scheduled(self) -> None:
        self._scheduled = False
        self._apply()

    def _apply(self) -> None:
        viewer = self._viewer()
        if viewer is None:
            return
        source = self._keypoint_layer() if self._shown else None
        self._follow(source)
        if source is None:
            self._remove()
            return
        step = viewer.dims.current_step
        vectors = skeleton_vectors(source, int(step[0]) if len(step) else 0)
        if self._layer is not None and self._layer in viewer.layers:
            if len(source.features) == len(source.data):  # napari sets the data before the features
                self._layer.data = vectors
            return
        self._layer = Vectors(
            vectors,
            name=LAYER_NAME,
            edge_width=2,
            edge_color="white",
            opacity=0.6,
            vector_style="line",
            metadata={OVERLAY_KEY: True},
        )
        viewer.add_layer(self._layer)
        viewer.layers.selection.active = source  # adding made the overlay active

    def _remove(self) -> None:
        viewer = self._viewer()
        if self._layer is not None and viewer is not None and self._layer in viewer.layers:
            self._removing = True
            try:
                viewer.layers.remove(self._layer)
            finally:
                self._removing = False
        self._layer = None


def skeleton_checkbox(overlay: SkeletonOverlay, parent=None):
    """The "Show skeleton" checkbox: it shows and hides ``overlay``, and unticks itself when the
    skeleton layer is deleted by hand."""
    from qtpy.QtCore import QSignalBlocker
    from qtpy.QtWidgets import QCheckBox

    box = QCheckBox("Show skeleton", parent=parent)
    box.setToolTip(
        "Join the markers on the frame shown by the project's skeleton (its pairs of bodyparts), "
        "so swapped markers show as crossed lines"
    )
    box.toggled.connect(overlay.set_shown)

    def _deleted() -> None:
        with QSignalBlocker(box):
            box.setChecked(False)

    overlay.on_hidden = _deleted
    return box
