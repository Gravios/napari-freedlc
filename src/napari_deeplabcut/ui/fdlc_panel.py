"""Label the frame on screen with a FreeDLC model: Keypoint controls' **Label frame with fdlc**.

For a FreeDLC workspace video (see :mod:`napari_deeplabcut.core.workspace_reader`), the
button runs ``fdlc propose <video> --image <frame>``: FreeDLC runs the project's latest
model on that frame and writes its positions to ``proposals.parquet``. Those markers are
then added to the video's labels layer on that frame, as one step of the edit history:
keypoints the frame already has are left as they are, and the frame leaves an open
proposals layer (saving the labels drops it from ``proposals.parquet`` too). Correct
them there and save the labels. Only with no labels layer open (``proposals.parquet``
opened on its own) do they go to the proposals layer, to be accepted by saving it.

FreeDLC runs in a separate process (``QProcess``), so napari stays responsive while the
model loads, and the plugin needs neither FreeDLC nor torch. The command is the
``fdlc`` on ``PATH``, else ``python -m deeplabcut.workspace.cli`` with napari's own
interpreter when FreeDLC is installed there.
"""

from __future__ import annotations

import importlib.util
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from napari.layers import Layer, Points
from qtpy.QtCore import QProcess
from qtpy.QtWidgets import QHBoxLayout, QMessageBox, QPushButton, QWidget

from napari_deeplabcut.config.input_prefs import input_preferences
from napari_deeplabcut.core import keypoints
from napari_deeplabcut.core.layer_versioning import mark_layer_presentation_changed
from napari_deeplabcut.core.layers import append_markers, apply_bodypart_sizes, keypoint_keys
from napari_deeplabcut.core.workspace_annotations import (
    LABELS_FILE,
    PROPOSALS_FILE,
    WorkspaceAnnotation,
)
from napari_deeplabcut.core.workspace_layers import frame_index, points_layer_of, workspace_annotation_of
from napari_deeplabcut.core.workspace_reader import read_proposals_layer
from napari_deeplabcut.events import (
    ActiveLayerChanged,
    FrameChanged,
    KeybindingsChanged,
    app_bus,
    event_bus,
    unwrap,
)

logger = logging.getLogger(__name__)

__all__ = ["FdlcPanel", "add_frame_proposals_to_labels", "fdlc_command", "show_frame_proposals"]

BUTTON_TEXT = "Label frame with fdlc"
#: the shortcut command (Shift+L by default; see config/keybinds.py)
COMMAND_ID = "annotation.label_frame_with_fdlc"


def fdlc_command() -> list[str] | None:
    """How to run FreeDLC's command line here, or None when it is not installed."""
    found = shutil.which("fdlc")
    if found:
        return [found]
    if importlib.util.find_spec("deeplabcut") is not None:  # does not import it
        return [sys.executable, "-m", "deeplabcut.workspace.cli"]
    return None


def show_frame_proposals(viewer, annotation: WorkspaceAnnotation, names) -> Points | None:
    """Show ``annotation``'s proposals for the frames ``names`` (read from ``proposals.parquet``).

    In an open proposals layer the points of those frames are replaced and the rest --
    with any edits not saved yet -- are kept; without one, the proposals layer is added.
    Returns the proposals layer (None when there are no proposals).
    """
    names = set(names)
    layer_data = read_proposals_layer(annotation)
    if layer_data is None:
        return None
    existing = points_layer_of(viewer, annotation, PROPOSALS_FILE)
    if existing is None:
        return viewer.add_layer(Layer.create(*layer_data))

    data, props, _ = layer_data
    table_paths = props["metadata"].get("paths") or []
    rows = [i for i, frame in enumerate(np.asarray(data)[:, 0].astype(int)) if Path(table_paths[frame]).name in names]
    new_data = np.asarray(data, dtype=float)[rows]
    for row in new_data:  # the table's frame numbering -> the layer's (the image layer's)
        row[0] = frame_index(existing, Path(table_paths[int(row[0])]).name)
    new_features = pd.DataFrame(props["properties"]).iloc[rows].reindex(columns=existing.features.columns)

    shown = (existing.metadata or {}).get("paths") or []
    old_frames = np.asarray(existing.data)[:, 0].astype(int) if len(existing.data) else np.zeros(0, int)
    keep = np.array([Path(str(shown[f])).name not in names for f in old_frames], dtype=bool)
    # read before assigning the data: napari resets the features when the data is set
    features = pd.concat([existing.features[keep], new_features], ignore_index=True)
    data = np.vstack([np.asarray(existing.data)[keep], new_data]) if len(new_data) else np.asarray(existing.data)[keep]
    existing.data = data
    existing.features = features
    existing.refresh_colors(update_color_mapping=False)
    apply_bodypart_sizes(existing)  # napari resized the per-point sizes from the end
    mark_layer_presentation_changed(existing)
    return existing


def _frame_proposals(annotation: WorkspaceAnnotation, frame: str):
    """``proposals.parquet``'s markers on ``frame``: positions (y, x) and features, or None."""
    layer_data = read_proposals_layer(annotation)
    if layer_data is None:
        return None
    data, props, _ = layer_data
    table_paths = props["metadata"].get("paths") or []
    frames = np.asarray(data)[:, 0].astype(int) if len(data) else np.zeros(0, int)
    rows = [i for i, f in enumerate(frames) if Path(str(table_paths[f])).name == frame]
    return np.asarray(data, dtype=float)[rows, 1:], pd.DataFrame(props["properties"]).iloc[rows]


def _drop_frame(layer: Points, frame: str) -> None:
    """Take ``frame``'s markers out of ``layer`` (an open proposals layer)."""
    shown = (layer.metadata or {}).get("paths") or []
    if not len(layer.data):
        return
    frames = np.asarray(layer.data)[:, 0].astype(int)
    keep = np.array([Path(str(shown[f])).name != frame for f in frames], dtype=bool)
    if keep.all():
        return
    features = layer.features[keep].reset_index(drop=True)  # read before the data is set
    layer.data = np.asarray(layer.data)[keep]
    layer.features = features
    layer.refresh_colors(update_color_mapping=False)
    apply_bodypart_sizes(layer)
    mark_layer_presentation_changed(layer)


def add_frame_proposals_to_labels(viewer, annotation: WorkspaceAnnotation, frame: str) -> int | None:
    """Add the model's markers on ``frame`` to ``annotation``'s labels layer; return how many.

    Keypoints the frame already has in the layer are left as they are. The frame leaves an
    open proposals layer. The added markers are selected. None when no labels layer shows
    that frame (the caller then shows the proposals layer instead).
    """
    labels = points_layer_of(viewer, annotation, LABELS_FILE)
    index = frame_index(labels, frame) if labels is not None else None
    if index is None:
        return None
    found = _frame_proposals(annotation, frame)
    if found is None:
        return 0
    positions, features = found
    data = np.asarray(labels.data)
    on_frame = data[:, 0].astype(int) == index if len(data) else np.zeros(0, bool)
    present = set(keypoint_keys(labels.features[on_frame])) if len(data) else set()
    take = np.array([key not in present for key in keypoint_keys(features)], dtype=bool)
    if take.any():
        rows = np.column_stack([np.full(int(take.sum()), float(index)), positions[take]])
        added = append_markers(labels, rows, features[take])
        apply_bodypart_sizes(labels)  # each bodypart's size, not napari's current size
        mark_layer_presentation_changed(labels)
        labels.selected_data = set(added)
    proposals = points_layer_of(viewer, annotation, PROPOSALS_FILE)
    if proposals is not None:
        _drop_frame(proposals, frame)
    return int(take.sum())


def _all_keypoints_on(layer: Points, index: int) -> bool:
    """Whether every keypoint of ``layer`` is already placed on frame ``index``."""
    data = np.asarray(layer.data)
    if not len(data):
        return False
    on_frame = data[:, 0].astype(int) == index
    if not on_frame.any():
        return False
    store = keypoints.store_of(layer)
    if store is None:
        return True  # cannot tell what is missing: treat a labeled frame as done
    wanted = {(kp.label, kp.id or "") for kp in store._keypoints}
    return wanted <= set(keypoint_keys(layer.features[on_frame]))


class FdlcPanel(QWidget):
    """The **Label frame with fdlc** button; shown while a workspace video's layer is active."""

    def __init__(self, viewer, parent: QWidget | None = None):
        super().__init__(parent)
        self.viewer = viewer
        self._process: QProcess | None = None
        self._running: tuple[WorkspaceAnnotation, str] | None = None
        self.button = QPushButton(BUTTON_TEXT, self)
        self.button.clicked.connect(self.label_current_frame)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.button)
        bus = event_bus(viewer)
        bus.subscribe(ActiveLayerChanged, self.refresh, owner=self)
        bus.subscribe(FrameChanged, self.refresh, owner=self)
        app_bus().subscribe(KeybindingsChanged, self.refresh, owner=self)  # the key in the tooltip
        self.refresh()

    # ------------------------------------------------------------------ state
    def target(self) -> tuple[WorkspaceAnnotation, Points] | None:
        """The workspace video of the active layer, and that layer."""
        layer = unwrap(self.viewer.layers.selection.active)
        for file_name in (LABELS_FILE, PROPOSALS_FILE):
            annotation = workspace_annotation_of(layer, file_name)
            if annotation is not None:
                return annotation, layer
        return None

    def current_frame(self, layer: Points) -> str | None:
        """The file name of the frame on screen."""
        paths = (layer.metadata or {}).get("paths") or []
        step = self.viewer.dims.current_step
        index = int(step[0]) if len(step) else 0
        return Path(str(paths[index])).name if 0 <= index < len(paths) else None

    def refresh(self, event=None) -> None:
        target = self.target()
        self.setVisible(target is not None)
        if target is None or self._running is not None:
            return
        frame = self.current_frame(target[1])
        command = fdlc_command()
        self.button.setEnabled(command is not None and frame is not None)
        if command is None:
            self.button.setToolTip("FreeDLC's `fdlc` command was not found: install FreeDLC to label frames with it")
        else:
            keys = input_preferences().effective_keys(COMMAND_ID)
            self.button.setToolTip(
                f"Run the project's latest model on {frame or 'this frame'} and add its markers to the "
                "labels, for the keypoints the frame does not have yet; correct them and save"
                + (f" ({' or '.join(keys)})" if keys else "")
            )

    # ------------------------------------------------------------------ running
    def label_current_frame(self) -> None:
        target = self.target()
        if target is None or self._running is not None:
            return
        annotation, layer = target
        frame = self.current_frame(layer)
        if frame is None:
            return
        labels = points_layer_of(self.viewer, annotation, LABELS_FILE)
        index = frame_index(labels, frame) if labels is not None else None
        if index is not None and _all_keypoints_on(labels, index):
            self.viewer.status = f"{frame} already has every keypoint"
            return
        command = fdlc_command()
        if command is None:
            QMessageBox.information(self, BUTTON_TEXT, "FreeDLC's `fdlc` command was not found; install FreeDLC.")
            return

        process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.finished.connect(self._on_finished)
        self._process, self._running = process, (annotation, frame)
        self.button.setEnabled(False)
        self.button.setText(f"Labeling {frame}…")
        self.viewer.status = f"fdlc: running the model on {frame}…"
        args = [*command[1:], "propose", annotation.video_id, "--image", frame, "--project", str(annotation.root)]
        logger.info("running %s %s", command[0], " ".join(args))
        process.start(command[0], args)

    def _on_finished(self, exit_code: int, exit_status=None) -> None:
        process, (annotation, frame) = self._process, self._running
        output = bytes(process.readAll()).decode(errors="replace").strip()
        self._process, self._running = None, None
        self.button.setText(BUTTON_TEXT)
        process.deleteLater()
        self.refresh()
        lines = [line for line in output.splitlines() if line.strip()]
        if exit_code != 0:
            logger.warning("fdlc propose failed (%s): %s", exit_code, output)
            QMessageBox.warning(self, BUTTON_TEXT, f"fdlc could not label {frame}:\n\n" + "\n".join(lines[-12:]))
            return
        added = add_frame_proposals_to_labels(self.viewer, annotation, frame)
        if added is None:  # no labels layer shows the frame: the proposals layer does
            layer = show_frame_proposals(self.viewer, annotation, [frame])
            if layer is not None:
                self.viewer.layers.selection.active = layer
            self.viewer.status = lines[-1] if lines else f"fdlc: labeled {frame}"
            return
        self.viewer.layers.selection.active = points_layer_of(self.viewer, annotation, LABELS_FILE)
        if added:
            self.viewer.status = f"fdlc: added {added} marker(s) to {frame}; correct them and save the labels"
        else:  # FreeDLC's own words: below the pcutoff, or the frame's labels are saved
            self.viewer.status = lines[-1] if lines else f"fdlc: no marker to add to {frame}"
