"""Label the frame on screen with a FreeDLC model: Keypoint controls' **Label frame with fdlc**.

For a FreeDLC workspace video (see :mod:`napari_deeplabcut.core.workspace_reader`), the
button runs ``fdlc propose <video> --image <frame>``: FreeDLC runs the project's latest
model on that frame and writes its positions to ``proposals.parquet``. They then come
up in the video's proposals layer, to be corrected and accepted by saving that layer,
like the proposals of ``fdlc extract --from-run``.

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
from napari_deeplabcut.core.layer_versioning import mark_layer_presentation_changed
from napari_deeplabcut.core.workspace_annotations import (
    LABELS_FILE,
    PROPOSALS_FILE,
    WorkspaceAnnotation,
    find_workspace_annotation,
)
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

__all__ = ["FdlcPanel", "fdlc_command", "show_frame_proposals"]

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


def _workspace_layer(layer, file_name: str, annotation: WorkspaceAnnotation | None = None):
    """The annotation a layer was read from, when it is that video's ``file_name`` table."""
    if not isinstance(layer, Points):
        return None
    io = (layer.metadata or {}).get("io") or {}
    if io.get("source_relpath_posix") != file_name or not io.get("project_root"):
        return None
    found = find_workspace_annotation(io["project_root"])
    if found is None or (annotation is not None and found != annotation):
        return None
    return found


def _layer_of(viewer, annotation: WorkspaceAnnotation, file_name: str) -> Points | None:
    for layer in viewer.layers:
        if _workspace_layer(layer, file_name, annotation) is not None:
            return layer
    return None


def _frame_index(layer: Points, name: str) -> int | None:
    for i, path in enumerate((layer.metadata or {}).get("paths") or []):
        if Path(str(path)).name == name:
            return i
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
    existing = _layer_of(viewer, annotation, PROPOSALS_FILE)
    if existing is None:
        return viewer.add_layer(Layer.create(*layer_data))

    data, props, _ = layer_data
    table_paths = props["metadata"].get("paths") or []
    rows = [i for i, frame in enumerate(np.asarray(data)[:, 0].astype(int)) if Path(table_paths[frame]).name in names]
    new_data = np.asarray(data, dtype=float)[rows]
    for row in new_data:  # the table's frame numbering -> the layer's (the image layer's)
        row[0] = _frame_index(existing, Path(table_paths[int(row[0])]).name)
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
    mark_layer_presentation_changed(existing)
    return existing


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
            annotation = _workspace_layer(layer, file_name)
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
                "proposals layer; correct them there, and save that layer to accept them"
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
        labels = _layer_of(self.viewer, annotation, LABELS_FILE)
        index = _frame_index(labels, frame) if labels is not None else None
        if index is not None and len(labels.data) and np.any(np.asarray(labels.data)[:, 0].astype(int) == index):
            self.viewer.status = f"{frame} already has labels; fdlc proposes markers for unlabeled frames"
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
        layer = show_frame_proposals(self.viewer, annotation, [frame])
        if layer is not None:
            self.viewer.layers.selection.active = layer
        self.viewer.status = lines[-1] if lines else f"fdlc: labeled {frame}"
