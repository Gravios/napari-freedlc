"""Label the frame on screen with a FreeDLC model: Keypoint controls' **Label frame with fdlc**.

For a FreeDLC workspace video (see :mod:`napari_deeplabcut.core.workspace_reader`), the
button runs ``fdlc propose <video> --image <frame> --relabel --pcutoff P``: FreeDLC runs
the project's latest model on that frame -- on the frame set the model was trained on,
the processed frames by default -- and writes its positions, scaled to original pixels,
to ``proposals.parquet``, labeled frame or not. A marker whose likelihood is below ``P``
(the **P ≥** box beside the button, kept between sessions; 0 places every marker) is
left unplaced. Those markers then replace the frame's markers in the video's labels
layer, as one step of the edit history (Ctrl+Z brings the old ones back); when the
model places none, the frame is left as it was and a message says so. The frame
leaves an open proposals layer (saving the labels drops it from ``proposals.parquet``
too). Correct them and save the labels. Only with the labels layer closed do they go
to the proposals layer, to be accepted by saving it.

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
from qtpy.QtWidgets import QDoubleSpinBox, QHBoxLayout, QMessageBox, QPushButton, QWidget

from napari_deeplabcut.config.input_prefs import input_preferences
from napari_deeplabcut.config.settings import get_fdlc_pcutoff, set_fdlc_pcutoff
from napari_deeplabcut.core.layer_versioning import mark_layer_presentation_changed
from napari_deeplabcut.core.layers import apply_bodypart_sizes, replace_frame_markers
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
    """Replace ``frame``'s markers in ``annotation``'s labels layer with the model's; return how many.

    The model's markers are in original pixels, as the layer is. When it placed none,
    the frame keeps its markers. The new markers are selected, and the frame leaves an
    open proposals layer. None when no labels layer shows that frame (the caller then
    shows the proposals layer instead).
    """
    labels = points_layer_of(viewer, annotation, LABELS_FILE)
    index = frame_index(labels, frame) if labels is not None else None
    if index is None:
        return None
    found = _frame_proposals(annotation, frame)
    if found is None or not len(found[0]):
        return 0
    positions, features = found
    rows = np.column_stack([np.full(len(positions), float(index)), positions])
    placed = replace_frame_markers(labels, index, rows, features)
    apply_bodypart_sizes(labels)  # each bodypart's size, not napari's current size
    mark_layer_presentation_changed(labels)
    labels.selected_data = set(placed)
    proposals = points_layer_of(viewer, annotation, PROPOSALS_FILE)
    if proposals is not None:
        _drop_frame(proposals, frame)
    return len(placed)


class FdlcPanel(QWidget):
    """The **Label frame with fdlc** button; shown while a workspace video's layer is active."""

    def __init__(self, viewer, parent: QWidget | None = None):
        super().__init__(parent)
        self.viewer = viewer
        self._process: QProcess | None = None
        self._running: tuple[WorkspaceAnnotation, str, float] | None = None  # video, frame, P
        self.button = QPushButton(BUTTON_TEXT, self)
        self.button.clicked.connect(self.label_current_frame)
        self.pcutoff = QDoubleSpinBox(self)
        self.pcutoff.setPrefix("P ≥ ")
        self.pcutoff.setRange(0.0, 1.0)
        self.pcutoff.setDecimals(2)
        self.pcutoff.setSingleStep(0.05)
        self.pcutoff.setValue(get_fdlc_pcutoff())
        self.pcutoff.setToolTip(
            "The likelihood a model's marker needs to be placed (fdlc propose --pcutoff); "
            "lower it to place less certain markers, 0 places every marker"
        )
        self.pcutoff.valueChanged.connect(set_fdlc_pcutoff)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.button, 1)
        layout.addWidget(self.pcutoff)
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
        self.pcutoff.setEnabled(command is not None)
        if command is None:
            self.button.setToolTip("FreeDLC's `fdlc` command was not found: install FreeDLC to label frames with it")
        else:
            keys = input_preferences().effective_keys(COMMAND_ID)
            self.button.setToolTip(
                f"Run the project's latest model on {frame or 'this frame'} and replace the frame's markers "
                "with its markers reaching the likelihood P (Ctrl+Z brings them back); correct them and "
                "save the labels" + (f" ({' or '.join(keys)})" if keys else "")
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
        command = fdlc_command()
        if command is None:
            QMessageBox.information(self, BUTTON_TEXT, "FreeDLC's `fdlc` command was not found; install FreeDLC.")
            return

        pcutoff = self.pcutoff.value()
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_error)
        self._process, self._running = process, (annotation, frame, pcutoff)
        self.button.setEnabled(False)
        self.button.setText(f"Labeling {frame}…")
        self.viewer.status = f"fdlc: running the model on {frame}…"
        args = [
            *command[1:],
            "propose",
            annotation.video_id,
            "--image",
            frame,
            "--relabel",
            "--pcutoff",
            f"{pcutoff:g}",
            "--project",
            str(annotation.root),
        ]
        logger.info("running %s %s", command[0], " ".join(args))
        process.start(command[0], args)

    def _on_error(self, error) -> None:
        """The process could not start (Qt then never sends ``finished``): say so, and free the button."""
        if error != QProcess.ProcessError.FailedToStart or self._process is None:
            return  # a crash or a failed read ends in ``finished`` too
        process, (_, frame, _) = self._process, self._running
        self._process, self._running = None, None
        self.button.setText(BUTTON_TEXT)
        message = process.errorString()
        program = process.program()
        process.deleteLater()
        self.refresh()
        logger.warning("could not start %s: %s", program, message)
        QMessageBox.warning(
            self,
            BUTTON_TEXT,
            f"fdlc could not label {frame}: {program} did not start ({message}).\n\n"
            "Check that FreeDLC is installed in this environment and that `fdlc --help` runs.",
        )

    def _on_finished(self, exit_code: int, exit_status=None) -> None:
        process, (annotation, frame, pcutoff) = self._process, self._running
        output = bytes(process.readAll()).decode(errors="replace").strip()
        self._process, self._running = None, None
        self.button.setText(BUTTON_TEXT)
        process.deleteLater()
        self.refresh()
        lines = [line for line in output.splitlines() if line.strip()]
        if exit_code != 0:
            logger.warning("fdlc propose failed (%s): %s", exit_code, output)
            hint = ""
            if "--relabel" in output:  # a FreeDLC from before `propose --relabel`
                hint = (
                    "\n\nThis FreeDLC has no `fdlc propose --relabel`: update FreeDLC (in its clone: "
                    "git pull, then pip install -e .)."
                )
            QMessageBox.warning(self, BUTTON_TEXT, f"fdlc could not label {frame}:\n\n" + "\n".join(lines[-12:]) + hint)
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
            self.viewer.status = f"fdlc: {added} marker(s) on {frame} from the model; correct them and save the labels"
            return
        self.viewer.status = f"fdlc: no marker on {frame} reached P ≥ {pcutoff:.2f}; the frame is unchanged"
        QMessageBox.information(
            self,
            BUTTON_TEXT,
            f"The model placed no marker on {frame}: none reached the likelihood P ≥ {pcutoff:.2f}, so the "
            "frame is unchanged.\n\nLower P (beside the button) to place less certain markers; 0 places "
            "every marker.",
        )
