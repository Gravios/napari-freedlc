"""Label the frame on screen with a FreeDLC model: Keypoint controls' **Label frame with fdlc**.

For a FreeDLC workspace video (see :mod:`napari_deeplabcut.core.workspace_reader`), the
button runs ``fdlc propose <video> --image <frame> --relabel --pcutoff P``: FreeDLC runs
the project's latest model on that frame -- on the frame set the model was trained on,
the processed frames by default -- and writes its positions, scaled to original pixels,
to ``proposals.parquet``, labeled frame or not. A marker whose likelihood is below ``P``
(the **P ≥** box beside the button, kept between sessions; 0 places every marker) is
left unplaced. Those markers then replace the frame's markers in the video's labels
layer, as one step of the edit history (Ctrl+Z brings the old ones back); when the
model places none, the frame is left as it was and a message says so. Markers placed
below FreeDLC's default cutoff (only there because P was lowered) are drawn as rings
until they are moved (:mod:`napari_deeplabcut.core.unsure_markers`). The frame
leaves an open proposals layer (saving the labels drops it from ``proposals.parquet``
too). Correct them and save the labels. Only with the labels layer closed do they go
to the proposals layer, to be accepted by saving it.

Beside P, the model: the project's latest (the default), or one of ``models/``
(``--model-id``). **Label all unlabeled frames** does the same for every frame with
no marker in the labels layer yet, in one run and one step of the edit history.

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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from napari.layers import Layer, Points
from qtpy.QtCore import QProcess, Qt
from qtpy.QtWidgets import QComboBox, QDoubleSpinBox, QGridLayout, QMessageBox, QPushButton, QWidget

from napari_deeplabcut.config.input_prefs import input_preferences
from napari_deeplabcut.config.settings import get_fdlc_pcutoff, set_fdlc_pcutoff
from napari_deeplabcut.core.layer_versioning import mark_layer_presentation_changed
from napari_deeplabcut.core.layers import (
    apply_bodypart_sizes,
    keep_and_add_markers,
    keypoint_keys,
    remove_markers,
    replace_frame_markers,
)
from napari_deeplabcut.core.unsure_markers import SURE_LIKELIHOOD, mark_unsure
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
from napari_deeplabcut.ui.errors import reports_errors

logger = logging.getLogger(__name__)

__all__ = [
    "FdlcPanel",
    "add_frame_proposals_to_labels",
    "add_proposals_to_labels",
    "fdlc_command",
    "project_models",
    "show_frame_proposals",
]

BUTTON_TEXT = "Label frame with fdlc"
ALL_BUTTON_TEXT = "Label all unlabeled frames"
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
    added = keep_and_add_markers(existing, keep, new_data, new_features)
    apply_bodypart_sizes(existing, added)  # the new markers' bodypart sizes
    mark_layer_presentation_changed(existing)
    return existing


def _proposals_by_frame(annotation: WorkspaceAnnotation, frames) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    """``proposals.parquet``'s markers on each of ``frames`` that has any: positions (y, x) and features."""
    layer_data = read_proposals_layer(annotation)
    if layer_data is None:
        return {}
    data, props, _ = layer_data
    table_paths = props["metadata"].get("paths") or []
    wanted = set(frames)
    names = [Path(str(table_paths[f])).name for f in np.asarray(data)[:, 0].astype(int)] if len(data) else []
    features = pd.DataFrame(props["properties"])
    found = {}
    for frame in wanted:
        rows = [i for i, name in enumerate(names) if name == frame]
        if rows:
            found[frame] = np.asarray(data, dtype=float)[rows, 1:], features.iloc[rows]
    return found


def _drop_frame(layer: Points, frame: str) -> None:
    """Take ``frame``'s markers out of ``layer`` (an open proposals layer)."""
    shown = (layer.metadata or {}).get("paths") or []
    if not len(layer.data):
        return
    frames = np.asarray(layer.data)[:, 0].astype(int)
    keep = np.array([Path(str(shown[f])).name != frame for f in frames], dtype=bool)
    if keep.all():
        return
    remove_markers(layer, keep)
    mark_layer_presentation_changed(layer)


def add_proposals_to_labels(viewer, annotation: WorkspaceAnnotation, frames) -> dict[str, int] | None:
    """Replace each of ``frames``' markers in ``annotation``'s labels layer with the model's.

    Returns how many markers each frame got. The model's markers are in original
    pixels, as the layer is. A frame the model placed none on keeps its markers. All of
    it is one step of the edit history. The new markers are selected, those placed below
    :data:`~napari_deeplabcut.core.unsure_markers.SURE_LIKELIHOOD` are marked unsure, and
    the frames leave an open proposals layer. None when there is no labels layer (the
    caller then shows the proposals layer instead).
    """
    labels = points_layer_of(viewer, annotation, LABELS_FILE)
    if labels is None:
        return None
    found = _proposals_by_frame(annotation, frames)
    counts: dict[str, int] = {}
    placed: set[tuple] = set()
    unsure: set[tuple] = set()
    for frame in frames:
        index = frame_index(labels, frame)
        positions, features = found.get(frame, (np.zeros((0, 2)), None))
        counts[frame] = 0 if index is None else len(positions)
        if not counts[frame]:
            continue
        rows = np.column_stack([np.full(len(positions), float(index)), positions])
        replace_frame_markers(labels, index, rows, features)
        keys = [(index, *key) for key in keypoint_keys(features)]
        placed.update(keys)
        if "likelihood" in features:
            likely = features["likelihood"].to_numpy(dtype=float)
            unsure.update(key for key, p in zip(keys, likely, strict=True) if p < SURE_LIKELIHOOD)
    if not placed:
        return counts
    apply_bodypart_sizes(labels)  # each bodypart's size, not napari's current size
    mark_layer_presentation_changed(labels)
    data = np.asarray(labels.data)
    rows_by_key = {(int(data[i, 0]), *key): i for i, key in enumerate(keypoint_keys(labels.features))}
    labels.selected_data = {rows_by_key[key] for key in placed if key in rows_by_key}
    mark_unsure(labels, [rows_by_key[key] for key in unsure if key in rows_by_key])
    proposals = points_layer_of(viewer, annotation, PROPOSALS_FILE)
    if proposals is not None:
        for frame, count in counts.items():
            if count:
                _drop_frame(proposals, frame)
    return counts


def add_frame_proposals_to_labels(viewer, annotation: WorkspaceAnnotation, frame: str) -> int | None:
    """:func:`add_proposals_to_labels` for one frame: how many markers it got, or None when no
    labels layer shows it."""
    labels = points_layer_of(viewer, annotation, LABELS_FILE)
    if labels is None or frame_index(labels, frame) is None:
        return None
    return add_proposals_to_labels(viewer, annotation, [frame])[frame]


def project_models(root: Path) -> list[tuple[str, str]]:
    """The models of the project at ``root``, newest first: ``(model_id, description)``."""
    from napari_deeplabcut.core.workspace_annotations import tomllib  # tomli on Python 3.10

    found = []
    models = Path(root) / "models"
    for card in sorted(models.glob("*/model.toml"), reverse=True):  # ids sort oldest first
        try:
            info = tomllib.loads(card.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        parts = [str(info.get("architecture") or "?"), f"on {info['frames']} frames" if info.get("frames") else ""]
        error = (info.get("metrics") or {}).get("mean_error")
        if isinstance(error, (int, float)):
            parts.append(f"mean error {error:.2f} px")
        found.append((card.parent.name, ", ".join(part for part in parts if part)))
    return found


@dataclass(frozen=True)
class _Run:
    """What the running ``fdlc propose`` was asked."""

    annotation: WorkspaceAnnotation
    frames: tuple[str, ...]
    pcutoff: float
    model: str | None  # None: the project's latest
    all_unlabeled: bool  # Label all unlabeled frames, not the frame on screen

    @property
    def what(self) -> str:
        return f"{len(self.frames)} unlabeled frame(s)" if self.all_unlabeled else self.frames[0]


class FdlcPanel(QWidget):
    """**Label frame with fdlc**, its P and model, and **Label all unlabeled frames**.

    Shown while a workspace video's layer is active.
    """

    def __init__(self, viewer, parent: QWidget | None = None):
        super().__init__(parent)
        self.viewer = viewer
        self._process: QProcess | None = None
        self._running: _Run | None = None
        self._models_root: Path | None = None
        self.button = QPushButton(BUTTON_TEXT, self)
        self.button.clicked.connect(reports_errors(BUTTON_TEXT, parent=self)(self.label_current_frame))
        self.pcutoff = QDoubleSpinBox(self)
        self.pcutoff.setPrefix("P ≥ ")
        self.pcutoff.setRange(0.0, 1.0)
        self.pcutoff.setDecimals(2)
        self.pcutoff.setSingleStep(0.05)
        self.pcutoff.setValue(get_fdlc_pcutoff())
        self.pcutoff.setToolTip(
            "The likelihood a model's marker needs to be placed (fdlc propose --pcutoff); lower it to place "
            f"less certain markers, 0 places every marker. Markers placed below {SURE_LIKELIHOOD:g} are drawn as "
            "rings until you move them"
        )
        self.pcutoff.valueChanged.connect(set_fdlc_pcutoff)
        self.model = QComboBox(self)
        self.model.setToolTip("The model that labels (fdlc propose --model-id); models/ of the project")
        self.all_button = QPushButton(ALL_BUTTON_TEXT, self)
        self.all_button.clicked.connect(reports_errors(ALL_BUTTON_TEXT, parent=self)(self.label_unlabeled_frames))
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.button, 0, 0)
        layout.addWidget(self.pcutoff, 0, 1)
        layout.addWidget(self.all_button, 1, 0)
        layout.addWidget(self.model, 1, 1)
        layout.setColumnStretch(0, 1)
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
        """The file name of the frame on screen: the video's image layer's (else ``layer``'s) frame shown."""
        from napari_deeplabcut.core.video_sessions import video_sessions

        sessions = video_sessions(self.viewer)
        session = sessions.session_of(layer) if sessions is not None else None
        if session is not None and session.image is not None:
            names = session.frames()
        else:
            names = [Path(str(p)).name for p in ((layer.metadata or {}).get("paths") or [])]
        step = self.viewer.dims.current_step
        index = int(step[0]) if len(step) else 0
        return names[index] if 0 <= index < len(names) else None

    def unlabeled_frames(self, annotation: WorkspaceAnnotation) -> list[str] | None:
        """The frames with no marker in the open labels layer (edits not saved yet count); None without one."""
        labels = points_layer_of(self.viewer, annotation, LABELS_FILE)
        if labels is None:
            return None
        paths = (labels.metadata or {}).get("paths") or []
        data = np.asarray(labels.data)
        labeled = set(data[:, 0].astype(int)) if len(data) else set()
        return [Path(str(path)).name for i, path in enumerate(paths) if i not in labeled]

    def selected_model(self) -> str | None:
        """The model chosen, or None for the project's latest."""
        return self.model.currentData()

    def _refresh_models(self, root: Path) -> None:
        """List ``root``'s models (newest first, after "latest"), keeping the one chosen when it is still there."""
        chosen = self.selected_model() if self._models_root == root else None
        self._models_root = root
        models = project_models(root)
        self.model.blockSignals(True)
        self.model.clear()
        self.model.addItem("latest model", None)
        for model_id, description in models:
            self.model.addItem(model_id, model_id)
            self.model.setItemData(self.model.count() - 1, description, Qt.ItemDataRole.ToolTipRole)
        index = self.model.findData(chosen) if chosen is not None else -1
        self.model.setCurrentIndex(max(index, 0))
        self.model.blockSignals(False)

    def refresh(self, event=None) -> None:
        target = self.target()
        self.setVisible(target is not None)
        if target is None or self._running is not None:
            return
        annotation, layer = target
        self._refresh_models(Path(annotation.root))
        frame = self.current_frame(layer)
        unlabeled = self.unlabeled_frames(annotation)
        command = fdlc_command()
        self.button.setEnabled(command is not None and frame is not None)
        self.all_button.setEnabled(command is not None and bool(unlabeled))
        for widget in (self.pcutoff, self.model):
            widget.setEnabled(command is not None)
        if command is None:
            missing = "FreeDLC's `fdlc` command was not found: install FreeDLC to label frames with it"
            self.button.setToolTip(missing)
            self.all_button.setToolTip(missing)
            return
        keys = input_preferences().effective_keys(COMMAND_ID)
        self.button.setToolTip(
            f"Run the model on {frame or 'this frame'} and replace the frame's markers with its markers reaching "
            "the likelihood P (Ctrl+Z brings them back); correct them and save the labels"
            + (f" ({' or '.join(keys)})" if keys else "")
        )
        if unlabeled is None:
            self.all_button.setToolTip("Open the video's labels layer to label its unlabeled frames")
        else:
            self.all_button.setToolTip(
                f"Run the model on the {len(unlabeled)} frame(s) with no marker yet and put its markers reaching P "
                "into the labels layer, as one step Ctrl+Z takes back; correct them and save the labels"
            )

    # ------------------------------------------------------------------ running
    def label_current_frame(self) -> None:
        target = self.target()
        if target is None or self._running is not None:
            return
        frame = self.current_frame(target[1])
        if frame is not None:
            self._start(target[0], (frame,), all_unlabeled=False)

    def label_unlabeled_frames(self) -> None:
        target = self.target()
        if target is None or self._running is not None:
            return
        frames = self.unlabeled_frames(target[0])
        if frames:
            self._start(target[0], tuple(frames), all_unlabeled=True)

    def _start(self, annotation: WorkspaceAnnotation, frames: tuple[str, ...], *, all_unlabeled: bool) -> None:
        command = fdlc_command()
        if command is None:
            QMessageBox.information(self, BUTTON_TEXT, "FreeDLC's `fdlc` command was not found; install FreeDLC.")
            return
        run = _Run(annotation, frames, self.pcutoff.value(), self.selected_model(), all_unlabeled)
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.finished.connect(reports_errors(BUTTON_TEXT, parent=self)(self._on_finished))
        process.errorOccurred.connect(reports_errors(BUTTON_TEXT, parent=self)(self._on_error))
        self._process, self._running = process, run
        for widget in (self.button, self.all_button, self.model):
            widget.setEnabled(False)
        (self.all_button if all_unlabeled else self.button).setText(f"Labeling {run.what}…")
        self.viewer.status = f"fdlc: running the model on {run.what}…"
        args = [*command[1:], "propose", annotation.video_id]
        for frame in frames:
            args += ["--image", frame]
        args += ["--relabel", "--pcutoff", f"{run.pcutoff:g}"]
        if run.model is not None:
            args += ["--model-id", run.model]
        args += ["--project", str(annotation.root)]
        logger.info("running %s %s", command[0], " ".join(args))
        process.start(command[0], args)

    def _finish(self) -> tuple[QProcess, _Run]:
        """Free the panel from the run that ended; return its process and what it was asked."""
        process, run = self._process, self._running
        self._process, self._running = None, None
        self.button.setText(BUTTON_TEXT)
        self.all_button.setText(ALL_BUTTON_TEXT)
        process.deleteLater()
        self.refresh()
        return process, run

    def _on_error(self, error) -> None:
        """The process could not start (Qt then never sends ``finished``): say so, and free the buttons."""
        if error != QProcess.ProcessError.FailedToStart or self._process is None:
            return  # a crash or a failed read ends in ``finished`` too
        message, program = self._process.errorString(), self._process.program()
        _, run = self._finish()
        logger.warning("could not start %s: %s", program, message)
        QMessageBox.warning(
            self,
            BUTTON_TEXT,
            f"fdlc could not label {run.what}: {program} did not start ({message}).\n\n"
            "Check that FreeDLC is installed in this environment and that `fdlc --help` runs.",
        )

    def _on_finished(self, exit_code: int, exit_status=None) -> None:
        output = bytes(self._process.readAll()).decode(errors="replace").strip()
        _, run = self._finish()
        lines = [line for line in output.splitlines() if line.strip()]
        if exit_code != 0:
            logger.warning("fdlc propose failed (%s): %s", exit_code, output)
            hint = ""
            if "--relabel" in output:  # a FreeDLC from before `propose --relabel`
                hint = (
                    "\n\nThis FreeDLC has no `fdlc propose --relabel`: update FreeDLC (in its clone: "
                    "git pull, then pip install -e .)."
                )
            QMessageBox.warning(
                self, BUTTON_TEXT, f"fdlc could not label {run.what}:\n\n" + "\n".join(lines[-12:]) + hint
            )
            return
        try:
            counts = add_proposals_to_labels(self.viewer, run.annotation, run.frames)
        except Exception as err:  # in a Qt slot an exception would only reach the log: say so
            logger.exception("putting fdlc's markers for %s into the labels failed", run.what)
            self.viewer.status = f"fdlc: the model's markers for {run.what} could not be placed"
            QMessageBox.warning(
                self,
                BUTTON_TEXT,
                f"fdlc labeled {run.what}, but its markers could not be placed:\n\n"
                f"{type(err).__name__}: {err}\n\nThey are in proposals.parquet; the log has the details.",
            )
            return
        if counts is not None and not run.all_unlabeled and frame_index_of_labels(self.viewer, run) is None:
            labels = points_layer_of(self.viewer, run.annotation, LABELS_FILE)
            raise RuntimeError(
                f"the labels layer {labels.name!r} does not show {run.frames[0]} (its frames are not the video's "
                f"{len(labels.metadata.get('paths') or [])} frames). The markers are in proposals.parquet; "
                "File > Reload video frames, or closing the video's layers and opening it again, reads them in."
            )
        if counts is None:
            # no labels layer: the proposals layer shows the frames
            layer = show_frame_proposals(self.viewer, run.annotation, run.frames)
            if layer is not None:
                self.viewer.layers.selection.active = layer
            self.viewer.status = lines[-1] if lines else f"fdlc: labeled {run.what}"
            return
        self.viewer.layers.selection.active = points_layer_of(self.viewer, run.annotation, LABELS_FILE)
        placed = sum(counts.values())
        if placed:
            where = run.frames[0] if not run.all_unlabeled else f"{sum(1 for n in counts.values() if n)} frame(s)"
            self.viewer.status = f"fdlc: {placed} marker(s) on {where} from the model; correct them and save the labels"
            return
        unchanged = "the frames are unchanged" if run.all_unlabeled else "the frame is unchanged"
        self.viewer.status = f"fdlc: no marker on {run.what} reached P ≥ {run.pcutoff:.2f}; {unchanged}"
        QMessageBox.information(
            self,
            BUTTON_TEXT,
            f"The model placed no marker on {run.what}: none reached the likelihood P ≥ {run.pcutoff:.2f}, so "
            f"{unchanged}.\n\nLower P (beside the button) to place less certain markers; 0 places every marker.",
        )


def frame_index_of_labels(viewer, run: _Run) -> int | None:
    """Where the labels layer shows the one frame of ``run`` (None when no labels layer shows it)."""
    labels = points_layer_of(viewer, run.annotation, LABELS_FILE)
    return frame_index(labels, run.frames[0]) if labels is not None else None
