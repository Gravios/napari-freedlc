# src/napari_deeplabcut/ui/ui_dialogs/save.py
"""Saving: a FreeDLC workspace video's labels layer goes to its ``labels.parquet``.

napari-freedlc keeps labels only in FreeDLC workspace videos (core/workspace_save.py).
Saving its proposals layer accepts the proposals as labels. A keypoint layer with no
video behind it -- the schema of a ``config.yaml`` or a ``project.toml`` -- has nowhere
to save to, and the save says how to open a video. Any other layer (a tracking result,
a layer of another plugin) is saved with napari's own writers, to a file the person picks.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from napari.layers import Points
from napari.utils.history import get_save_history
from qtpy.QtWidgets import QFileDialog, QMessageBox

from ...core.layer_record import LayerRole, record_of
from ...core.video_sessions import save_baseline
from ...core.workspace_config import WORKSPACE_SAVE_MESSAGE, workspace_project_root
from ...core.workspace_save import (
    accept_proposals_layer,
    preview_labels_save,
    save_labels_layer,
    workspace_labels_annotation,
    workspace_proposals_annotation,
)
from ..dialogs import maybe_confirm_overwrite

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ...core.layer_lifecycle.manager import LayerLifecycleManager
    from ...core.trails import TrailsController

__all__ = ["PointsLayerSaveWorkflow", "SaveOutcome", "NO_VIDEO_MESSAGE"]

NO_VIDEO_MESSAGE = (
    "{name} holds a keypoint schema, not a video's labels: napari-freedlc saves labels into "
    "a FreeDLC workspace video. Open the video's folder, <project>/sources/annotations/<video_id>, "
    "or run `fdlc annotate <video_id> --project <project>`, and label there."
)


@dataclass(slots=True)
class SaveOutcome:
    saved: bool
    status_message: str | None = None
    notes: tuple[str, ...] = ()  # what the save found changed on disk meanwhile and kept


class PointsLayerSaveWorkflow:
    """Keypoint controls' Save: workspace labels to their video, other layers through napari."""

    def __init__(
        self,
        *,
        parent,
        viewer,
        layer_manager: LayerLifecycleManager,
        trails_controller: TrailsController,
        trail_checkbox_getter: Callable[[], bool],
        logger: logging.Logger,
    ) -> None:
        self.parent = parent
        self.viewer = viewer
        self.layer_manager = layer_manager
        self.trails_controller = trails_controller
        self.trail_checkbox_getter = trail_checkbox_getter
        self.logger = logger

    def save_layers(self, *, selected: bool = False) -> SaveOutcome:
        selected_layers = list(self.viewer.layers.selection)

        msg = ""
        if not len(self.viewer.layers):
            msg = "There are no layers in the viewer to save."
        elif selected and not len(selected_layers):
            msg = "Please select a Points layer to save."
        if msg:
            QMessageBox.warning(self.parent, "Nothing to save", msg, QMessageBox.StandardButton.Ok)
            return SaveOutcome(saved=False)

        if len(selected_layers) == 1 and isinstance(selected_layers[0], Points):
            layer = selected_layers[0]
            annotation = workspace_labels_annotation(layer)
            if annotation is not None:
                return self._save_workspace_labels(layer, annotation)
            proposals_of = workspace_proposals_annotation(layer)
            if proposals_of is not None:
                return self._accept_proposals(layer, proposals_of)
            if self._is_schema_layer(layer):
                return self._refuse_schema_layer(layer)

        # a tracking result, the proposals, a layer of another plugin: napari's own writers
        return self._save_with_napari(selected=selected, selected_layers=selected_layers)

    # ------------------------------------------------------------------ #
    # A FreeDLC workspace video's labels                                 #
    # ------------------------------------------------------------------ #

    def _save_workspace_labels(self, layer: Points, annotation) -> SaveOutcome:
        """Write the layer into its video's ``labels.parquet`` (core/workspace_save.py)."""
        try:
            baseline = save_baseline(self.viewer, annotation)
            report = preview_labels_save(layer, annotation, baseline)
        except Exception as e:
            self.logger.exception("Failed to prepare the save of %r", layer.name)
            QMessageBox.warning(
                self.parent,
                "Cannot save keypoints",
                f"Something went wrong while preparing this layer for saving:\n{e}",
                QMessageBox.StandardButton.Ok,
            )
            return SaveOutcome(saved=False)
        if report is not None and not maybe_confirm_overwrite(parent=self.parent, report=report):
            self.logger.debug("Save cancelled.")
            return SaveOutcome(saved=False)
        written = save_labels_layer(layer, annotation, baseline)
        self.logger.debug("Saved %r to %s", layer.name, written)
        self._persist_folder_ui_state_for_layers([layer])
        notes = tuple(baseline.pop_notes()) if baseline is not None else ()
        return SaveOutcome(saved=True, status_message="Data successfully saved", notes=notes)

    def _accept_proposals(self, layer: Points, annotation) -> SaveOutcome:
        """Saving the proposals layer accepts its markers as the video's labels."""
        written = accept_proposals_layer(layer, annotation, save_baseline(self.viewer, annotation))
        self.logger.debug("Accepted the proposals of %r into %s", layer.name, written)
        return SaveOutcome(saved=True, status_message="Proposals saved as labels")

    # ------------------------------------------------------------------ #
    # A keypoint schema with no video                                    #
    # ------------------------------------------------------------------ #

    def _is_schema_layer(self, layer: Points) -> bool:
        return record_of(layer).role is LayerRole.SCHEMA

    def _refuse_schema_layer(self, layer: Points) -> SaveOutcome:
        root = workspace_project_root(record_of(layer).project)
        if root is not None:
            text = WORKSPACE_SAVE_MESSAGE.format(root=root)
        else:
            text = NO_VIDEO_MESSAGE.format(name=layer.name)
        title = "Cannot save into a FreeDLC workspace" if root is not None else "No video to save these labels to"
        QMessageBox.warning(self.parent, title, text, QMessageBox.StandardButton.Ok)
        return SaveOutcome(saved=False)

    # ------------------------------------------------------------------ #
    # Anything else: napari's writers                                    #
    # ------------------------------------------------------------------ #

    def _save_with_napari(self, *, selected: bool, selected_layers: list) -> SaveOutcome:
        dlg = QFileDialog()
        hist = get_save_history()
        dlg.setHistory(hist)
        dir_hint = hist[0] if hist and hist[0] else str(Path.home())

        filename, _ = dlg.getSaveFileName(
            caption=f"Save {'selected' if selected else 'all'} layers",
            dir=dir_hint,
        )
        if not filename:
            return SaveOutcome(saved=False)

        self.viewer.layers.save(filename, selected=selected)

        if selected:
            candidate_layers = [ly for ly in selected_layers if isinstance(ly, Points)]
        else:
            candidate_layers = list(self.layer_manager.managed_points_layers())
        if candidate_layers:
            self._persist_folder_ui_state_for_layers(candidate_layers)
        return SaveOutcome(saved=True, status_message="Data successfully saved")

    def _persist_folder_ui_state_for_layers(self, layers: Iterable[Points]) -> None:
        try:
            checked = bool(self.trail_checkbox_getter())
            for layer in layers:
                if layer in self.viewer.layers:
                    self.trails_controller.persist_folder_ui_state_for_points_layer(
                        layer,
                        checkbox_checked=checked,
                    )
        except Exception:
            self.logger.debug("Failed to persist folder UI state after save", exc_info=True)
