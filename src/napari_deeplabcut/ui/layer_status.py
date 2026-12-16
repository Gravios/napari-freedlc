"""The layer status panel's behaviour: what it shows for the active layer, and its size slider.

:class:`LayerStatus` owns the panel (ui/layer_stats.py). It refreshes the folder, the
label progress and the point size when the bus says something changed -- label progress,
the active layer, or an edit of the active layer once it settles -- and writes a size the
user sets to the layer, and on release to the project (FreeDLC's project.toml through
the FreeDLC panel, or config.yaml).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from napari.layers import Points
from pydantic import ValidationError
from qtpy.QtWidgets import QWidget

from napari_deeplabcut.core.config_sync import (
    load_point_size_from_config,
    resolve_config_path_from_layer,
    save_point_size_to_config,
)
from napari_deeplabcut.core.layer_record import LayerRole, project_of, record_of
from napari_deeplabcut.core.layer_versioning import mark_layer_presentation_changed
from napari_deeplabcut.core.layers import (
    compute_label_progress,
    get_first_video_image_layer,
    get_uniform_point_size,
    infer_folder_display_name,
    set_uniform_point_size,
)
from napari_deeplabcut.core.metadata import read_points_meta
from napari_deeplabcut.core.workspace_annotations import LABELS_FILE, PROPOSALS_FILE
from napari_deeplabcut.core.workspace_config import workspace_project_root
from napari_deeplabcut.core.workspace_layers import workspace_annotation_of
from napari_deeplabcut.events import DEFAULT_LAYER_KINDS, ActiveLayerChanged, LabelProgressChanged, LayerEdited, unwrap
from napari_deeplabcut.ui.layer_stats import LayerStatusPanel

logger = logging.getLogger(__name__)

#: how long an edit must settle before the panel is refreshed (adding one point reports
#: data, properties and size; a drag reports data on every step)
STATUS_REFRESH_MS = 100


def view_only_note(layer) -> str:
    """What to tell about a keypoint schema layer: it is not saved; labels live in a workspace video."""
    if layer is None or record_of(layer).role is not LayerRole.SCHEMA:
        return ""
    root = workspace_project_root(project_of(layer))
    where = f"--project {root}" if root is not None else "--project <project>"
    return (
        "View only: this layer is a keypoint schema, not a video's labels, so it is not saved. "
        f"To label, open a workspace video's folder, or run `fdlc annotate <video_id> {where}`."
    )


class LayerStatus:
    """The layer status panel and what it follows."""

    def __init__(
        self,
        viewer,
        *,
        manager,
        bus,
        set_workspace_dotsize: Callable[[Path, int], None],
        parent: QWidget,
    ) -> None:
        self.viewer = viewer
        self._manager = manager
        self._set_workspace_dotsize = set_workspace_dotsize
        self.panel = LayerStatusPanel(parent, viewer=viewer)
        self.panel.point_size_changed.connect(self._size_changed)
        self.panel.point_size_commit_requested.connect(self.commit_size)
        # handlers are looked up when called (lambdas), so tests can replace them
        bus.subscribe(LabelProgressChanged, lambda e: self.refresh(), owner=parent)
        bus.subscribe(ActiveLayerChanged, lambda e: self.refresh(), owner=parent)
        bus.subscribe(
            LayerEdited,
            lambda e: self.refresh(),
            owner=parent,
            where=lambda e: (
                e.finished and e.kind in DEFAULT_LAYER_KINDS and e.layer is unwrap(viewer.layers.selection.active)
            ),
            debounce_ms=STATUS_REFRESH_MS,
        )

    def keypoint_layer(self) -> Points | None:
        active = self.viewer.layers.selection.active
        if not isinstance(active, Points):
            return None

        try:
            res = read_points_meta(active, migrate_legacy=True, drop_controls=True, drop_header=False)
        except Exception:
            logger.debug("Could not read the active layer's metadata", exc_info=True)
            return None

        if isinstance(res, ValidationError):
            return None

        if getattr(res, "header", None) is None:
            return None

        return active

    def refresh(self) -> None:
        active_layer = self.viewer.layers.selection.active
        active_dlc_points = self.keypoint_layer()
        # the session's frames, else a plain video file's (a video is no session's image)
        active_image = self._manager.active_dlc_image_layer() or get_first_video_image_layer(self.viewer)
        fallback_n_frames = None
        try:
            if active_image is not None and active_image.data.ndim == 4:  # (T, H, W, C)
                fallback_n_frames = int(active_image.data.shape[0])
        except Exception:
            logger.debug("Refresh layer stats - Failed to determine frame count from active image layer", exc_info=True)

        folder_name = infer_folder_display_name(
            active_image if active_image is not None else active_layer,
            fallback_root=self._manager.image_root,
        )
        project_path = self._manager.project_path
        self.panel.set_folder_name(folder_name, full_path=project_path)

        self.panel.set_note(view_only_note(active_dlc_points))

        # No active layer or not a Points layer at all
        if active_layer is None or not isinstance(active_layer, Points):
            self.panel.set_no_active_points_layer()
            return

        # Active layer is a Points layer, but not a valid DLC points layer
        if active_dlc_points is None:
            self.panel.set_invalid_points_layer()
            return

        self.panel.set_point_size_enabled(True)
        self.panel.set_point_size(get_uniform_point_size(active_dlc_points))

        progress = compute_label_progress(
            active_dlc_points,
            fallback_paths=self._manager.image_paths,
            fallback_n_frames=fallback_n_frames,
        )
        self.panel.set_progress_summary(progress=progress)

    def _size_changed(self, size: int) -> None:
        layer = self.keypoint_layer()
        if layer is None:
            return

        set_uniform_point_size(layer, size)
        mark_layer_presentation_changed(layer)

    def commit_size(self, size: int) -> None:
        layer = self.keypoint_layer()
        if layer is None:
            return

        annotation = workspace_annotation_of(layer, LABELS_FILE) or workspace_annotation_of(layer, PROPOSALS_FILE)
        if annotation is not None:  # a workspace project: FreeDLC owns project.toml
            self._set_workspace_dotsize(annotation.root, int(size))
            return

        config_path = self._config_path_for(layer)
        if config_path is None:
            logger.debug(
                "No config.yaml could be resolved at commit time for active layer %r",
                getattr(layer, "name", layer),
            )
            return

        try:
            changed = save_point_size_to_config(config_path, int(size))
            if changed:
                self.viewer.status = f"Updated config dotsize to {int(size)}"
        except Exception:
            logger.debug("Failed to sync point size to config", exc_info=True)

    def init_size_from_config(self, layer: Points) -> None:
        config_path = self._config_path_for(layer)
        if config_path is None:
            return

        config_size = load_point_size_from_config(config_path)
        if config_size is None:
            return

        current_size = get_uniform_point_size(layer)

        # Conservative initialization
        if current_size <= 8:
            try:
                set_uniform_point_size(layer, config_size)
                mark_layer_presentation_changed(layer)
            except Exception:
                logger.debug("Could not initialize layer point size from config", exc_info=True)

    def _config_path_for(self, layer: Points | None) -> Path | None:
        if layer is None:
            return None

        image_layer = self._manager.active_dlc_image_layer()

        return resolve_config_path_from_layer(
            layer,
            fallback_project=self._manager.project_path,
            fallback_root=self._manager.image_root,
            image_layer=image_layer,
            prefer_project_root=True,
            max_levels=5,
        )
