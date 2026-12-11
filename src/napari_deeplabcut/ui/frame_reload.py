"""File > Reload video frames: open a workspace video again, with the frames extracted since.

``fdlc extract`` adds frames to a video's annotation folder (``frames/original/``) while
napari has the video open; the open layers keep the frames they were read with. Reload
closes the video's image, labels and proposals layers and opens its folder again, so
the new frames take their places, the labels and proposals follow their images by name,
and the frame on screen stays on screen.

Reopening reads the labels from ``labels.parquet``: edits not saved yet would be lost,
so it asks to save first. The reopened layers start a new edit history.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from napari.layers import Image, Points
from qtpy.QtWidgets import QMessageBox

from napari_deeplabcut.core.workspace_annotations import (
    LABELS_FILE,
    PROPOSALS_FILE,
    WorkspaceAnnotation,
    find_workspace_annotation,
)
from napari_deeplabcut.core.workspace_layers import (
    frame_index,
    image_layer_of,
    points_layer_of,
    workspace_annotation_of,
)
from napari_deeplabcut.events import unwrap

logger = logging.getLogger(__name__)

__all__ = ["ACTION_TEXT", "active_annotation", "reload_video_frames"]

ACTION_TEXT = "Reload video frames"


def active_annotation(viewer) -> WorkspaceAnnotation | None:
    """The workspace video of the active layer (its labels, proposals or frames)."""
    layer = unwrap(viewer.layers.selection.active)
    if isinstance(layer, Points):
        return workspace_annotation_of(layer, LABELS_FILE) or workspace_annotation_of(layer, PROPOSALS_FILE)
    if isinstance(layer, Image) and (layer.metadata or {}).get("root"):
        return find_workspace_annotation(layer.metadata["root"])
    return None


def reload_video_frames(viewer, *, has_unsaved_edits: Callable[[], bool] = lambda: False, parent=None) -> bool:
    """Open the active workspace video again when its frames on disk changed; True when reopened."""
    annotation = active_annotation(viewer)
    if annotation is None:
        viewer.status = f"{ACTION_TEXT}: make a FreeDLC workspace video's layer active first"
        return False
    image = image_layer_of(viewer, annotation)
    shown = [Path(str(p)).name for p in ((image.metadata or {}).get("paths") or [])] if image is not None else []
    on_disk = [Path(p).name for p in annotation.frames()]
    added, gone = set(on_disk) - set(shown), set(shown) - set(on_disk)
    if not added and not gone:
        viewer.status = f"{annotation.video_id}: no frames were added or removed since it was opened"
        return False
    if has_unsaved_edits():
        QMessageBox.information(
            parent,
            ACTION_TEXT,
            f"{annotation.video_id} has {len(added)} new frame(s) on disk. Save the labels first: reloading "
            "reads them from labels.parquet, and unsaved edits would be lost.",
        )
        return False

    step = viewer.dims.current_step
    index = int(step[0]) if len(step) else 0
    here = shown[index] if 0 <= index < len(shown) else None
    for layer in (
        points_layer_of(viewer, annotation, PROPOSALS_FILE),
        points_layer_of(viewer, annotation, LABELS_FILE),
        image,
    ):
        if layer is not None:
            viewer.layers.remove(layer)
    viewer.open(str(annotation.dir), plugin="napari-deeplabcut")
    labels = points_layer_of(viewer, annotation, LABELS_FILE)
    if labels is not None:
        viewer.layers.selection.active = labels
        new_index = frame_index(labels, here) if here is not None else None
        if new_index is not None:
            viewer.dims.set_current_step(0, new_index)
    logger.info("%s reopened: %d frame(s) added, %d gone", annotation.video_id, len(added), len(gone))
    viewer.status = f"{annotation.video_id}: {len(added)} new frame(s)" + (f", {len(gone)} gone" if gone else "")
    return True
