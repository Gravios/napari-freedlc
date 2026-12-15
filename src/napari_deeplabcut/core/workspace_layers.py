"""The napari layers of a FreeDLC workspace video, found from a layer or from the video.

A workspace video (:class:`~.workspace_annotations.WorkspaceAnnotation`) opens as an
image layer of its extracted frames, a labels layer and, when it has proposals, a
proposals layer (:mod:`.workspace_reader`). Each points layer records the table it
was read from in its ``io`` metadata; the image layer records its frames folder as
its ``root``.
"""

from __future__ import annotations

from pathlib import Path

from napari.layers import Image, Points

from napari_deeplabcut.core.layer_record import LayerRole, record_of
from napari_deeplabcut.core.video_sessions import video_sessions
from napari_deeplabcut.core.workspace_annotations import LABELS_FILE, PROPOSALS_FILE, WorkspaceAnnotation

__all__ = ["frame_index", "image_layer_of", "points_layer_of", "workspace_annotation_of"]

_TABLE_ROLES = {LABELS_FILE: LayerRole.LABELS, PROPOSALS_FILE: LayerRole.PROPOSALS}


def workspace_annotation_of(layer, file_name: str, annotation: WorkspaceAnnotation | None = None):
    """The video a points layer was read from, when it is that video's ``file_name`` table.

    With ``annotation``, only a layer of that video counts.
    """
    if not isinstance(layer, Points):
        return None
    record = record_of(layer)
    if _TABLE_ROLES.get(file_name) is not record.role:
        return None
    found = record.workspace_annotation()
    if found is None or (annotation is not None and found != annotation):
        return None
    return found


def points_layer_of(viewer, annotation: WorkspaceAnnotation, file_name: str) -> Points | None:
    """The open layer of ``annotation``'s ``file_name`` table (labels or proposals).

    With the viewer's video sessions (:mod:`.video_sessions`, installed by the Keypoint
    controls) it is the video's own layer, put on the frames of the video's image layer.
    """

    sessions = video_sessions(viewer)
    if sessions is not None:
        session = sessions.session(annotation)
        return session.layer(file_name, aligned=True) if session is not None else None
    for layer in viewer.layers:
        if workspace_annotation_of(layer, file_name, annotation) is not None:
            return layer
    return None


def image_layer_of(viewer, annotation: WorkspaceAnnotation) -> Image | None:
    """The open image layer of ``annotation``'s extracted frames."""

    sessions = video_sessions(viewer)
    if sessions is not None:
        session = sessions.session(annotation)
        return session.image if session is not None else None
    for layer in viewer.layers:
        if isinstance(layer, Image):
            record = record_of(layer)
            if record.role is LayerRole.FRAMES and record.workspace_annotation() == annotation:
                return layer
    return None


def frame_index(layer, name: str) -> int | None:
    """The position of the frame image ``name`` in a layer's frames (its ``paths`` metadata)."""
    for i, path in enumerate((layer.metadata or {}).get("paths") or []):
        if Path(str(path)).name == name:
            return i
    return None
