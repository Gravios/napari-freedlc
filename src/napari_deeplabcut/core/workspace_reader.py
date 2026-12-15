"""Open a FreeDLC workspace video's annotation folder as napari layers.

The layers are the ones a ``labeled-data`` folder gives (see
:mod:`napari_deeplabcut.core.workspace_annotations` for the files):

* the original-resolution frames, as an image layer;
* the labels (``labels.parquet``, in original pixels), as a ground-truth Points layer
  that saves back to ``labels.parquet``; empty, ready to label, when there are none yet;
  like the proposals layer, it has all the video's frames (its ``paths``), the image
  layer's, whatever frames its markers are on;
* the proposals (``proposals.parquet``), when there are any, as a machine Points layer.
  Saving it merges its markers into the labels -- its save target is preset to
  ``labels.parquet`` -- and the images labeled then are dropped from the proposals.

The labels layer is added last, over the proposals, so it is the active one.
"""

from __future__ import annotations

import logging

from napari_deeplabcut.core.io import points_layer_from_table, read_images
from napari_deeplabcut.core.layer_record import LayerRecord, LayerRole, stamp
from napari_deeplabcut.core.metadata import build_io_provenance_dict
from napari_deeplabcut.core.models import DLC_CANONICAL_H5_KEY, AnnotationKind, DLCProjectContext
from napari_deeplabcut.core.project_paths import session_key_from_project_context
from napari_deeplabcut.core.workspace_annotations import (
    LABELS_FILE,
    WorkspaceAnnotation,
    long_to_wide,
    read_labels_space,
    read_long,
    remember_base,
)
from napari_deeplabcut.core.workspace_config import workspace_config_as_dict

logger = logging.getLogger(__name__)

__all__ = ["read_workspace_annotation", "read_proposals_layer", "workspace_project_context"]


def workspace_project_context(annotation: WorkspaceAnnotation) -> DLCProjectContext:
    """The session context of a workspace video: its project, and its frames as the dataset."""
    return DLCProjectContext(
        project_root=annotation.root,
        config_path=annotation.manifest,
        dataset_folder=annotation.frames_dir,
    )


def _empty_long():
    import pandas as pd

    return pd.DataFrame(
        {
            c: pd.Series(dtype=t)
            for c, t in (("image", str), ("individual", str), ("bodypart", str), ("x", float), ("y", float))
        }
    )


def read_workspace_annotation(annotation: WorkspaceAnnotation) -> list:
    """The image, proposals (if any) and labels layers of ``annotation``.

    The labels come last, so they are drawn over the proposals and napari makes
    them the active layer: the video opens ready to label.

    Raises:
        OSError: if the video has no extracted frames.
        ValueError: if the labels cannot be put in original pixels.
    """
    frames = annotation.frames()
    if not frames:
        raise OSError(
            f"{annotation.frames_dir} holds no frames: extract some with "
            f"`fdlc extract {annotation.video_id} --project {annotation.root}`"
        )
    ctx = workspace_project_context(annotation)
    images = read_images(
        frames,
        dlc_meta={
            "session_role": "image",
            "project_context": ctx.model_dump(mode="python", exclude_none=True),
            "session_key": session_key_from_project_context(ctx),
        },
    )

    for _data, props, _kind in images:
        stamp(
            props.setdefault("metadata", {}), LayerRecord(LayerRole.FRAMES, str(annotation.dir), str(annotation.root))
        )

    missing = annotation.missing_frames()
    if missing:
        logger.warning(
            "%s: %d frame(s) cannot be read (links to files that are gone or not mounted), so napari does not "
            "show them: %s",
            annotation.video_id,
            len(missing),
            ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""),
        )
    config = workspace_config_as_dict(annotation.manifest)
    if annotation.labels.is_file():
        labels = read_long(annotation.labels, space=read_labels_space(annotation))
    else:
        labels = _empty_long()
    remember_base(annotation, labels)  # a save merges against what was read (workspace_annotations.write_labels)
    proposals = read_proposals_layer(annotation, config=config)
    return [
        *images,
        *([proposals] if proposals is not None else []),
        _points_layer(annotation, labels, config, kind=AnnotationKind.GT),
    ]


def read_proposals_layer(annotation: WorkspaceAnnotation, *, config: dict | None = None):
    """The proposals layer of ``annotation`` (None when it has no ``proposals.parquet``).

    Its save target is preset to ``labels.parquet``: saving the proposals accepts them.
    """
    if not annotation.proposals.is_file():
        return None
    config = config or workspace_config_as_dict(annotation.manifest)
    proposals = read_long(annotation.proposals)  # always in original pixels
    layer = _points_layer(annotation, proposals, config, kind=AnnotationKind.MACHINE)
    layer[1]["metadata"]["save_target"] = build_io_provenance_dict(
        project_root=str(annotation.dir),
        source_relpath_posix=LABELS_FILE,
        kind=AnnotationKind.GT,
        dataset_key=DLC_CANONICAL_H5_KEY,  # an h5 key; unused for parquet, kept as the h5 reader sets it
        scorer=config["scorer"],
    )
    return layer


def _points_layer(annotation: WorkspaceAnnotation, long, config: dict, *, kind: AnnotationKind):
    machine = kind is AnnotationKind.MACHINE
    frames = [p.name for p in annotation.frames()]  # every frame: the layer's frames are the image's
    wide = long_to_wide(long, config, annotation, scorer=config["scorer"], likelihood=machine, images=frames)
    source = annotation.proposals if machine else annotation.labels
    name = f"{annotation.video_id} {'proposals' if machine else 'labels'}"
    data, props, layer_type = points_layer_from_table(wide, file=source, config=config, kind=kind, name=name)
    props["metadata"]["project"] = str(annotation.root)
    role = LayerRole.PROPOSALS if machine else LayerRole.LABELS
    multi = bool(config.get("multianimalproject"))
    stamp(props["metadata"], LayerRecord(role, str(annotation.dir), str(annotation.root), multi_animal=multi))
    return data, props, layer_type
