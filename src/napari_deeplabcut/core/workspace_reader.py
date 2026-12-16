"""Open a FreeDLC workspace video's annotation folder as napari layers.

The layers (see :mod:`napari_deeplabcut.core.workspace_annotations` for the files):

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
from pathlib import Path

import numpy as np

from napari_deeplabcut.config.settings import DEFAULT_SINGLE_ANIMAL_CMAP
from napari_deeplabcut.core.io import encode_categories, read_images
from napari_deeplabcut.core.layer_record import LayerRecord, LayerRole, stamp
from napari_deeplabcut.core.layers import populate_keypoint_layer_properties
from napari_deeplabcut.core.metadata import attach_source_and_io_to_layer_kwargs, build_io_provenance_dict
from napari_deeplabcut.core.models import DLC_CANONICAL_H5_KEY, AnnotationKind, DLCProjectContext, KeypointSchema
from napari_deeplabcut.core.project_paths import session_key_from_project_context
from napari_deeplabcut.core.workspace_annotations import (
    LABELS_FILE,
    SINGLE_INDIVIDUAL,
    WorkspaceAnnotation,
    keypoint_slots,
    read_labels_space,
    read_long,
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
    """A Points layer of ``long`` (labels or proposals), over every frame of the video."""
    machine = kind is AnnotationKind.MACHINE
    multi = bool(config.get("multianimalproject"))
    slots = keypoint_slots(config)
    paths = _frame_axis(annotation, long)
    rows = _marker_rows(annotation, long, slots, paths, multi=multi, likelihood=machine)

    data = np.array([[f, y, x] for f, _, y, x, _ in rows], dtype=float).reshape(-1, 3)
    labels = [slots[s][1] for _, s, *_ in rows]
    ids = [slots[s][0] if multi else "" for _, s, *_ in rows]
    props = _layer_properties(
        annotation, config, labels, ids, [p for *_, p in rows] if machine else None, paths, machine=machine
    )
    source = annotation.proposals if machine else annotation.labels
    attach_source_and_io_to_layer_kwargs(props, source)
    metadata = props["metadata"]
    metadata["io"]["kind"] = kind
    metadata["project"] = str(annotation.root)
    role = LayerRole.PROPOSALS if machine else LayerRole.LABELS
    stamp(metadata, LayerRecord(role, str(annotation.dir), str(annotation.root), multi_animal=multi))
    return data, props, "points"


def _frame_axis(annotation: WorkspaceAnnotation, long) -> list[str]:
    """The layer's frame paths: every frame of the video (the image layer's), and any image a marker is on."""
    images = {p.name for p in annotation.frames()} | {str(i) for i in long["image"]}
    _, paths = encode_categories([str(Path(*annotation.row_key(n))) for n in images], return_unique=True)
    return list(paths)


def _marker_rows(annotation, long, slots, paths, *, multi: bool, likelihood: bool) -> list[tuple]:
    """``(frame, slot, y, x, likelihood)`` per placed marker the project has, in frame then project order.

    labels.parquet holds one row per marker; should a marker be there twice, the last row
    counts, as it does when the layer is saved.
    """
    slot_index = {slot: k for k, slot in enumerate(slots)}
    frame_of = {Path(key).name: k for k, key in enumerate(paths)}
    has_likelihood = likelihood and "likelihood" in long.columns
    found, unknown = {}, set()
    for entry in long.itertuples(index=False):
        x, y = float(entry.x), float(entry.y)
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        slot = (str(entry.individual) if multi else SINGLE_INDIVIDUAL, str(entry.bodypart))
        if slot not in slot_index:
            unknown.add(slot)
            continue
        p = float(entry.likelihood) if has_likelihood else np.nan
        frame = frame_of[str(entry.image)]
        found[(frame, slot_index[slot])] = (frame, slot_index[slot], y, x, p)
    if unknown:
        logger.warning("%s: markers the project does not have were left out: %s", annotation.dir, sorted(unknown))
    return [found[key] for key in sorted(found)]


def _layer_properties(annotation, config, labels, ids, likelihood, paths, *, machine: bool) -> dict:
    """The layer's properties, colours, sizes and display metadata, as the project's config says."""
    colormap = str(config.get("colormap", DEFAULT_SINGLE_ANIMAL_CMAP))
    dotsize = config.get("dotsize")
    bodypart_sizes = config.get("bodypart_sizes")
    props = populate_keypoint_layer_properties(
        KeypointSchema.from_config(config),
        labels=labels,
        ids=ids,
        likelihood=likelihood,
        paths=paths,
        colormap=colormap,
        bodypart_colors=config.get("bodypart_colors"),
        bodypart_sizes=bodypart_sizes,
        skeleton=config.get("skeleton"),
    )
    source = annotation.proposals if machine else annotation.labels
    props["name"] = f"{annotation.video_id} {'proposals' if machine else 'labels'}"
    props["metadata"].update(root=str(source.parent), name=props["name"], config_colormap=colormap)
    if dotsize is not None:
        props["metadata"]["dotsize"] = float(dotsize)
    if bodypart_sizes:
        default = float(dotsize) if dotsize is not None else float(props["size"])
        props["size"] = np.array([float(bodypart_sizes.get(b, default)) for b in labels])
    return props
