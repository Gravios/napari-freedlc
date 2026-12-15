"""Saving a FreeDLC workspace video's labels layer: from the layer straight to ``labels.parquet``.

The layer's markers become long-form labels (image, individual, bodypart, x, y; original
pixels, as the layer shows them) and :func:`~.workspace_annotations.write_labels` merges
them with what changed on disk since napari read the file. No DeepLabCut table, h5 file
or napari writer is involved.

Each function takes the labels layer's :class:`~.workspace_annotations.SaveBaseline` (the
video session keeps it, core/video_sessions.py): without one, a save replaces the file.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from napari.layers import Points

from napari_deeplabcut.core.layer_record import frame_names
from napari_deeplabcut.core.models import ConflictEntry, OverwriteConflictReport
from napari_deeplabcut.core.workspace_annotations import (
    LABELS_FILE,
    PROPOSALS_FILE,
    SINGLE_INDIVIDUAL,
    SaveBaseline,
    WorkspaceAnnotation,
    read_labels_space,
    read_long,
    three_way_merge,
    write_labels,
)
from napari_deeplabcut.core.workspace_layers import workspace_annotation_of

__all__ = [
    "accept_proposals_layer",
    "labels_of_layer",
    "preview_labels_save",
    "save_labels_layer",
    "workspace_labels_annotation",
    "workspace_proposals_annotation",
]

_COLUMNS = ["image", "individual", "bodypart", "x", "y"]
_MAX_ENTRIES = 50  # frames listed in the confirmation; the rest are counted


def workspace_labels_annotation(layer) -> WorkspaceAnnotation | None:
    """The workspace video whose ``labels.parquet`` ``layer`` was read from, if it is one."""
    return workspace_annotation_of(layer, LABELS_FILE)


def workspace_proposals_annotation(layer) -> WorkspaceAnnotation | None:
    """The workspace video whose ``proposals.parquet`` ``layer`` was read from, if it is one."""
    return workspace_annotation_of(layer, PROPOSALS_FILE)


def labels_of_layer(layer: Points) -> pd.DataFrame:
    """The layer's placed markers as long-form labels, one row per marker.

    A marker's frame is named by the layer's ``paths`` metadata. When a frame holds a
    marker twice (an individual's bodypart placed again), the last one counts, as the
    DeepLabCut writer had it.
    """
    images = frame_names(layer)
    data = np.asarray(layer.data, dtype=float)
    if data.size == 0 or not images:
        return pd.DataFrame(columns=_COLUMNS)
    features = layer.features
    frames = np.rint(data[:, 0]).astype(int)
    known = (frames >= 0) & (frames < len(images))
    individuals = features["id"].astype(str) if "id" in features else pd.Series([""] * len(data))
    long = pd.DataFrame(
        {
            "image": [images[f] if ok else None for f, ok in zip(frames, known, strict=True)],
            "individual": [i if i and i != "nan" else SINGLE_INDIVIDUAL for i in individuals],
            "bodypart": features["label"].astype(str).to_numpy(),
            "x": data[:, 2],
            "y": data[:, 1],
        }
    )
    long = long[known & long["x"].notna().to_numpy() & long["y"].notna().to_numpy()]
    long = long.drop_duplicates(subset=["image", "individual", "bodypart"], keep="last")
    return long.reset_index(drop=True)[_COLUMNS]


def _merged(layer: Points, annotation: WorkspaceAnnotation, baseline: SaveBaseline | None):
    """What saving ``layer`` writes, and the file as it is now (both long, original pixels)."""
    mine = labels_of_layer(layer)
    if not annotation.labels.is_file():
        return mine, pd.DataFrame(columns=_COLUMNS)
    disk = read_long(annotation.labels, space=read_labels_space(annotation))
    if baseline is None:
        return mine, disk
    merged, _ = three_way_merge(baseline.base, disk, mine, written=baseline.written)
    return merged, disk


def _cells(long: pd.DataFrame) -> dict[tuple[str, str, str], tuple[float, float]]:
    placed = long[long["x"].notna() & long["y"].notna()]
    return {
        (str(r.image), str(r.individual), str(r.bodypart)): (float(r.x), float(r.y))
        for r in placed.itertuples(index=False)
    }


def preview_labels_save(
    layer: Points, annotation: WorkspaceAnnotation, baseline: SaveBaseline | None = None
) -> OverwriteConflictReport | None:
    """What a save of ``layer`` changes of the markers already in ``labels.parquet``.

    Only napari's own edits count: markers FreeDLC added on disk meanwhile are kept by
    the save (:func:`~.workspace_annotations.three_way_merge`). ``None`` when the save
    moves or deletes nothing that is on disk.
    """
    merged, disk = _merged(layer, annotation, baseline)
    before, after = _cells(disk), _cells(merged)
    moved: dict[str, list[str]] = defaultdict(list)
    deleted: dict[str, list[str]] = defaultdict(list)
    multi = any(individual != SINGLE_INDIVIDUAL for _image, individual, _bp in before)
    for (image, individual, bodypart), xy in sorted(before.items()):
        name = f"{individual}/{bodypart}" if multi else bodypart
        if (image, individual, bodypart) not in after:
            deleted[image].append(name)
        elif not np.allclose(after[(image, individual, bodypart)], xy, equal_nan=True):
            moved[image].append(name)
    frames = sorted(set(moved) | set(deleted))
    if not frames:
        return None
    entries = tuple(
        ConflictEntry(frame_label=image, keypoints=tuple(moved[image]), deleted_keypoints=tuple(deleted[image]))
        for image in frames[:_MAX_ENTRIES]
    )
    return OverwriteConflictReport(
        n_overwrites=sum(len(v) for v in moved.values()),
        n_deletions=sum(len(v) for v in deleted.values()),
        n_frames=len(frames),
        entries=entries,
        truncated_entries=max(0, len(frames) - _MAX_ENTRIES),
        layer_name=layer.name,
        destination_path=str(annotation.labels),
    )


def save_labels_layer(
    layer: Points, annotation: WorkspaceAnnotation, baseline: SaveBaseline | None = None
) -> list[Path]:
    """Write ``layer``'s labels into ``annotation``'s ``labels.parquet`` (merged; see the module)."""
    return write_labels(annotation, labels_of_layer(layer), baseline=baseline)


def accept_proposals_layer(
    layer: Points, annotation: WorkspaceAnnotation, baseline: SaveBaseline | None = None
) -> list[Path]:
    """Accept the proposals layer's markers as labels: saving the proposals layer does this.

    Every placed marker of the layer (as the person left it) goes into ``labels.parquet``
    over what the file holds for that marker; the other labels stay. The frames that now
    hold labels drop out of ``proposals.parquet``. The video's labels layer does not show
    the accepted markers until it is opened again, so its next save merges against what
    it shows, not against the file: the accepted markers stay. ``baseline`` is the labels
    layer's, when it is open.
    """
    accepted = labels_of_layer(layer)
    if annotation.labels.is_file():
        disk = read_long(annotation.labels, space=read_labels_space(annotation))
        keys = ["image", "individual", "bodypart"]
        kept = disk.merge(accepted[keys], on=keys, how="left", indicator=True)
        disk = disk[(kept["_merge"] == "left_only").to_numpy()]
        combined = pd.concat([disk[_COLUMNS], accepted], ignore_index=True)
    else:
        combined = accepted
    written = write_labels(annotation, combined)
    if baseline is not None:  # the labels layer still shows what it showed; the file has the accepted markers
        baseline.remember(baseline.base, written=read_long(annotation.labels, space=read_labels_space(annotation)))
    return written
