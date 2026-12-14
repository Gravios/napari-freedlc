"""Delete: remove the frame on screen from a FreeDLC workspace video's annotation set.

Frame extraction sometimes picks frames that are no use for labeling -- the animal
out of view, say. With a workspace video's labels or proposals layer active, Delete
removes the frame on screen, after asking:

- its image files are deleted: ``frames/original/<name>`` and, when there is one,
  ``frames/processed/<name>`` (the video itself is not touched);
- its rows go from ``labels.parquet`` and ``proposals.parquet``, so no label names an
  image that is gone (other frames' rows, and unsaved edits, are left as they are);
- the frame goes from the open image, labels and proposals layers, and the later
  frames move up one.

The removal is one step of the viewer's edit history
(:mod:`napari_deeplabcut.core.edit_history`): Ctrl+Z puts the files, the rows and the
frame back, from copies held in memory -- so the frame can be brought back while
napari is open, and is gone for good after.

On other keypoint layers Delete deletes the selected points, as in napari.
"""

from __future__ import annotations

import logging
import os
import weakref
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from napari.layers import Points
from qtpy.QtWidgets import QMessageBox

from napari_deeplabcut.core.edit_history import history_of
from napari_deeplabcut.core.layer_versioning import mark_layer_presentation_changed
from napari_deeplabcut.core.layers import per_point_styles, set_features, set_per_point_styles
from napari_deeplabcut.core.workspace_annotations import (
    LABELS_FILE,
    PROPOSALS_FILE,
    WorkspaceAnnotation,
    write_table,
)
from napari_deeplabcut.core.workspace_layers import (
    frame_index,
    image_layer_of,
    points_layer_of,
    workspace_annotation_of,
)
from napari_deeplabcut.utils.files import write_whole

logger = logging.getLogger(__name__)

__all__ = ["FrameRemoval", "confirm_removal", "remove_current_frame"]

#: the frame sets of a workspace video (``frames/<kind>/``); a frame is removed from each
FRAME_KINDS = ("original", "processed")
TITLE = "Delete frame"


@dataclass(frozen=True)
class _File:
    """A removed frame file: its bytes, or the target of the link it was."""

    path: Path
    data: bytes | None = None
    link: str | None = None

    @classmethod
    def take(cls, path: Path) -> _File:
        if path.is_symlink():  # a migrated legacy frame: only the link goes
            return cls(path, link=os.readlink(path))
        return cls(path, data=path.read_bytes())

    def put_back(self) -> None:
        """Restore the file (when it is not there), without a torn file if writing fails."""
        if self.path.exists() or self.path.is_symlink():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.link is not None:
            os.symlink(self.link, self.path)
            return
        write_whole(self.path, lambda partial: partial.write_bytes(self.data))


@dataclass(frozen=True)
class _PointsBefore:
    layer: weakref.ref
    data: np.ndarray
    features: pd.DataFrame
    paths: list
    keep: np.ndarray  # the rows that stayed
    removed_styles: dict  # the per-point styles of the rows that went


class FrameRemoval:
    """Removing the frame image ``name`` from ``annotation``'s annotation set (an edit-history action)."""

    def __init__(
        self, viewer, annotation: WorkspaceAnnotation, name: str, *, on_frames_changed: Callable | None = None
    ):
        self._viewer = weakref.ref(viewer)
        self.annotation = annotation
        self.name = name
        self._on_frames_changed = on_frames_changed
        self._files: list[_File] = []
        self._rows: dict[Path, pd.DataFrame] = {}  # table file -> the rows removed from it
        self._image: tuple[weakref.ref, object, list] | None = None  # layer, data, paths before
        self._points: list[_PointsBefore] = []
        self._index: int | None = None  # the frame's position in the open layers
        self._entry: str | None = None  # its entry in their ``paths`` metadata

    def __repr__(self) -> str:
        return f"FrameRemoval({self.annotation.video_id}, {self.name})"

    @property
    def nbytes(self) -> int:
        files = sum(len(f.data or b"") for f in self._files)
        rows = sum(int(r.memory_usage().sum()) for r in self._rows.values())
        return files + rows + sum(int(p.data.nbytes) for p in self._points)

    # ------------------------------------------------------------------ doing
    def perform(self) -> int | None:
        """Remove the frame; return its position in the open layers (None when it is not shown).

        When a file cannot be deleted or a table written, what was done is put back
        before the error is raised: the frame is either removed or left whole.
        """
        self._files, self._rows = [], {}
        try:
            for path in self._frame_files():
                file = _File.take(path)
                path.unlink()
                self._files.append(file)  # only once it is gone
            for table in (self.annotation.labels, self.annotation.proposals):
                removed = self._drop_rows(table)
                if removed is not None:
                    self._rows[table] = removed
        except BaseException:
            self._put_back_files()
            raise
        return self._remove_from_layers()

    def redo(self) -> None:
        self.perform()

    def undo(self) -> None:
        self._put_back_files()
        self._restore_layers()

    def _put_back_files(self) -> None:
        """The frame's images, and its rows in the tables, back on disk."""
        for file in self._files:
            file.put_back()
        for table, rows in self._rows.items():
            current = pd.read_parquet(table) if table.is_file() else rows.iloc[:0]
            write_table(pd.concat([current, rows], ignore_index=True).sort_values("image", kind="stable"), table)

    def _frame_files(self) -> list[Path]:
        frames = self.annotation.dir / "frames"
        return [path for kind in FRAME_KINDS if (path := frames / kind / self.name).is_file() or path.is_symlink()]

    def _drop_rows(self, table: Path) -> pd.DataFrame | None:
        if not table.is_file():
            return None
        long = pd.read_parquet(table)
        gone = long["image"].astype(str) == self.name
        if not gone.any():
            return None
        kept = long.loc[~gone].reset_index(drop=True)
        if kept.empty and table == self.annotation.proposals:
            table.unlink()  # as when the last proposals are accepted
        else:
            write_table(kept, table)
        return long.loc[gone].reset_index(drop=True)

    # ------------------------------------------------------------------ the open layers
    def _remove_from_layers(self) -> int | None:
        viewer = self._viewer()
        if viewer is None:
            return None
        image = image_layer_of(viewer, self.annotation)
        layers = [
            layer
            for file_name in (LABELS_FILE, PROPOSALS_FILE)
            if (layer := points_layer_of(viewer, self.annotation, file_name)) is not None
        ]
        anchor = image if image is not None else (layers[0] if layers else None)
        index = frame_index(anchor, self.name) if anchor is not None else None
        if index is None:
            return None
        self._index, self._entry = index, str((anchor.metadata.get("paths") or [])[index])

        self._image = None
        if image is not None:
            paths = list(image.metadata.get("paths") or [])
            self._image = (weakref.ref(image), image.data, paths)
            data = image.data
            join = np.concatenate if isinstance(data, np.ndarray) else _dask_concatenate
            # the paths first: listeners to the data count the frames by them
            image.metadata["paths"] = paths[:index] + paths[index + 1 :]
            image.data = join([data[:index], data[index + 1 :]], axis=0)
            if self._on_frames_changed is not None:
                self._on_frames_changed(image)

        self._points = []
        for layer in layers:
            paths = list(layer.metadata.get("paths") or [])
            data, features = np.asarray(layer.data), layer.features
            frames = data[:, 0].astype(int) if len(data) else np.zeros(0, int)
            keep = frames != index
            styles = per_point_styles(layer)
            self._points.append(
                _PointsBefore(
                    weakref.ref(layer),
                    data.copy(),
                    features.copy(),
                    paths,
                    keep,
                    {name: values[~keep] for name, values in styles.items()},
                )
            )
            shifted = data[keep].copy()
            shifted[:, 0] -= (frames[keep] > index).astype(shifted.dtype)
            kept_features = features[keep].reset_index(drop=True)  # read before the data is set
            layer.selected_data = set()
            layer.metadata["paths"] = paths[:index] + paths[index + 1 :]
            layer.data = shifted
            set_features(layer, kept_features)
            set_per_point_styles(layer, {name: values[keep] for name, values in styles.items()})
            layer.refresh_colors(update_color_mapping=False)
            mark_layer_presentation_changed(layer)

        frames_left = len(self._image[2]) - 1 if self._image is not None else None
        if frames_left:
            viewer.dims.set_current_step(0, min(index, frames_left - 1))
        return index

    def _restore_layers(self) -> None:
        if self._image is not None:
            ref, data, paths = self._image
            image = ref()
            if image is not None:
                image.metadata["paths"] = list(paths)
                image.data = data
                if self._on_frames_changed is not None:
                    self._on_frames_changed(image)
        for before in self._points:
            layer = before.layer()
            if layer is None:
                continue
            kept = per_point_styles(layer)  # the rows that stayed, as they are now (a size changed since stays)
            layer.selected_data = set()
            layer.metadata["paths"] = list(before.paths)
            layer.data = before.data.copy()
            set_features(layer, before.features.copy())
            styles = {}
            for name, removed in before.removed_styles.items():
                now = kept.get(name)
                if now is None or len(now) != int(before.keep.sum()):
                    continue
                full = np.empty(len(before.keep), dtype=np.result_type(now, removed))
                full[before.keep], full[~before.keep] = now, removed
                styles[name] = full
            set_per_point_styles(layer, styles)
            layer.refresh_colors(update_color_mapping=False)
            mark_layer_presentation_changed(layer)
        self._make_room_in_later_layers()

    def _make_room_in_later_layers(self) -> None:
        """Give the frame back its place in the video's layers opened after the removal.

        A proposals layer added since (Label frame with fdlc) was read without the
        frame: its later frames move down one and its ``paths`` get the frame again.
        """
        viewer = self._viewer()
        if viewer is None or self._index is None:
            return
        restored = {id(before.layer()) for before in self._points}
        for file_name in (LABELS_FILE, PROPOSALS_FILE):
            layer = points_layer_of(viewer, self.annotation, file_name)
            if layer is None or id(layer) in restored or frame_index(layer, self.name) is not None:
                continue
            paths = list(layer.metadata.get("paths") or [])
            data = np.array(layer.data, copy=True)
            if len(data):
                data[:, 0] += (data[:, 0] >= self._index).astype(data.dtype)
            features = layer.features.copy()  # read before the data is set
            layer.metadata["paths"] = paths[: self._index] + [self._entry] + paths[self._index :]
            layer.data = data
            set_features(layer, features)
            layer.refresh_colors(update_color_mapping=False)
            mark_layer_presentation_changed(layer)


def _dask_concatenate(parts, axis=0):
    import dask.array as da

    return da.concatenate(parts, axis=axis)


# ---------------------------------------------------------------------- the Delete key
def confirm_removal(parent, annotation: WorkspaceAnnotation, name: str, *, labels: int, proposals: int) -> bool:
    """Ask before removing a frame; say what goes with it."""
    goes = [f"{n} {what}" for n, what in ((labels, "labeled marker(s)"), (proposals, "proposed marker(s)")) if n]
    text = (
        f"Delete {name} from the annotation frames of {annotation.video_id}?\n\n"
        "The frame image is deleted from the project; the video is not touched."
        + (f" Its {' and '.join(goes)} go with it." if goes else "")
        + "\n\nCtrl+Z brings it back while napari is open."
    )
    answer = QMessageBox.question(
        parent, TITLE, text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel
    )
    return answer == QMessageBox.StandardButton.Yes


def _markers_on(layer: Points | None, index: int | None) -> int:
    if layer is None or index is None or not len(layer.data):
        return 0
    return int(np.count_nonzero(np.asarray(layer.data)[:, 0].astype(int) == index))


def remove_current_frame(viewer, layer, *, parent=None, on_frames_changed: Callable | None = None) -> bool:
    """Remove the frame on screen from the annotation set of the workspace video ``layer`` shows.

    Returns False when ``layer`` is not a workspace video's labels or proposals layer
    (Delete then does what napari's does); True otherwise, removed or not.
    """
    annotation = workspace_annotation_of(layer, LABELS_FILE) or workspace_annotation_of(layer, PROPOSALS_FILE)
    if annotation is None or viewer is None:
        return False
    paths = (layer.metadata or {}).get("paths") or []
    step = viewer.dims.current_step
    index = int(step[0]) if len(step) else 0
    if not 0 <= index < len(paths):
        return True
    name = Path(str(paths[index])).name
    if len(paths) < 2:
        viewer.status = f"{name} is the only frame of {annotation.video_id}; it is not deleted"
        return True
    labels = points_layer_of(viewer, annotation, LABELS_FILE)
    proposals = points_layer_of(viewer, annotation, PROPOSALS_FILE)
    counts = {"labels": _markers_on(labels, index), "proposals": _markers_on(proposals, index)}
    if not confirm_removal(parent, annotation, name, **counts):
        return True

    removal = FrameRemoval(viewer, annotation, name, on_frames_changed=on_frames_changed)
    history = history_of(layer)
    try:
        with history.paused() if history is not None else nullcontext():
            removal.perform()
    except OSError as err:
        logger.warning("Could not delete %s: %s", name, err, exc_info=True)
        QMessageBox.warning(parent, TITLE, f"Could not delete {name}:\n\n{err}")
        return True
    if history is not None:
        history.record(removal, frame=index)
    viewer.status = f"Deleted {name} from {annotation.video_id}'s annotation frames (Ctrl+Z brings it back)"
    return True
