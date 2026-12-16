"""Opening a FreeDLC workspace's project.toml offers its videos.

project.toml holds the keypoint schema but names no video, and labels are saved in a
video's annotation folder. So when its schema layer opens, :class:`VideoPicker` lists the
workspace's videos (``sources/annotations/<video_id>``) with how many frames each has
extracted and labeled; opening one opens that folder, and the empty schema layer goes,
since the video's labels layer carries the same schema.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QDialog, QDialogButtonBox, QLabel, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from napari_deeplabcut.core.layer_lifecycle.classify import is_config_placeholder_points_layer
from napari_deeplabcut.core.layer_record import LayerRole, project_of, record_of
from napari_deeplabcut.core.workspace_annotations import find_workspace_annotation, labeled_images, read_long
from napari_deeplabcut.core.workspace_config import workspace_project_root
from napari_deeplabcut.events import KeypointLayerAdded
from napari_deeplabcut.utils.qt_timers import later

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkspaceVideo:
    video_id: str
    folder: Path
    n_frames: int  # extracted frames
    n_labeled: int  # frames with labels


def workspace_videos(root: Path) -> list[WorkspaceVideo]:
    """The workspace's videos with an annotation folder, by id."""
    found = []
    annotations = Path(root) / "sources" / "annotations"
    for folder in sorted(p for p in annotations.glob("*") if p.is_dir()) if annotations.is_dir() else []:
        ann = find_workspace_annotation(folder)
        if ann is None:
            continue
        try:
            n_labeled = len(labeled_images(read_long(ann.labels))) if ann.labels.is_file() else 0
        except (OSError, ValueError):
            logger.debug("Could not count the labeled frames of %s", folder, exc_info=True)
            n_labeled = 0
        found.append(WorkspaceVideo(ann.video_id, ann.dir, len(ann.frames()), n_labeled))
    return found


class VideoPickerDialog(QDialog):
    """The workspace's videos; double-click or Open opens one."""

    def __init__(self, root: Path, videos: list[WorkspaceVideo], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Open a video to label")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(f"{root.name}/project.toml holds the keypoints; labels are kept per video.\nPick a video to label:")
        )
        self.list = QListWidget(self)
        for video in videos:
            item = QListWidgetItem(f"{video.video_id}  —  {video.n_frames} frames, {video.n_labeled} labeled")
            item.setData(Qt.ItemDataRole.UserRole, str(video.folder))
            self.list.addItem(item)
        if videos:
            self.list.setCurrentRow(0)
        layout.addWidget(self.list)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.list.itemDoubleClicked.connect(lambda _item: self.accept())
        layout.addWidget(buttons)

    def chosen(self) -> Path | None:
        item = self.list.currentItem()
        return Path(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None


class VideoPicker:
    """Offers a workspace's videos when its project.toml's schema layer opens."""

    def __init__(self, viewer, *, bus, parent: QWidget) -> None:
        self.viewer = viewer
        self._parent = parent
        self.dialog: VideoPickerDialog | None = None
        bus.subscribe(KeypointLayerAdded, lambda e: self._on_added(e.request.layer), owner=parent)

    def _on_added(self, layer) -> None:
        if record_of(layer).role is not LayerRole.SCHEMA:
            return
        root = workspace_project_root(project_of(layer))
        if root is None:  # a DeepLabCut config.yaml: nothing to pick
            return
        later(0, lambda: self.offer(root, layer))  # once napari has finished adding the layer

    def offer(self, root: Path, schema_layer) -> None:
        videos = workspace_videos(root)
        if not videos:
            self.viewer.status = f"{root.name} has no extracted videos yet: run `fdlc extract` first"
            return
        self.dialog = VideoPickerDialog(root, videos, parent=self._parent)
        self.dialog.accepted.connect(lambda: self._open(self.dialog.chosen(), schema_layer))
        self.dialog.show()  # not modal: the viewer stays usable

    def _open(self, folder: Path | None, schema_layer) -> None:
        if folder is None:
            return
        self.viewer.open(str(folder), plugin="napari-deeplabcut")
        if schema_layer in self.viewer.layers and is_config_placeholder_points_layer(schema_layer):
            self.viewer.layers.remove(schema_layer)  # the video's labels layer has the same schema
