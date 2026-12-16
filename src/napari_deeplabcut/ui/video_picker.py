"""Opening a FreeDLC workspace's project.toml offers its videos.

project.toml holds the keypoint schema but names no video, and labels are saved in a
video's annotation folder. So when its schema layer opens, :class:`VideoPicker` lists the
workspace's videos (``sources/annotations/<video_id>``) with how many frames each has
extracted and labeled; opening one opens that folder, and the empty schema layer goes,
since the video's labels layer carries the same schema.

**Switch video…** (Keypoint controls, and the File menu) lists the videos of the active
video's project and swaps the open video for the one picked: one video per window, so a
save cannot land in another video's labels. With edits not saved, it asks to save them,
discard them or stay. The video's layers close (which releases its lock) and the picked
video opens with its labels layer active.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from napari_deeplabcut.core.layer_lifecycle.classify import is_config_placeholder_points_layer
from napari_deeplabcut.core.layer_record import LayerRole, project_of, record_of
from napari_deeplabcut.core.video_sessions import video_sessions
from napari_deeplabcut.core.workspace_annotations import (
    LABELS_FILE,
    PROPOSALS_FILE,
    WorkspaceAnnotation,
    find_workspace_annotation,
    labeled_images,
    read_long,
)
from napari_deeplabcut.core.workspace_config import workspace_project_root
from napari_deeplabcut.core.workspace_layers import image_layer_of, points_layer_of
from napari_deeplabcut.events import ActiveLayerChanged, KeypointLayerAdded, LayerInserted, LayerRemoved
from napari_deeplabcut.ui.errors import reports_errors
from napari_deeplabcut.ui.frame_reload import active_annotation
from napari_deeplabcut.utils.qt_timers import later

SWITCH_TEXT = "Switch video…"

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

    def __init__(
        self,
        root: Path,
        videos: list[WorkspaceVideo],
        parent: QWidget | None = None,
        *,
        current: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        if current is None:
            self.setWindowTitle("Open a video to label")
            prompt = f"{root.name}/project.toml holds the keypoints; labels are kept per video.\nPick a video to label:"
        else:
            self.setWindowTitle("Switch video")
            prompt = f"Videos of {root.name}. The open one closes; pick the video to label next:"
        layout.addWidget(QLabel(prompt))
        self.list = QListWidget(self)
        row = 0
        for i, video in enumerate(videos):
            text = f"{video.video_id}  —  {video.n_frames} frames, {video.n_labeled} labeled"
            if current is not None and Path(video.folder) == Path(current):
                text += "  (open)"
                row = (i + 1) % len(videos)  # start on the video after the open one
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, str(video.folder))
            self.list.addItem(item)
        if videos:
            self.list.setCurrentRow(row)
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
    """Offers a workspace's videos when its project.toml's schema layer opens, and switches videos.

    ``has_unsaved_edits``, ``save_labels`` and ``mark_saved`` come from Keypoint controls:
    whether edits wait to be saved, saving the selected layer (True when it saved), and
    noting that nothing open waits to be saved (after a switch leaves only the new video).
    """

    def __init__(
        self,
        viewer,
        *,
        bus,
        parent: QWidget,
        has_unsaved_edits: Callable[[], bool] = lambda: False,
        save_labels: Callable[[], bool] = lambda: False,
        mark_saved: Callable[[], None] = lambda: None,
    ) -> None:
        self.viewer = viewer
        self._parent = parent
        self._has_unsaved_edits = has_unsaved_edits
        self._save_labels = save_labels
        self._mark_saved = mark_saved
        self.dialog: VideoPickerDialog | None = None
        self.button = QPushButton(SWITCH_TEXT, parent)
        self.button.setToolTip("Close this video and open another of the project's videos")
        self.button.clicked.connect(reports_errors(SWITCH_TEXT, parent=parent)(self.switch))
        bus.subscribe(KeypointLayerAdded, lambda e: self._on_added(e.request.layer), owner=parent)
        for event in (ActiveLayerChanged, LayerInserted, LayerRemoved):
            bus.subscribe(event, lambda e: self.refresh(), owner=self.button)
        self.refresh()

    def refresh(self) -> None:
        """The button shows while a workspace video is open."""
        self.button.setVisible(self.current() is not None)

    def current(self) -> WorkspaceAnnotation | None:
        """The video to switch from: the active layer's, else the one video open."""
        found = active_annotation(self.viewer)
        if found is not None:
            return found
        sessions = video_sessions(self.viewer)
        open_videos = sessions.sessions() if sessions is not None else []
        return open_videos[0].annotation if len(open_videos) == 1 else None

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

    def switch(self) -> None:
        """List the open video's project's videos; the one picked replaces it (:meth:`switch_to`)."""
        current = self.current()
        if current is None:
            self.viewer.status = f"{SWITCH_TEXT.rstrip('…')}: make a FreeDLC workspace video's layer active first"
            return
        root = Path(current.root)
        videos = workspace_videos(root)
        if len(videos) < 2:
            self.viewer.status = f"{root.name} has no other video with extracted frames"
            return
        self.dialog = VideoPickerDialog(root, videos, parent=self._parent, current=current.dir)
        self.dialog.accepted.connect(lambda: self.switch_to(self.dialog.chosen()))
        self.dialog.show()

    def switch_to(self, folder: Path | None) -> bool:
        """Close the open video (after settling unsaved edits) and open ``folder``; True when switched."""
        if folder is None:
            return False
        current = self.current()
        if current is not None:
            if Path(current.dir) == Path(folder):
                self.viewer.status = f"{current.video_id} is already open"
                return False
            if not self._settle_unsaved(current):
                return False
            self._close(current)
        self.viewer.open(str(folder), plugin="napari-deeplabcut")
        opened = find_workspace_annotation(Path(folder))
        labels = points_layer_of(self.viewer, opened, LABELS_FILE) if opened is not None else None
        if labels is not None:
            self.viewer.layers.selection.active = labels
        sessions = video_sessions(self.viewer)
        if current is not None and sessions is not None and len(sessions.sessions()) == 1:
            self._mark_saved()  # what waited to be saved was saved or discarded with the old video
        if current is not None and opened is not None:
            logger.info("Switched from %s to %s", current.video_id, opened.video_id)
            self.viewer.status = f"{opened.video_id} open; {current.video_id} closed"
        return True

    def _settle_unsaved(self, current: WorkspaceAnnotation) -> bool:
        """Save, discard or stay, when edits wait to be saved; True to go on."""
        if not self._has_unsaved_edits():
            return True
        choice = self.ask_unsaved(current)
        if choice == "cancel":
            return False
        if choice == "save":
            labels = points_layer_of(self.viewer, current, LABELS_FILE)
            if labels is None:
                return True
            self.viewer.layers.selection.active = labels
            self.viewer.layers.selection = {labels}
            if not self._save_labels():
                self.viewer.status = f"{current.video_id} was not saved, so it stays open"
                return False
        return True

    def ask_unsaved(self, current: WorkspaceAnnotation) -> str:
        """ "save", "discard" or "cancel" (a dialog; tests replace it)."""
        box = QMessageBox(
            QMessageBox.Icon.Question,
            "Switch video",
            f"{current.video_id} has edits that are not saved.",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            self._parent,
        )
        box.setInformativeText("Save them before it closes?")
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        answer = box.exec()
        return {
            QMessageBox.StandardButton.Save: "save",
            QMessageBox.StandardButton.Discard: "discard",
        }.get(QMessageBox.StandardButton(answer), "cancel")

    def _close(self, annotation: WorkspaceAnnotation) -> None:
        """Remove the video's proposals, labels and frames (its lock goes with its last layer)."""
        for layer in (
            points_layer_of(self.viewer, annotation, PROPOSALS_FILE),
            points_layer_of(self.viewer, annotation, LABELS_FILE),
            image_layer_of(self.viewer, annotation),
        ):
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)

    def _open(self, folder: Path | None, schema_layer) -> None:
        if folder is None:
            return
        if not self.switch_to(folder):
            return
        if schema_layer in self.viewer.layers and is_config_placeholder_points_layer(schema_layer):
            self.viewer.layers.remove(schema_layer)  # the video's labels layer has the same schema
