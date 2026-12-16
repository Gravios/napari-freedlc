"""Opening a workspace's project.toml offers its videos; a schema layer says it is not saved."""

from __future__ import annotations

from napari.layers import Image, Points

from napari_deeplabcut.core.layer_record import LayerRole, record_of
from napari_deeplabcut.ui.layer_status import view_only_note
from napari_deeplabcut.ui.video_picker import workspace_videos

from ..workspace_utils import FRAMES, VIDEO_ID, labels_long, make_workspace


def test_workspace_videos_lists_frames_and_labeled_frames(tmp_path):
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:2]))
    [video] = workspace_videos(folder.parents[2])
    assert (video.video_id, video.n_frames, video.n_labeled) == (VIDEO_ID, len(FRAMES), 2)


def test_project_toml_offers_its_videos_and_opens_the_one_picked(viewer, keypoint_controls, tmp_path, qtbot):
    root = make_workspace(tmp_path, labels=labels_long(FRAMES[:2])).parents[2]
    viewer.open(str(root / "project.toml"), plugin="napari-deeplabcut")
    picker = keypoint_controls.video_picker
    qtbot.waitUntil(lambda: picker.dialog is not None and picker.dialog.isVisible(), timeout=5_000)

    schema = next(ly for ly in viewer.layers if isinstance(ly, Points))
    assert view_only_note(schema).startswith("View only")
    assert VIDEO_ID in picker.dialog.list.item(0).text()

    picker.dialog.accept()
    qtbot.waitUntil(lambda: any(isinstance(ly, Image) for ly in viewer.layers), timeout=10_000)
    roles = [record_of(ly).role for ly in viewer.layers if isinstance(ly, Points)]
    assert LayerRole.SCHEMA not in roles and LayerRole.LABELS in roles  # the empty schema layer went
    labels = next(ly for ly in viewer.layers if record_of(ly).role is LayerRole.LABELS)
    assert view_only_note(labels) == ""
