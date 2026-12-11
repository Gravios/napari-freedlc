"""File > Reload video frames (ui/frame_reload.py)."""

from __future__ import annotations

import numpy as np
from napari.layers import Image, Points
from skimage.io import imsave

from napari_deeplabcut.events import unwrap

from ..workspace_utils import FRAME_SHAPE, FRAMES, labels_long, make_workspace

NEW = "img0004.png"  # extracted while the video is open: between img0002 and img0007


def _open(viewer, qtbot, folder):
    viewer.open(str(folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    labels = unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels"))
    viewer.layers.selection.active = labels
    return labels


def _names(layer):
    return [str(p).rsplit("/", 1)[-1] for p in layer.metadata["paths"]]


def _add_frame(folder):
    imsave(folder / "frames" / "original" / NEW, np.zeros((*FRAME_SHAPE, 3), np.uint8), check_contrast=False)


def test_new_frames_take_their_places_and_the_labels_follow_their_images(viewer, keypoint_controls, qtbot, tmp_path):
    folder = make_workspace(tmp_path, labels=labels_long([FRAMES[1]]))  # img0007
    labels = _open(viewer, qtbot, folder)
    before = labels.data[labels.data[:, 0] == 1].copy()
    viewer.dims.set_current_step(0, 3)  # img0017 on screen
    assert not keypoint_controls._reload_video_frames()  # nothing new yet
    assert "no frames were added" in viewer.status

    _add_frame(folder)
    assert keypoint_controls._reload_video_frames()
    image = next(ly for ly in viewer.layers if isinstance(ly, Image))
    labels = unwrap(viewer.layers.selection.active)
    assert labels.name == "clip-01 labels" and _names(image) == [FRAMES[0], NEW, *FRAMES[1:]]
    np.testing.assert_allclose(labels.data[:, 1:], before[:, 1:])  # still on img0007, now frame 2
    assert set(labels.data[:, 0].astype(int)) == {2}
    assert viewer.dims.current_step[0] == 4  # img0017 still on screen
    assert sum(isinstance(ly, Image) for ly in viewer.layers) == 1 and "1 new frame(s)" in viewer.status


def test_unsaved_edits_are_not_thrown_away(viewer, keypoint_controls, qtbot, tmp_path, monkeypatch):
    from qtpy.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
    folder = make_workspace(tmp_path, labels=labels_long([FRAMES[1]]))
    labels = _open(viewer, qtbot, folder)
    qtbot.wait(10)
    features = labels.features.iloc[:-1].reset_index(drop=True)
    labels.data = labels.data[:-1]  # an edit, not saved
    labels.features = features
    qtbot.wait(1)
    _add_frame(folder)
    assert not keypoint_controls._reload_video_frames()
    assert shown and "Save the labels first" in shown[0]
    assert unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels")) is labels  # left open
