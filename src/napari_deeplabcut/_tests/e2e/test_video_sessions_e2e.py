"""One owner per open workspace video (core/video_sessions.py)."""

from __future__ import annotations

import numpy as np
from napari.layers import Image, Points

from napari_deeplabcut.core.edit_history import not_an_edit
from napari_deeplabcut.core.video_sessions import video_sessions
from napari_deeplabcut.core.workspace_annotations import LABELS_FILE, PROPOSALS_FILE, find_workspace_annotation
from napari_deeplabcut.core.workspace_layers import image_layer_of, points_layer_of
from napari_deeplabcut.events import unwrap

from ..workspace_utils import FRAMES, labels_long, make_workspace
from .test_fdlc_panel_e2e import _frames_of, _on, _open, _press, fake_fdlc  # noqa: F401


def _names(viewer):
    return sorted(ly.name for ly in viewer.layers)


def test_a_video_opened_again_is_not_added_twice(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc):  # noqa: F811
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))
    _open(viewer, qtbot, folder)
    before = _names(viewer)
    labels = unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels"))

    viewer.open(str(folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: _names(viewer) == before, timeout=5_000)  # the second set is taken out
    assert "already open" in viewer.status and "Reload video frames" in viewer.status
    from qtpy.QtWidgets import QApplication, QMessageBox

    assert not [w for w in QApplication.topLevelWidgets() if isinstance(w, QMessageBox) and w.isVisible()]
    assert unwrap(viewer.layers.selection.active) is labels  # no "already loaded" box for the same video
    annotation = find_workspace_annotation(folder)
    assert points_layer_of(viewer, annotation, LABELS_FILE) is labels
    assert isinstance(image_layer_of(viewer, annotation), Image)

    viewer.layers.selection.active = labels  # Label frame goes on working, on any frame
    keypoint_controls.fdlc_panel.pcutoff.setValue(0.3)
    _press(keypoint_controls.fdlc_panel, qtbot, viewer, 3)
    assert set(_on(labels, 3)) == {"snout", "paw", "tail"}

    for layer in list(viewer.layers):  # and every layer can be deleted
        viewer.layers.selection = {layer}
        viewer.window._qt_viewer.layerButtons.deleteButton.click()
        qtbot.wait(5)
    assert not len(viewer.layers)
    assert not video_sessions(viewer).sessions()  # the session went with its layers


def test_labels_off_the_videos_frames_are_put_back_on_them(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc):  # noqa: F811
    # A labels layer that kept the frames it was read with (its labeled frames only) took
    # Label frame's markers on the labeled frame only: the other frames were not its own.
    folder = make_workspace(tmp_path, labels=labels_long([FRAMES[1]]))
    _open(viewer, qtbot, folder)
    labels = unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels"))
    image = next(ly for ly in viewer.layers if isinstance(ly, Image))
    labeled = _on(labels, 1)
    assert labeled and _frames_of(labels) == [1]
    with not_an_edit(labels):  # as the layer was read: the labeled frame only, frame 0 of its own
        labels.metadata["paths"] = [image.metadata["paths"][1]]
        data = np.array(labels.data, copy=True)
        data[:, 0] = 0
        labels.data = data

    viewer.layers.selection.active = labels
    keypoint_controls.fdlc_panel.pcutoff.setValue(0.3)
    _press(keypoint_controls.fdlc_panel, qtbot, viewer, 4)
    assert labels.metadata["paths"] == image.metadata["paths"]  # on the video's frames again
    assert _on(labels, 1) == labeled and set(_on(labels, 4)) == {"snout", "paw", "tail"}
    assert "3 marker(s) on" in viewer.status


def test_the_session_holds_the_videos_layers_and_forgets_removed_ones(
    viewer,
    keypoint_controls,
    qtbot,
    tmp_path,
    fake_fdlc,  # noqa: F811
):
    folder = make_workspace(tmp_path)
    labels = unwrap(_open(viewer, qtbot, folder)["clip-01 labels"])
    viewer.layers.selection.active = labels
    _press(keypoint_controls.fdlc_panel, qtbot, viewer, 2)  # writes proposals.parquet
    annotation = find_workspace_annotation(folder)
    session = video_sessions(viewer).session(annotation)
    assert session.layer(LABELS_FILE) is labels and session.image is not None
    assert session.frames() == FRAMES
    assert session.layer(PROPOSALS_FILE) is None  # its markers went into the labels
    viewer.layers.remove(labels)
    assert points_layer_of(viewer, annotation, LABELS_FILE) is None
    assert any(isinstance(ly, Points) for ly in viewer.layers) is False
