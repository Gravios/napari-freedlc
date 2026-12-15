"""Keypoint controls' Show skeleton (ui/skeleton_overlay.py)."""

from __future__ import annotations

import numpy as np
from napari.layers import Points, Vectors

from napari_deeplabcut.events import unwrap
from napari_deeplabcut.ui.skeleton_overlay import LAYER_NAME

from ..workspace_utils import FRAMES, labels_long, make_workspace


def _open_with_skeleton(viewer, qtbot, tmp_path):
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))
    manifest = folder.parent.parent.parent / "project.toml"
    manifest.write_text(
        manifest.read_text().replace("skeleton = []", 'skeleton = [["snout", "paw"], ["paw", "tail"], ["tail", "ear"]]')
    )
    viewer.open(str(folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    labels = unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels"))
    viewer.layers.selection.active = labels
    viewer.dims.set_current_step(0, 0)
    return labels


def _overlay(viewer):
    return next((ly for ly in viewer.layers if isinstance(ly, Vectors) and ly.name == LAYER_NAME), None)


def test_the_skeleton_joins_the_markers_on_the_frame_shown(viewer, keypoint_controls, qtbot, tmp_path):
    labels = _open_with_skeleton(viewer, qtbot, tmp_path)
    assert labels.metadata["skeleton"] == [["snout", "paw"], ["paw", "tail"], ["tail", "ear"]]
    assert _overlay(viewer) is None

    keypoint_controls._skeleton_cb.setChecked(True)
    overlay = _overlay(viewer)
    assert overlay is not None and unwrap(viewer.layers.selection.active) is labels  # labeling goes on
    assert len(overlay.data) == 2  # snout-paw, paw-tail ("ear" is no marker of the frame)

    def position(name):
        return labels.data[list(labels.features["label"]).index(name)]

    np.testing.assert_allclose(overlay.data[0][0], position("snout"))
    np.testing.assert_allclose(overlay.data[0][0] + overlay.data[0][1], position("paw"))

    viewer.dims.set_current_step(0, 2)  # nothing labeled there
    assert len(_overlay(viewer).data) == 0
    viewer.dims.set_current_step(0, 0)
    moved = np.array(labels.data, copy=True)
    tail = list(labels.features["label"]).index("tail")
    moved[tail, 1:] += 5
    features = labels.features.copy()
    labels.data = moved
    labels.features = features
    np.testing.assert_allclose(_overlay(viewer).data[1][0] + _overlay(viewer).data[1][1], moved[tail])  # follows

    keypoint_controls._skeleton_cb.setChecked(False)
    assert _overlay(viewer) is None


def _delete(viewer, qtbot, layer):
    viewer.layers.selection = {layer}
    viewer.window._qt_viewer.layerButtons.deleteButton.click()  # the layer list's trash button
    qtbot.wait(5)  # the overlay adds and removes its layer on the next event-loop turn


def test_deleting_the_skeleton_layer_turns_show_skeleton_off(viewer, keypoint_controls, qtbot, tmp_path):
    # It used to come straight back (and leave napari's sliders out of step: IndexError).
    labels = _open_with_skeleton(viewer, qtbot, tmp_path)
    keypoint_controls._skeleton_cb.setChecked(True)
    _delete(viewer, qtbot, _overlay(viewer))
    assert _overlay(viewer) is None and not keypoint_controls._skeleton_cb.isChecked()
    viewer.layers.selection.active = labels
    viewer.dims.set_current_step(0, 1)
    qtbot.wait(5)
    assert _overlay(viewer) is None  # stays off
    keypoint_controls._skeleton_cb.setChecked(True)
    assert _overlay(viewer) is not None


def test_with_the_skeleton_shown_a_video_reloads_and_its_layers_can_be_deleted(
    viewer, keypoint_controls, qtbot, tmp_path
):
    # Reloading removed the image while napari was still removing the labels' skeleton:
    # IndexError in napari's sliders, the video not reopened, layers no longer deletable.
    from skimage.io import imsave

    from ..workspace_utils import FRAME_SHAPE

    _open_with_skeleton(viewer, qtbot, tmp_path)
    keypoint_controls._skeleton_cb.setChecked(True)
    frames = unwrap(viewer.layers.selection.active).metadata["root"]  # frames/original
    imsave(f"{frames}/img0004.png", np.zeros((*FRAME_SHAPE, 3), np.uint8), check_contrast=False)
    assert keypoint_controls._reload_video_frames()
    qtbot.wait(5)
    assert sorted(ly.name for ly in viewer.layers) == ["clip-01 labels", "images", LAYER_NAME]
    assert len(_overlay(viewer).data) == 2 and keypoint_controls._skeleton_cb.isChecked()
    for name in ("images", "clip-01 labels"):
        _delete(viewer, qtbot, next(ly for ly in viewer.layers if ly.name == name))
    assert not len(viewer.layers)  # the skeleton went with its labels
