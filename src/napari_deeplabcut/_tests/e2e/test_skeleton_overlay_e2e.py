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
