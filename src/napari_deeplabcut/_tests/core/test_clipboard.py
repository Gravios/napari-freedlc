"""Copy and paste of keypoints (core/clipboard.py), on plain Points layers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from napari_deeplabcut.core import clipboard


def _layer(viewer, rows, labels, *, sizes=None):
    layer = viewer.add_points(
        np.asarray(rows, dtype=float),
        features=pd.DataFrame({"label": labels, "id": [""] * len(labels)}),
        size=sizes if sizes is not None else 5,
    )
    return layer


def test_nothing_selected_copies_nothing(viewer):
    layer = _layer(viewer, [[0, 1, 1]], ["head"])
    assert clipboard.copy_selected(layer) == 0


def test_paste_lands_on_the_frame_on_screen_with_its_features_and_sizes(viewer):
    viewer.add_image(np.zeros((3, 16, 16)))
    layer = _layer(viewer, [[0, 1, 2], [0, 3, 4]], ["head", "tail"], sizes=np.array([7.0, 9.0]))
    layer.selected_data = {0, 1}
    assert clipboard.copy_selected(layer) == 2
    viewer.dims.set_current_step(0, 2)
    assert clipboard.paste(layer, viewer) == 2
    np.testing.assert_array_equal(layer.data[2:], [[2, 1, 2], [2, 3, 4]])
    assert list(layer.features["label"][2:]) == ["head", "tail"]
    np.testing.assert_array_equal(np.asarray(layer.size)[2:], [7.0, 9.0])
    assert layer.selected_data == {2, 3}  # the pasted markers


def test_keypoints_the_frame_has_are_not_pasted_again(viewer):
    viewer.add_image(np.zeros((2, 16, 16)))
    layer = _layer(viewer, [[0, 1, 2], [0, 3, 4], [1, 5, 5]], ["head", "tail", "head"])
    layer.selected_data = {0, 1}
    clipboard.copy_selected(layer)
    viewer.dims.set_current_step(0, 1)  # has a head already
    assert clipboard.paste(layer, viewer) == 1
    assert list(layer.features["label"]) == ["head", "tail", "head", "tail"]
    viewer.dims.set_current_step(0, 0)
    assert clipboard.paste(layer, viewer) == 0  # the frame copied from has both


def test_paste_goes_into_another_layer(viewer):
    viewer.add_image(np.zeros((2, 16, 16)))
    source = _layer(viewer, [[0, 1, 2]], ["head"])
    target = _layer(viewer, [[1, 8, 8]], ["tail"])
    source.selected_data = {0}
    clipboard.copy_selected(source)
    viewer.dims.set_current_step(0, 1)
    assert clipboard.paste(target, viewer) == 1
    assert list(target.features["label"]) == ["tail", "head"]
