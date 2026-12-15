"""Every change of a keypoint layer's markers goes through one writer (core/layers.set_markers)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from napari.layers import Layer
from napari.utils.colormaps.standardize_color import transform_color

from napari_deeplabcut.core.layers import (
    append_markers,
    keep_and_add_markers,
    populate_keypoint_layer_properties,
    remove_markers,
    replace_frame_markers,
    set_markers,
)
from napari_deeplabcut.core.models import KeypointSchema

BODYPARTS = ["nose", "head", "tail"]


def _layer(rows):
    """A keypoint layer as the reader makes it (colored by bodypart through a color cycle)."""
    header = KeypointSchema.from_config({"scorer": "me", "bodyparts": BODYPARTS, "multianimalproject": False})
    labels = [label for label, *_ in rows]
    props = populate_keypoint_layer_properties(
        header, labels=labels, ids=[""] * len(labels), likelihood=np.ones(len(rows))
    )
    data = np.array([[f, y, x] for _, f, y, x in rows], dtype=float).reshape(-1, 3)
    return Layer.create(data, props, "points")


def _features(labels):
    return pd.DataFrame({"label": labels, "id": [""] * len(labels), "likelihood": 1.0, "valid": True})


def _colors_follow_bodyparts(layer):
    cycle = layer.metadata["face_color_cycles"]["label"]
    for label, face in zip(layer.features["label"], layer.face_color, strict=True):
        np.testing.assert_allclose(face, transform_color(cycle[label])[0])


def test_kept_markers_keep_their_styles_by_row_and_new_ones_get_the_current_style():
    layer = _layer([("nose", 0, 1, 1), ("head", 1, 2, 2), ("tail", 2, 3, 3)])
    layer.size = np.array([5.0, 7.0, 9.0])
    layer.symbol = ["disc", "ring", "square"]
    layer.current_size = 4
    added = keep_and_add_markers(layer, [True, False, True], [[1, 8, 8]], _features(["head"]))
    assert list(added) == [2]
    np.testing.assert_allclose(layer.data, [[0, 1, 1], [2, 3, 3], [1, 8, 8]])
    assert list(layer.features["label"]) == ["nose", "tail", "head"]
    np.testing.assert_allclose(layer.size, [5, 9, 4])
    assert [str(s) for s in layer.symbol] == ["disc", "square", "disc"]
    _colors_follow_bodyparts(layer)


def test_a_layer_opened_empty_gets_its_colors():
    layer = _layer([])
    layer.face_color_mode = "direct"  # how napari leaves an empty layer
    append_markers(layer, [[0, 1, 1], [0, 2, 2]], _features(["nose", "tail"]))
    assert (np.asarray(layer.face_color)[:, 3] == 1).all()
    _colors_follow_bodyparts(layer)


def test_emptying_a_cycle_colored_layer_and_filling_it_again():
    layer = _layer([("nose", 0, 1, 1), ("tail", 0, 2, 2)])
    remove_markers(layer, [False, False])  # napari would fail with KeyError: nan
    assert not len(layer.data) and not len(layer.features)
    replace_frame_markers(layer, 0, [[0, 3, 3]], _features(["head"]))
    assert list(layer.features["label"]) == ["head"]
    _colors_follow_bodyparts(layer)


def test_the_selection_is_cleared_and_mismatched_features_are_refused():
    layer = _layer([("nose", 0, 1, 1), ("tail", 1, 2, 2)])
    layer.selected_data = {1}
    replace_frame_markers(layer, 0, [[0, 5, 5]], _features(["nose"]))
    assert layer.selected_data == set()  # index 1 would now mean another marker
    with pytest.raises(ValueError, match="2 markers but 1 rows"):
        set_markers(layer, [[0, 1, 1], [0, 2, 2]], _features(["nose"]))
