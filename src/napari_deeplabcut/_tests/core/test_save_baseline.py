"""Each viewer's labels layer of a video saves against what *it* shows (core/video_sessions.py)."""

from __future__ import annotations

import numpy as np
from napari.components import ViewerModel
from napari.layers import Layer

from napari_deeplabcut.core.layer_record import frame_names
from napari_deeplabcut.core.video_sessions import install_video_sessions, save_baseline
from napari_deeplabcut.core.workspace_annotations import LABELS_FILE, find_workspace_annotation, read_long
from napari_deeplabcut.core.workspace_reader import read_workspace_annotation
from napari_deeplabcut.core.workspace_save import save_labels_layer

from ..workspace_utils import FRAMES, labels_long, make_workspace


def _open(annotation):
    viewer = ViewerModel()
    install_video_sessions(viewer)
    for data in read_workspace_annotation(annotation):
        viewer.add_layer(Layer.create(*data))
    session = install_video_sessions(viewer).session(annotation)
    return viewer, session.layer(LABELS_FILE)


def _moved(layer, row: int, dx: float) -> tuple[tuple[str, str], float]:
    """Move marker ``row`` by ``dx``; its (image, bodypart) and new x."""
    data = np.array(layer.data)
    data[row, 2] += dx
    layer.data = data
    key = (frame_names(layer)[int(data[row, 0])], str(layer.properties["label"][row]))
    return key, float(data[row, 2])


def _x(annotation, key) -> float:
    saved = read_long(annotation.labels).set_index(["image", "bodypart"])
    return float(saved.loc[key, "x"])


def test_two_viewers_keep_their_own_baseline_and_keep_each_others_saves(tmp_path, qtbot):
    annotation = find_workspace_annotation(make_workspace(tmp_path, labels=labels_long(FRAMES[:2])))
    viewer_a, labels_a = _open(annotation)
    viewer_b, labels_b = _open(annotation)
    base_a, base_b = save_baseline(viewer_a, annotation), save_baseline(viewer_b, annotation)
    assert base_a is not None and base_b is not None and base_a is not base_b

    key_a, x_a = _moved(labels_a, 0, 10.0)  # A moves the first marker and saves
    save_labels_layer(labels_a, annotation, base_a)

    key_b, x_b = _moved(labels_b, 1, 20.0)  # B moves another marker and saves: A's move is a change on disk, kept
    save_labels_layer(labels_b, annotation, base_b)
    assert key_a != key_b
    assert np.isclose(_x(annotation, key_a), x_a) and np.isclose(_x(annotation, key_b), x_b)
    assert base_b.pop_notes()  # B was told it kept A's change
    viewer_a.layers.clear()
    viewer_b.layers.clear()
