"""A FreeDLC workspace video opened in napari directly: frames, labels and proposals, saved in place."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from napari.layers import Image, Points

from napari_deeplabcut.core import keypoints
from napari_deeplabcut.core.models import AnnotationKind

from ..workspace_utils import FRAMES, labels_long, make_workspace, placed


def _open(viewer, qtbot, path):
    viewer.open(str(path), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    return {ly.name: ly for ly in viewer.layers}


def _save(viewer, controls, qtbot, layer):
    viewer.layers.selection.select_only(layer)
    viewer.layers.selection.active = layer
    controls._save_layers_dialog(selected=True)
    qtbot.wait(50)


def _frame_of(image: str) -> int:
    return FRAMES.index(image)


@pytest.mark.parametrize("open_what", ["folder", "frames", "labels.parquet"])
def test_a_video_opens_with_its_frames_labels_and_proposals(viewer, keypoint_controls, qtbot, tmp_path, open_what):
    labels = labels_long(FRAMES[:2])
    folder = make_workspace(tmp_path, labels=labels, proposals=labels_long(FRAMES[3:4], likelihood=0.8))
    target = {"folder": folder, "frames": folder / "frames" / "original", "labels.parquet": folder / "labels.parquet"}
    layers = _open(viewer, qtbot, target[open_what])

    images = next(ly for ly in layers.values() if isinstance(ly, Image))
    assert images.data.shape[0] == len(FRAMES)
    shown = layers["clip-01 labels"]
    assert shown.metadata["io"]["kind"] is AnnotationKind.GT
    assert sorted(set(shown.data[:, 0].astype(int))) == [0, 1]
    first = labels.iloc[0]
    row = np.flatnonzero((shown.data[:, 0] == 0) & (np.asarray(shown.properties["label"]) == first["bodypart"]))
    np.testing.assert_allclose(shown.data[row[0], 1:], [first["y"], first["x"]])  # napari stores (frame, y, x)

    proposals = layers["clip-01 proposals"]
    assert proposals.metadata["io"]["kind"] is AnnotationKind.MACHINE
    assert proposals.metadata["save_target"]["source_relpath_posix"] == "labels.parquet"
    assert sorted(set(proposals.data[:, 0].astype(int))) == [3]


def test_saving_writes_labels_parquet_in_original_pixels(viewer, keypoint_controls, qtbot, tmp_path):
    original = labels_long(FRAMES[:2])  # stored in processed pixels at half size, as older FreeDLC did
    folder = make_workspace(
        tmp_path,
        labels=original.assign(x=original["x"] / 2, y=original["y"] / 2),
        labels_toml='space = "processed"\nscale_x = 0.5\nscale_y = 0.5\n',
    )
    layers = _open(viewer, qtbot, folder)
    shown = layers["clip-01 labels"]
    first = original.iloc[0]
    row = np.flatnonzero((shown.data[:, 0] == 0) & (np.asarray(shown.properties["label"]) == first["bodypart"]))
    np.testing.assert_allclose(shown.data[row[0], 1:], [first["y"], first["x"]])  # shown in original pixels

    store = keypoint_controls.get_layer_store(shown)
    viewer.dims.set_current_step(0, 4)
    store.current_keypoint = keypoints.Keypoint("paw", "")
    shown.add(np.array([4.0, 20.0, 30.0]))
    _save(viewer, keypoint_controls, qtbot, shown)

    saved = placed(folder / "labels.parquet")
    expected = pd.concat(
        [
            original,
            pd.DataFrame([{"image": FRAMES[4], "individual": "single", "bodypart": "paw", "x": 30.0, "y": 20.0}]),
        ]
    )
    pd.testing.assert_frame_equal(
        saved[["x", "y"]], expected.set_index(["image", "individual", "bodypart"]).sort_index()[["x", "y"]]
    )
    assert 'space = "original"' in (folder / "labels.toml").read_text()


def test_a_video_without_labels_is_labeled_from_scratch(viewer, keypoint_controls, qtbot, tmp_path):
    folder = make_workspace(tmp_path)
    layers = _open(viewer, qtbot, folder)
    shown = layers["clip-01 labels"]
    assert len(shown.data) == 0
    store = keypoint_controls.get_layer_store(shown)
    store.current_keypoint = keypoints.Keypoint("tail", "")
    shown.add(np.array([1.0, 11.0, 12.0]))
    _save(viewer, keypoint_controls, qtbot, shown)

    saved = placed(folder / "labels.parquet")
    assert saved.index.tolist() == [(FRAMES[1], "single", "tail")]
    assert saved[["x", "y"]].to_numpy().tolist() == [[12.0, 11.0]]
    assert (folder / "labels.toml").is_file()


def test_saving_the_proposals_accepts_them_and_spends_them(viewer, keypoint_controls, qtbot, tmp_path):
    labels = labels_long(FRAMES[:1])
    proposals = labels_long(FRAMES[2:4], likelihood=0.8)
    folder = make_workspace(tmp_path, labels=labels, proposals=proposals)
    layers = _open(viewer, qtbot, folder)
    _save(viewer, keypoint_controls, qtbot, layers["clip-01 proposals"])

    saved = placed(folder / "labels.parquet")
    assert sorted(saved.index.get_level_values("image").unique()) == FRAMES[:1] + FRAMES[2:4]
    pd.testing.assert_frame_equal(
        saved.loc[FRAMES[2:4], ["x", "y"]],
        proposals.set_index(["image", "individual", "bodypart"]).sort_index()[["x", "y"]],
    )
    assert not (folder / "proposals.parquet").exists()  # every proposed image is labeled now


def test_a_labels_save_after_accepting_proposals_keeps_them(viewer, keypoint_controls, qtbot, tmp_path):
    # The labels layer does not show accepted proposals: its next save must not take
    # them out as deleted in napari.
    labels = labels_long(FRAMES[:1])
    proposals = labels_long(FRAMES[2:4], likelihood=0.8)
    folder = make_workspace(tmp_path, labels=labels, proposals=proposals)
    layers = _open(viewer, qtbot, folder)
    _save(viewer, keypoint_controls, qtbot, layers["clip-01 proposals"])
    shown = layers["clip-01 labels"]
    data = shown.data.copy()
    data[:, 1:] += 1.0
    shown.data = data
    _save(viewer, keypoint_controls, qtbot, shown)

    saved = placed(folder / "labels.parquet")
    assert sorted(saved.index.get_level_values("image").unique()) == FRAMES[:1] + FRAMES[2:4]
    expected = labels.set_index(["image", "individual", "bodypart"]).sort_index()
    np.testing.assert_allclose(saved.loc[FRAMES[:1], ["x", "y"]], expected[["x", "y"]] + 1.0)  # napari's edit


def test_multi_animal_labels_save_under_their_individuals(viewer, keypoint_controls, qtbot, tmp_path):
    labels = labels_long(FRAMES[:1], individuals=["mouse1", "mouse2"])
    folder = make_workspace(tmp_path, multi=True, labels=labels)
    layers = _open(viewer, qtbot, folder)
    shown = layers["clip-01 labels"]
    assert sorted(set(shown.properties["id"])) == ["mouse1", "mouse2"]
    data = shown.data.copy()
    data[:, 1:] += 1.0
    shown.data = data
    _save(viewer, keypoint_controls, qtbot, shown)

    saved = placed(folder / "labels.parquet")
    expected = labels.set_index(["image", "individual", "bodypart"]).sort_index()
    np.testing.assert_allclose(saved[["x", "y"]], expected[["x", "y"]] + 1.0)
