"""Delete: removing the frame on screen from a workspace video's annotation set (ui/frame_removal.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from napari.layers import Image, Points

from napari_deeplabcut.config.keybinds import BindingContext, _remove_frame
from napari_deeplabcut.events import unwrap
from napari_deeplabcut.ui import frame_removal

from ..workspace_utils import FRAMES, labels_long, make_workspace, placed
from .test_mouse_scheme_e2e import RIGHT, _mouse, _press

LABELED = [FRAMES[0], FRAMES[3]]  # img0002, img0017
PROPOSED = [FRAMES[1], FRAMES[2]]  # img0007, img0012
GONE = FRAMES[1]


@pytest.fixture
def video(viewer, keypoint_controls, qtbot, tmp_path, monkeypatch):
    """A workspace video with labels, proposals and a processed copy of the frame to delete."""
    folder = make_workspace(tmp_path, labels=labels_long(LABELED), proposals=labels_long(PROPOSED, likelihood=0.9))
    processed = folder / "frames" / "processed"
    processed.mkdir(parents=True)
    (processed / GONE).write_bytes(b"processed frame")
    viewer.open(str(folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: sum(isinstance(ly, Points) for ly in viewer.layers) == 2, timeout=5_000)
    layers = {ly.name: unwrap(ly) for ly in viewer.layers}
    labels, proposals = layers["clip-01 labels"], layers["clip-01 proposals"]
    image = next(ly for ly in layers.values() if isinstance(ly, Image))
    viewer.layers.selection.active = labels
    viewer.dims.set_current_step(0, 1)  # img0007: proposals only
    qtbot.wait(10)
    asked = []

    def confirm(parent, annotation, name, *, labels, proposals):
        asked.append((name, labels, proposals))
        return confirm.answer

    confirm.answer = True
    monkeypatch.setattr(frame_removal, "confirm_removal", confirm)
    return folder, image, labels, proposals, asked, confirm


def _names(layer):
    return [str(p).rsplit("/", 1)[-1] for p in layer.metadata["paths"]]


def _rows(path):
    return pd.read_parquet(path) if path.is_file() else pd.DataFrame(columns=["image"])


def test_delete_removes_the_frame_files_rows_and_layer_frame(viewer, keypoint_controls, video):
    folder, image, labels, proposals, asked, _ = video
    original_bytes = (folder / "frames" / "original" / GONE).read_bytes()
    before = {
        "labels": np.array(labels.data, copy=True),
        "proposals": np.array(proposals.data, copy=True),
        "labels_rows": _rows(folder / "labels.parquet"),
    }

    _press(labels, "Delete")

    assert asked == [(GONE, 0, 3)]
    assert not (folder / "frames" / "original" / GONE).exists()
    assert not (folder / "frames" / "processed" / GONE).exists()
    assert sorted(p.name for p in (folder / "frames" / "original").iterdir()) == [n for n in FRAMES if n != GONE]
    assert set(_rows(folder / "proposals.parquet")["image"]) == {FRAMES[2]}
    pd.testing.assert_frame_equal(_rows(folder / "labels.parquet"), before["labels_rows"])  # nothing of it there

    assert image.data.shape[0] == len(FRAMES) - 1 and GONE not in _names(image)
    for layer in (labels, proposals):
        assert _names(layer) == [n for n in FRAMES if n != GONE]
    np.testing.assert_array_equal(np.unique(labels.data[:, 0]), [0, 2])  # img0017 moved up from 3
    np.testing.assert_array_equal(np.unique(proposals.data[:, 0]), [1])  # img0012 moved up from 2
    assert len(proposals.data) == 3 and viewer.dims.current_step[0] == 1
    assert len(keypoint_controls.layer_manager.image_paths) == len(FRAMES) - 1  # the session's cached frames

    _press(labels, "Ctrl+Z")
    assert (folder / "frames" / "original" / GONE).read_bytes() == original_bytes
    assert (folder / "frames" / "processed" / GONE).read_bytes() == b"processed frame"
    assert set(_rows(folder / "proposals.parquet")["image"]) == set(PROPOSED)
    assert image.data.shape[0] == len(FRAMES) and _names(image) == FRAMES
    assert len(keypoint_controls.layer_manager.image_paths) == len(FRAMES)
    np.testing.assert_array_equal(labels.data, before["labels"])
    np.testing.assert_array_equal(proposals.data, before["proposals"])
    assert set(proposals.properties["label"]) == {"snout", "paw", "tail"}
    np.asarray(image.data[1])  # the restored frame reads

    _press(labels, "Ctrl+Shift+Z")
    assert not (folder / "frames" / "original" / GONE).exists() and image.data.shape[0] == len(FRAMES) - 1


def test_cancelling_changes_nothing(viewer, video):
    folder, image, labels, proposals, asked, confirm = video
    confirm.answer = False
    _press(proposals, "Delete")
    assert asked and (folder / "frames" / "original" / GONE).exists()
    assert image.data.shape[0] == len(FRAMES) and _names(labels) == FRAMES


def test_unsaved_edits_stay_unsaved_and_are_undone_after_the_frame(qtbot, viewer, video):
    folder, image, labels, proposals, asked, _ = video
    viewer.dims.set_current_step(0, 3)
    snout = np.array(labels.data[3], copy=True)  # img0017's snout (frame 3)
    _mouse(labels, RIGHT, snout, snout + (0, 4.0, 4.0))
    qtbot.wait(1)
    on_disk = _rows(folder / "labels.parquet")
    viewer.dims.set_current_step(0, 1)
    _press(labels, "Delete")

    pd.testing.assert_frame_equal(_rows(folder / "labels.parquet"), on_disk)  # the move is not saved by it
    np.testing.assert_allclose(labels.data[3], snout + (-1, 4.0, 4.0))  # moved, and one frame up

    _press(labels, "Ctrl+Z")  # the frame comes back first...
    np.testing.assert_allclose(labels.data[3], snout + (0, 4.0, 4.0))
    _press(labels, "Ctrl+Z")  # ...then the move is undone
    np.testing.assert_allclose(labels.data[3], snout)


def test_the_only_frame_is_not_deleted(viewer, video):
    folder, image, labels, *_ = video
    labels.metadata["paths"] = labels.metadata["paths"][:1]
    viewer.dims.set_current_step(0, 0)
    _press(labels, "Delete")
    assert "only frame" in viewer.status and (folder / "frames" / "original" / FRAMES[0]).exists()


def test_elsewhere_delete_deletes_the_selected_points(viewer):
    layer = viewer.add_points(np.array([[0.0, 1.0, 1.0], [0.0, 5.0, 5.0]]))
    layer.selected_data = {0}
    _remove_frame(BindingContext(controls=None, store=None, viewer=viewer))(unwrap(layer))
    assert len(layer.data) == 1


def test_saving_after_a_removal_keeps_each_label_on_its_image(viewer, keypoint_controls, qtbot, video):
    from .test_workspace_session_e2e import _save

    folder, image, labels, *_ = video
    expected = placed(folder / "labels.parquet")[["x", "y"]]
    _press(labels, "Delete")
    _save(viewer, keypoint_controls, qtbot, labels)
    saved = placed(folder / "labels.parquet")[["x", "y"]]
    pd.testing.assert_frame_equal(saved, expected, check_dtype=False)
    assert GONE not in set(pd.read_parquet(folder / "labels.parquet")["image"])
