"""napari and FreeDLC changing a video's annotation folder at the same time (core/workspace_contract.py)."""

from __future__ import annotations

import json
import os
import socket

import numpy as np
import pandas as pd

from napari_deeplabcut.core.workspace_contract import ANNOTATOR_LOCK
from napari_deeplabcut.events import unwrap

from ..workspace_utils import FRAMES, labels_long, make_workspace
from .test_workspace_session_e2e import _open, _save


def test_saving_keeps_what_freedlc_changed_on_disk_meanwhile(viewer, keypoint_controls, qtbot, tmp_path):
    # It used to save napari's copy over the file: an imported frame vanished, a changed one went back.
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:2]))
    labels = unwrap(_open(viewer, qtbot, folder)["clip-01 labels"])
    data = np.array(labels.data, copy=True)
    moved = int(np.flatnonzero(data[:, 0] == 0)[0])
    data[moved, 1:] += 3  # an edit in napari on frame 0
    features = labels.features.copy()
    labels.data = data
    labels.features = features

    disk = pd.read_parquet(folder / "labels.parquet")  # meanwhile, as fdlc import labels --force would
    changed = disk.copy()
    changed.loc[changed["image"] == FRAMES[1], "x"] += 50
    pd.concat([changed, labels_long([FRAMES[3]])]).to_parquet(folder / "labels.parquet", index=False)

    _save(viewer, keypoint_controls, qtbot, labels)
    saved = pd.read_parquet(folder / "labels.parquet")
    assert set(saved.dropna()["image"]) == {FRAMES[0], FRAMES[1], FRAMES[3]}  # the import stays
    frame1 = saved[saved["image"] == FRAMES[1]].dropna().sort_values("bodypart")
    np.testing.assert_allclose(
        frame1["x"], changed[changed["image"] == FRAMES[1]].dropna().sort_values("bodypart")["x"]
    )
    frame0 = saved[saved["image"] == FRAMES[0]].dropna()
    assert not np.allclose(frame0["x"].to_numpy(), disk[disk["image"] == FRAMES[0]].dropna()["x"].to_numpy())  # ours
    assert "kept" in viewer.status and "since napari read it" in viewer.status


def test_the_video_s_folder_holds_freedlc_s_lock_while_it_is_open(viewer, keypoint_controls, qtbot, tmp_path):
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))
    _open(viewer, qtbot, folder)
    lock = folder / ANNOTATOR_LOCK
    assert lock.is_file() and json.loads(lock.read_text())["pid"] == os.getpid()
    for layer in list(viewer.layers):
        viewer.layers.remove(layer)
    assert not lock.exists()  # the video closed: FreeDLC may change its labels again


def test_a_video_open_in_another_napari_is_said_in_the_viewer(viewer, keypoint_controls, qtbot, tmp_path):
    # It used to be only logged: two napari windows saving the same video went unnoticed.
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))
    other = {"pid": os.getppid(), "host": socket.gethostname(), "tool": "napari-freedlc", "contract": 2}
    (folder / ANNOTATOR_LOCK).write_text(json.dumps(other))
    _open(viewer, qtbot, folder)
    assert "open in another napari" in viewer.status
    assert json.loads((folder / ANNOTATOR_LOCK).read_text())["pid"] == os.getppid()  # theirs is left alone


def test_the_save_check_names_only_napari_s_changes_not_freedlc_s(
    viewer, keypoint_controls, qtbot, tmp_path, overwrite_confirm
):
    # It asked to confirm deleting the markers fdlc import labels --force had added: the
    # save keeps them, so it only names what napari itself deletes or moves.
    overwrite_confirm.capture()
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:2]))
    labels = unwrap(_open(viewer, qtbot, folder)["clip-01 labels"])
    disk = pd.read_parquet(folder / "labels.parquet")
    pd.concat([disk, labels_long([FRAMES[3]])]).to_parquet(folder / "labels.parquet", index=False)  # FreeDLC's
    _save(viewer, keypoint_controls, qtbot, labels)
    assert not overwrite_confirm.calls  # nothing on disk is lost or changed by napari
    assert FRAMES[3] in set(pd.read_parquet(folder / "labels.parquet").dropna()["image"])

    data = np.array(labels.data, copy=True)
    gone = int(np.flatnonzero(data[:, 0] == 1)[0])
    data[gone, 1:] = np.nan  # napari deletes a marker of frame 1
    features = labels.features.copy()
    labels.data = data
    labels.features = features
    _save(viewer, keypoint_controls, qtbot, labels)
    assert len(overwrite_confirm.calls) == 1 and overwrite_confirm.calls[0]["n_deletions"] == 1
    saved = set(pd.read_parquet(folder / "labels.parquet").dropna()["image"])
    assert FRAMES[3] in saved  # a second save keeps FreeDLC's markers too: napari never had them
    assert "kept" not in viewer.status  # and does not report them as new again
