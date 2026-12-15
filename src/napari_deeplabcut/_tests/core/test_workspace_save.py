"""A workspace video's labels layer saved straight to labels.parquet (core/workspace_save.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from napari.layers import Points

from napari_deeplabcut._tests.workspace_utils import BODYPARTS, FRAMES, labels_long, make_workspace, placed
from napari_deeplabcut.core.workspace_annotations import SaveBaseline, find_workspace_annotation, read_long
from napari_deeplabcut.core.workspace_save import labels_of_layer, preview_labels_save, save_labels_layer


def _layer(rows, *, individuals=None):
    """A labels layer of FRAMES: rows of (frame, bodypart, x, y)."""
    data = np.array([[f, y, x] for f, _bp, x, y in rows], dtype=float).reshape(-1, 3)
    features = pd.DataFrame(
        {
            "label": [bp for _f, bp, _x, _y in rows],
            "id": individuals if individuals is not None else [""] * len(rows),
        }
    )
    return Points(data, features=features, metadata={"paths": [f"frames/original/{f}" for f in FRAMES]})


def test_a_layer_s_markers_become_long_labels_named_by_its_frames():
    layer = _layer([(0, "snout", 10.0, 11.0), (2, "paw", 20.0, 21.0)])
    long = labels_of_layer(layer)
    assert list(long.columns) == ["image", "individual", "bodypart", "x", "y"]
    assert long.to_dict("records") == [
        {"image": FRAMES[0], "individual": "single", "bodypart": "snout", "x": 10.0, "y": 11.0},
        {"image": FRAMES[2], "individual": "single", "bodypart": "paw", "x": 20.0, "y": 21.0},
    ]


def test_a_marker_placed_twice_counts_once_the_last():
    layer = _layer([(0, "snout", 10.0, 11.0), (0, "snout", 30.0, 31.0)])
    long = labels_of_layer(layer)
    assert len(long) == 1 and (long.x.iloc[0], long.y.iloc[0]) == (30.0, 31.0)


def test_unplaced_markers_and_frames_outside_the_video_are_left_out():
    layer = _layer([(0, "snout", np.nan, np.nan), (99, "paw", 1.0, 2.0), (1, "tail", 5.0, 6.0)])
    assert labels_of_layer(layer)[["image", "bodypart"]].values.tolist() == [[FRAMES[1], "tail"]]


def test_individuals_are_kept_by_name():
    layer = _layer([(0, "snout", 1.0, 2.0), (0, "snout", 3.0, 4.0)], individuals=["mouse1", "mouse2"])
    assert labels_of_layer(layer)["individual"].tolist() == ["mouse1", "mouse2"]


def test_saving_writes_labels_parquet_and_no_dlc_file(tmp_path):
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))
    annotation = find_workspace_annotation(folder)
    baseline = SaveBaseline.read(annotation)
    layer = _layer([(0, bp, 5.0 + i, 6.0 + i) for i, bp in enumerate(BODYPARTS)] + [(3, "paw", 7.0, 8.0)])
    before = {p.name for p in folder.rglob("*")}
    written = save_labels_layer(layer, annotation, baseline)
    assert [p.name for p in written][0] == "labels.parquet"
    assert {p.name for p in folder.rglob("*")} - before <= {"labels.toml"}
    assert not list(tmp_path.rglob("*.h5")) and not list(tmp_path.rglob("CollectedData*"))
    assert set(placed(folder / "labels.parquet").index.get_level_values("image")) == {FRAMES[0], FRAMES[3]}


def test_the_preview_names_only_what_napari_moves_or_deletes(tmp_path):
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:2]))
    annotation = find_workspace_annotation(folder)
    disk = read_long(annotation.labels)
    baseline = SaveBaseline.read(annotation)
    rows = [
        (FRAMES.index(r.image), r.bodypart, r.x, r.y)
        for r in disk.dropna(subset=["x"]).itertuples()
        if not (r.image == FRAMES[1] and r.bodypart == "tail")  # napari deletes one marker
    ]
    rows = [(f, bp, x + 3.0 if (f, bp) == (0, "snout") else x, y) for f, bp, x, y in rows]  # and moves one
    layer = _layer(rows)
    # FreeDLC adds a frame on disk meanwhile: the save keeps it, the preview leaves it out
    pd.concat([disk, labels_long([FRAMES[4]])]).to_parquet(annotation.labels, index=False)

    report = preview_labels_save(layer, annotation, baseline)
    assert (report.n_overwrites, report.n_deletions, report.n_frames) == (1, 1, 2)
    assert [(e.frame_label, e.keypoints, e.deleted_keypoints) for e in report.entries] == [
        (FRAMES[0], ("snout",), ()),
        (FRAMES[1], (), ("tail",)),
    ]
    save_labels_layer(layer, annotation, baseline)
    assert FRAMES[4] in set(placed(folder / "labels.parquet").index.get_level_values("image"))


def test_nothing_to_confirm_when_the_save_changes_nothing_on_disk(tmp_path):
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))
    annotation = find_workspace_annotation(folder)
    disk = read_long(annotation.labels)
    baseline = SaveBaseline.read(annotation)
    rows = [(0, r.bodypart, r.x, r.y) for r in disk.dropna(subset=["x"]).itertuples()] + [(2, "paw", 1.0, 1.0)]
    assert preview_labels_save(_layer(rows), annotation, baseline) is None  # adding a marker overwrites nothing
