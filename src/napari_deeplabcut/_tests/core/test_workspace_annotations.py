"""A FreeDLC workspace video's annotation files: locating, pixel space, long <-> wide, writing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from napari_deeplabcut.core import workspace_annotations as wa
from napari_deeplabcut.core.models import AnnotationKind
from napari_deeplabcut.core.workspace_config import workspace_config_as_dict
from napari_deeplabcut.core.workspace_reader import _points_layer

from ..workspace_utils import BODYPARTS, FRAMES, INDIVIDUALS, VIDEO_ID, labels_long, make_workspace, placed


def test_the_annotation_folder_is_found_from_anything_in_it(tmp_path):
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:2]))
    for start in (
        folder,
        folder / "frames",
        folder / "frames" / "original",
        folder / "frames/original" / FRAMES[0],
        folder / "labels.parquet",
    ):
        found = wa.find_workspace_annotation(start)
        assert found == wa.WorkspaceAnnotation(root=tmp_path / "ws", video_id=VIDEO_ID), start
    assert found.frames() == [folder / "frames" / "original" / name for name in FRAMES]
    assert wa.is_workspace_table(folder / "labels.parquet") and not wa.is_workspace_table(folder / "other.parquet")


def test_a_folder_outside_a_workspace_is_not_an_annotation_folder(tmp_path):
    folder = tmp_path / "sources" / "annotations" / "vid"  # the shape, but no project.toml
    folder.mkdir(parents=True)
    assert wa.find_workspace_annotation(folder) is None
    assert wa.find_workspace_annotation(tmp_path / "ws" / "labeled-data" / "vid") is None


def test_the_labels_space_comes_from_labels_toml_or_the_videos(tmp_path):
    folder = make_workspace(
        tmp_path, labels=labels_long(FRAMES[:1]), labels_toml='space = "processed"\nscale_x = 0.5\nscale_y = 0.25\n'
    )
    ann = wa.find_workspace_annotation(folder)
    assert wa.read_labels_space(ann) == wa.LabelsSpace("processed", 0.5, 0.25)
    assert wa.read_labels_space(ann).to_original() == (2.0, 4.0)

    (folder / "labels.toml").unlink()  # labels from before FreeDLC kept the record
    assert wa.read_labels_space(ann) == wa.LabelsSpace()  # no processed video: original
    from ..workspace_utils import write_video_record

    write_video_record(tmp_path / "ws", "processed", 32, 24)
    assert wa.read_labels_space(ann) == wa.LabelsSpace("processed", 0.5, 0.5)


def test_processed_labels_without_a_scale_cannot_be_shown():
    with pytest.raises(ValueError, match="scale"):
        wa.LabelsSpace("processed", 0.0, 0.0).to_original()


def test_keypoint_slots_follow_the_project():
    single = {"bodyparts": ["snout", "tail"], "uniquebodyparts": ["arena"]}
    assert wa.keypoint_slots(single) == [("single", "snout"), ("single", "tail"), ("single", "arena")]
    multi = {
        "multianimalproject": True,
        "individuals": ["a", "b"],
        "multianimalbodyparts": ["snout"],
        "uniquebodyparts": ["arena"],
    }
    assert wa.keypoint_slots(multi) == [("a", "snout"), ("b", "snout"), ("single", "arena")]


@pytest.mark.parametrize("multi", [False, True])
def test_a_labels_layer_holds_every_placed_marker(tmp_path, multi):
    individuals = INDIVIDUALS if multi else ["single"]
    long = labels_long(FRAMES[:3], individuals=individuals)
    if multi:  # a unique bodypart sits under "single"
        long = pd.concat([long, labels_long(FRAMES[:3], individuals=["single"], bodyparts=["arena"])])
    folder = make_workspace(tmp_path, multi=multi, unique=("arena",) if multi else (), labels=long)
    ann = wa.find_workspace_annotation(folder)
    data, props, _ = _points_layer(ann, long, workspace_config_as_dict(ann.manifest), kind=AnnotationKind.GT)
    assert [Path(p).name for p in props["metadata"]["paths"]][:3] == FRAMES[:3]
    shown = pd.DataFrame(
        {
            "image": [Path(props["metadata"]["paths"][int(f)]).name for f in data[:, 0]],
            "individual": props["properties"]["id"] if multi else ["single"] * len(data),
            "bodypart": props["properties"]["label"],
            "x": data[:, 2],
            "y": data[:, 1],
        }
    ).set_index(["image", "individual", "bodypart"])
    pd.testing.assert_frame_equal(shown.sort_index(), long.set_index(["image", "individual", "bodypart"]).sort_index())


def test_markers_the_project_does_not_have_are_left_out(tmp_path, caplog):
    long = labels_long(FRAMES[:1], bodyparts=[*BODYPARTS, "whisker"])
    folder = make_workspace(tmp_path, labels=long)
    ann = wa.find_workspace_annotation(folder)
    _, props, _ = _points_layer(ann, long, workspace_config_as_dict(ann.manifest), kind=AnnotationKind.GT)
    assert "whisker" not in set(props["properties"]["label"])
    assert "whisker" in caplog.text


def test_read_long_puts_processed_labels_in_original_pixels(tmp_path):
    long = labels_long(FRAMES[:1])
    folder = make_workspace(
        tmp_path,
        labels=long.assign(x=long["x"] / 2, y=long["y"] / 4),
        labels_toml='space = "processed"\nscale_x = 0.5\nscale_y = 0.25\n',
    )
    ann = wa.find_workspace_annotation(folder)
    shown = wa.read_long(ann.labels, space=wa.read_labels_space(ann))
    np.testing.assert_allclose(shown[["x", "y"]], long[["x", "y"]])


def test_write_labels_records_original_pixels_and_spends_proposals(tmp_path):
    proposals = labels_long(FRAMES[1:4], likelihood=0.9)
    folder = make_workspace(
        tmp_path,
        labels=labels_long(FRAMES[:1]),
        labels_toml='space = "processed"\nscale_x = 0.5\nscale_y = 0.5\n',
        proposals=proposals,
    )
    ann = wa.find_workspace_annotation(folder)
    new = labels_long(FRAMES[:2])  # FRAMES[1] now labeled: its proposals are spent
    written = wa.write_labels(ann, new)
    assert written == [ann.labels, ann.labels_record, ann.proposals]
    pd.testing.assert_frame_equal(placed(ann.labels), new.set_index(["image", "individual", "bodypart"]).sort_index())
    assert wa.read_labels_space(ann) == wa.LabelsSpace()
    assert 'video_id = "clip-01"' in ann.labels_record.read_text()
    assert sorted(pd.read_parquet(ann.proposals)["image"].unique()) == FRAMES[2:4]
    assert not list(folder.glob(".*part*"))  # no partial files left behind

    assert wa.prune_proposals(ann, FRAMES) == 2  # every proposed image labeled: the file goes
    assert not ann.proposals.exists() and wa.prune_proposals(ann, FRAMES) == 0


def test_a_marker_in_labels_parquet_twice_shows_once_the_last_row(tmp_path):
    """The save keeps the last row of a repeated marker; the layer shows that one too."""
    long = labels_long(FRAMES[:1])
    repeated = pd.concat([long, long.iloc[:1].assign(x=99.0)], ignore_index=True)
    ann = wa.find_workspace_annotation(make_workspace(tmp_path, labels=repeated))
    data, props, _ = _points_layer(
        ann, wa.read_long(ann.labels), workspace_config_as_dict(ann.manifest), kind=AnnotationKind.GT
    )
    assert len(data) == len(long)
    first = list(props["properties"]["label"]).index(long.iloc[0]["bodypart"])
    assert data[first, 2] == 99.0
