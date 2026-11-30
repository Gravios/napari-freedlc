"""A FreeDLC workspace video's annotation files: locating, pixel space, long <-> wide, writing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from napari_deeplabcut.core import workspace_annotations as wa
from napari_deeplabcut.core.workspace_config import workspace_config_as_dict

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


@pytest.mark.parametrize("multi", [False, True])
def test_long_and_wide_round_trip(tmp_path, multi):
    individuals = INDIVIDUALS if multi else ["single"]
    long = labels_long(FRAMES[:3], individuals=individuals)
    if multi:  # a unique bodypart sits under "single"
        long = pd.concat([long, labels_long(FRAMES[:3], individuals=["single"], bodyparts=["arena"])])
    folder = make_workspace(tmp_path, multi=multi, unique=("arena",) if multi else (), labels=long)
    ann = wa.find_workspace_annotation(folder)
    config = workspace_config_as_dict(ann.manifest)

    wide = wa.long_to_wide(long, config, ann, scorer="gravio")
    assert list(wide.index) == [("frames", "original", name) for name in FRAMES[:3]]
    levels = ["scorer", "individuals", "bodyparts", "coords"] if multi else ["scorer", "bodyparts", "coords"]
    assert list(wide.columns.names) == levels
    back = wa.wide_to_long(wide).set_index(["image", "individual", "bodypart"]).sort_index()
    pd.testing.assert_frame_equal(back[["x", "y"]], long.set_index(["image", "individual", "bodypart"]).sort_index())


def test_markers_the_project_lacks_are_left_out_with_a_warning(tmp_path, caplog):
    long = labels_long(FRAMES[:1], bodyparts=[*BODYPARTS, "whisker"])
    folder = make_workspace(tmp_path, labels=long)
    ann = wa.find_workspace_annotation(folder)
    wide = wa.long_to_wide(long, workspace_config_as_dict(ann.manifest), ann, scorer="s")
    assert "whisker" not in set(wide.columns.get_level_values("bodyparts"))
    assert "whisker" in caplog.text


def test_napari_single_animal_tables_name_the_individual_single():
    columns = pd.MultiIndex.from_tuples(
        [("s", "", "snout", "x"), ("s", "", "snout", "y")], names=["scorer", "individuals", "bodyparts", "coords"]
    )
    wide = pd.DataFrame([[1.0, 2.0]], index=["frames/original/img0002.png"], columns=columns)
    long = wa.wide_to_long(wide)
    assert long.to_dict("records") == [
        {"image": "img0002.png", "individual": "single", "bodypart": "snout", "x": 1.0, "y": 2.0}
    ]


def test_read_long_and_read_wide_put_processed_labels_in_original_pixels(tmp_path):
    long = labels_long(FRAMES[:1])
    folder = make_workspace(
        tmp_path,
        labels=long.assign(x=long["x"] / 2, y=long["y"] / 4),
        labels_toml='space = "processed"\nscale_x = 0.5\nscale_y = 0.25\n',
    )
    ann = wa.find_workspace_annotation(folder)
    shown = wa.read_long(ann.labels, space=wa.read_labels_space(ann))
    np.testing.assert_allclose(shown[["x", "y"]], long[["x", "y"]])
    wide = wa.read_wide(ann.labels)
    assert wide.loc[("frames", "original", FRAMES[0]), ("gravio", "snout", "x")] == long.loc[0, "x"]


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
