"""What a layer is: the record its reader stamps, and what record_of infers without one."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from napari.layers import Image, Points

from napari_deeplabcut._tests.workspace_utils import FRAMES, labels_long, make_workspace, write_manifest
from napari_deeplabcut.core.io import read_config
from napari_deeplabcut.core.layer_record import (
    RECORD_KEY,
    LayerRecord,
    LayerRole,
    frame_names,
    frame_paths,
    record_of,
    set_frame_paths,
    stamp,
)
from napari_deeplabcut.core.workspace_annotations import find_workspace_annotation
from napari_deeplabcut.core.workspace_reader import read_workspace_annotation
from napari_deeplabcut.tracking.core.data import build_tracking_result_metadata


def _roles(layer_data):
    return [(kind, LayerRecord.from_dict(props["metadata"][RECORD_KEY])) for _d, props, kind in layer_data]


def test_the_workspace_reader_stamps_frames_labels_and_proposals(tmp_path):
    folder = make_workspace(
        tmp_path,
        multi=True,
        labels=labels_long(FRAMES[:1], individuals=["mouse1", "mouse2"]),
        proposals=labels_long(FRAMES[2:3], individuals=["mouse1", "mouse2"], likelihood=0.9),
    )
    roles = _roles(read_workspace_annotation(find_workspace_annotation(folder)))
    assert [(kind, r.role) for kind, r in roles] == [
        ("image", LayerRole.FRAMES),
        ("points", LayerRole.PROPOSALS),
        ("points", LayerRole.LABELS),
    ]
    assert all(r.annotation == str(folder) and r.project == str(tmp_path / "ws") for _k, r in roles)
    assert [r.multi_animal for _k, r in roles] == [False, True, True]


def test_a_project_toml_or_config_yaml_is_a_schema(tmp_path):
    manifest = write_manifest(tmp_path / "ws")
    ((_d, props, _k),) = read_config(str(manifest))
    record = LayerRecord.from_dict(props["metadata"][RECORD_KEY])
    assert record.role is LayerRole.SCHEMA and record.project == str(tmp_path / "ws")


def test_a_schema_stays_a_schema_once_a_point_is_placed():
    # the old check took a layer with points for a labeled one: its save then went astray
    layer = Points(np.zeros((0, 3)), metadata=stamp({}, LayerRecord(LayerRole.SCHEMA, project="/p")))
    layer.add(np.array([0, 1.0, 2.0]))
    assert record_of(layer).role is LayerRole.SCHEMA


def test_a_tracking_result_is_not_the_labels_it_was_made_from():
    source = stamp({"project": "/p"}, LayerRecord(LayerRole.LABELS, "/p/a", "/p", multi_animal=True))
    metadata = build_tracking_result_metadata(source, tracker_name="t", source_layer_name="labels", query_frame=0)
    record = record_of(Points(np.zeros((0, 3)), metadata=metadata))
    assert record == LayerRecord(LayerRole.TRACKING_RESULT, project="/p", multi_animal=True)
    assert record_of(Points(np.zeros((0, 3)), metadata=source)).role is LayerRole.LABELS  # the source is untouched


def test_a_record_reads_back_from_its_object_or_its_dict():
    record = LayerRecord(LayerRole.PROPOSALS, "/p/a", "/p")
    assert record_of(Points(np.zeros((0, 3)), metadata={RECORD_KEY: record})) == record
    assert record_of(Points(np.zeros((0, 3)), metadata={RECORD_KEY: record.to_dict()})) == record


def test_layers_without_a_stamp_are_inferred_or_other(tmp_path):
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))
    frames = Image(np.zeros((2, 4, 4)), metadata={"root": str(folder / "frames" / "original")})
    assert record_of(frames).role is LayerRole.FRAMES
    labels = Points(
        np.zeros((0, 3)), metadata={"io": {"source_relpath_posix": "labels.parquet", "project_root": str(folder)}}
    )
    assert record_of(labels).role is LayerRole.LABELS and record_of(labels).annotation == str(folder)
    assert record_of(Points(np.zeros((0, 3)))).role is LayerRole.OTHER
    assert record_of(Image(np.zeros((4, 4)))).role is LayerRole.OTHER
    ids = Points(np.zeros((2, 3)), properties={"id": ["mouse1", "mouse2"], "label": ["a", "a"]})
    assert record_of(ids).multi_animal


def test_an_unreadable_stamp_falls_back_to_inference():
    layer = Points(np.zeros((0, 3)), metadata={RECORD_KEY: {"role": "no such role"}})
    assert record_of(layer).role is LayerRole.OTHER


def test_a_layer_s_frames_read_and_written_by_one_name():
    layer = Points(np.zeros((0, 3)))
    assert frame_paths(layer) == [] and frame_names(layer) == []
    set_frame_paths(layer, ("frames/original/img0002.png", "frames/original/img0007.png"))
    assert frame_paths(layer) == ["frames/original/img0002.png", "frames/original/img0007.png"]
    assert frame_names(layer) == ["img0002.png", "img0007.png"]
    assert isinstance(layer.metadata["paths"], list)  # what napari and older code read


# ---------------------------------------------------------------------------- metadata accessors
def test_marker_style_reads_what_the_metadata_says_and_defaults_the_rest():
    from napari_deeplabcut.core.layer_record import MarkerStyle, marker_style, set_marker_style

    layer = SimpleNamespace(metadata={"config_colormap": "magma", "dotsize": 6, "bodypart_sizes": {"snout": 12}})
    style = marker_style(layer)
    assert style.config_colormap == "magma" and style.dotsize == 6.0 and style.bodypart_sizes == {"snout": 12}
    assert style.face_color_cycles == {} and style.skeleton == []
    assert marker_style(SimpleNamespace(metadata=None)) == MarkerStyle()

    set_marker_style(layer, dotsize=9.0)
    assert marker_style(layer).dotsize == 9.0
    with pytest.raises(TypeError):
        set_marker_style(layer, header={})  # not a style field


def test_set_project_keeps_a_known_one_when_asked_and_tells_the_record():
    from napari_deeplabcut.core.layer_record import project_of, set_project

    layer = SimpleNamespace(metadata={})
    stamp(layer.metadata, LayerRecord(LayerRole.VIDEO))
    set_project(layer, "/p1")
    set_project(layer, "/p2", keep_existing=True)
    assert project_of(layer) == "/p1"
    assert record_of(layer).project == "/p1"
    set_project(layer, "/p2")
    assert project_of(layer) == "/p2"
    assert record_of(layer).project == "/p2"  # the record follows when a project is overwritten


def test_the_other_accessors_read_their_keys():
    from napari_deeplabcut.core import layer_record as lr

    layer = SimpleNamespace(
        metadata={
            "root": "/frames",
            "tables": {"quadruped": {"snout": "nose"}},
            "dlc": {"session_role": "video"},
            "ndlc_tracking": {"kind": "cotracker-result"},
        }
    )
    assert lr.root_of(layer) == "/frames"
    assert lr.conversion_tables(layer) == {"quadruped": {"snout": "nose"}}
    assert lr.session_info(layer) == {"session_role": "video"}
    assert lr.tracking_info(layer) == {"kind": "cotracker-result"}
    copy = lr.copied_metadata(layer)
    copy["tables"]["quadruped"]["snout"] = "changed"
    assert lr.conversion_tables(layer)["quadruped"]["snout"] == "nose"  # a deep copy

    trails = SimpleNamespace(metadata=None)
    lr.set_trails_source(trails, 42, "/anchor")
    assert lr.trails_source(trails) == (42, "/anchor")
