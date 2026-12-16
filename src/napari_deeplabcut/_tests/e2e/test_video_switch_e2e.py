"""Switch video… (ui/video_picker.py): one workspace video per window."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from napari.layers import Image, Points

from napari_deeplabcut.core.layer_record import LayerRole, record_of
from napari_deeplabcut.events import unwrap

from ..workspace_utils import FRAME_SHAPE, FRAMES, VIDEO_ID, labels_long, make_workspace, placed, write_video_record

OTHER = "clip-02"
LOCK = ".napari.lock"


@pytest.fixture
def two_videos(tmp_path):
    """A workspace with clip-01 (two frames labeled) and clip-02 (three frames labeled)."""
    first = make_workspace(tmp_path, labels=labels_long(FRAMES[:2]))
    second = first.parent / OTHER
    shutil.copytree(first, second)
    labels_long(FRAMES[:3]).to_parquet(second / "labels.parquet", index=False)
    (second / "labels.toml").write_text((first / "labels.toml").read_text().replace(VIDEO_ID, OTHER), encoding="utf-8")
    write_video_record(first.parents[2], "original", FRAME_SHAPE[1], FRAME_SHAPE[0], video_id=OTHER)
    return first, second


def _open(viewer, qtbot, folder):
    viewer.open(str(folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    labels = unwrap(next(ly for ly in viewer.layers if record_of(ly).role is LayerRole.LABELS))
    viewer.layers.selection.active = labels
    return labels


def _videos_open(viewer) -> set[str]:
    return {
        record_of(ly).workspace_annotation().video_id
        for ly in viewer.layers
        if isinstance(ly, Image) and record_of(ly).role is LayerRole.FRAMES
    }


def _edit(labels, qtbot, controls):
    data = np.array(labels.data)
    data[0, 2] += 5.0
    labels.data = data
    qtbot.waitUntil(controls._has_unsaved_edits, timeout=2_000)


def test_switching_closes_the_open_video_and_opens_the_one_picked(viewer, keypoint_controls, qtbot, two_videos):
    first, second = two_videos
    _open(viewer, qtbot, first)
    picker = keypoint_controls.video_picker
    assert picker.button.isVisibleTo(keypoint_controls) and (first / LOCK).is_file()

    picker.switch()
    qtbot.waitUntil(lambda: picker.dialog is not None and picker.dialog.isVisible(), timeout=5_000)
    texts = [picker.dialog.list.item(i).text() for i in range(picker.dialog.list.count())]
    assert texts[0].endswith("(open)") and picker.dialog.chosen() == second  # starts on the next video

    picker.dialog.accept()
    qtbot.waitUntil(lambda: _videos_open(viewer) == {OTHER}, timeout=10_000)
    assert not (first / LOCK).exists() and (second / LOCK).is_file()
    active = viewer.layers.selection.active
    assert record_of(active).role is LayerRole.LABELS and record_of(active).workspace_annotation().dir == second


def test_unsaved_edits_can_be_kept_by_staying(viewer, keypoint_controls, qtbot, two_videos, monkeypatch):
    first, second = two_videos
    labels = _open(viewer, qtbot, first)
    _edit(labels, qtbot, keypoint_controls)
    picker = keypoint_controls.video_picker
    monkeypatch.setattr(picker, "ask_unsaved", lambda current: "cancel")

    assert not picker.switch_to(second)
    assert _videos_open(viewer) == {VIDEO_ID} and labels in viewer.layers


def test_unsaved_edits_are_saved_before_switching(viewer, keypoint_controls, qtbot, two_videos, monkeypatch):
    first, second = two_videos
    labels = _open(viewer, qtbot, first)
    before = placed(first / "labels.parquet")
    _edit(labels, qtbot, keypoint_controls)
    picker = keypoint_controls.video_picker
    monkeypatch.setattr(picker, "ask_unsaved", lambda current: "save")

    assert picker.switch_to(second)
    after = placed(first / "labels.parquet")
    assert len(after) == len(before) and not np.allclose(after["x"], before["x"])
    assert _videos_open(viewer) == {OTHER} and not keypoint_controls._has_unsaved_edits()


def test_unsaved_edits_can_be_discarded(viewer, keypoint_controls, qtbot, two_videos, monkeypatch):
    first, second = two_videos
    labels = _open(viewer, qtbot, first)
    before = (first / "labels.parquet").read_bytes()
    _edit(labels, qtbot, keypoint_controls)
    picker = keypoint_controls.video_picker
    monkeypatch.setattr(picker, "ask_unsaved", lambda current: "discard")

    assert picker.switch_to(second)
    assert (first / "labels.parquet").read_bytes() == before
    assert _videos_open(viewer) == {OTHER} and keypoint_controls._is_saved


def test_the_switch_button_shows_only_with_a_workspace_video_open(viewer, keypoint_controls, qtbot, two_videos):
    picker = keypoint_controls.video_picker
    assert not picker.button.isVisibleTo(keypoint_controls)
    first, _second = two_videos
    _open(viewer, qtbot, first)
    qtbot.waitUntil(lambda: picker.button.isVisibleTo(keypoint_controls), timeout=2_000)
    assert any(a.text() == "Switch video…" for a in viewer.window.file_menu.actions())
