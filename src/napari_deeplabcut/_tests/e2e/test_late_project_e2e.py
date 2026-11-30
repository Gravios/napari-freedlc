"""A video opened before its project's config.yaml joins the session later (lifecycle manager)."""

from __future__ import annotations

import shutil

from napari.layers import Image, Points

from napari_deeplabcut.core import io
from napari_deeplabcut.events import unwrap


def _open_video(viewer, qtbot, path):
    viewer.open(str(path), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Image) for ly in viewer.layers), timeout=5_000)
    return unwrap(next(ly for ly in viewer.layers if isinstance(ly, Image)))


def _write_config(folder):
    path = folder / "config.yaml"
    params = {"scorer": "me", "bodyparts": list("abc"), "dotsize": 4, "pcutoff": 0, "colormap": "viridis"}
    io.write_config(str(path), params=params)
    return path


def test_a_plain_video_joins_the_project_whose_config_is_opened_later(
    viewer, keypoint_controls, qtbot, tmp_path, video_path
):
    project = tmp_path / "project"
    (project / "videos").mkdir(parents=True)
    video = shutil.copy(video_path, project / "videos" / "clip.avi")
    manager = keypoint_controls.layer_manager

    layer = _open_video(viewer, qtbot, video)
    assert not manager.is_dlc_session_image_layer(layer)  # no config.yaml anywhere near it yet

    config = _write_config(project)
    viewer.open(str(config), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    assert manager.is_dlc_session_image_layer(layer)
    assert manager.active_dlc_image_layer() is layer
    assert layer.metadata["dlc"]["session_role"] == "video"


def test_a_video_outside_any_project_stays_plain(viewer, keypoint_controls, qtbot, tmp_path, video_path):
    (tmp_path / "loose").mkdir()
    video = shutil.copy(video_path, tmp_path / "loose" / "clip.avi")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    manager = keypoint_controls.layer_manager

    layer = _open_video(viewer, qtbot, video)
    viewer.open(str(_write_config(elsewhere)), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    assert not manager.is_dlc_session_image_layer(layer) and manager.active_dlc_image_layer() is None
