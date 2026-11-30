"""Keypoint controls open by themselves when a DLC keypoint layer arrives."""

from __future__ import annotations

import numpy as np

from napari_deeplabcut.config import _autostart


def test_a_dlc_points_layer_opens_the_controls_once_per_viewer(make_napari_viewer_proxy, qtbot, monkeypatch):
    viewer = make_napari_viewer_proxy()
    opened = []
    monkeypatch.setattr(_autostart, "_ensure_keypoint_controls_open", opened.append)
    monkeypatch.setattr(_autostart, "_is_dlc_points_layer", lambda layer: layer.name == "dlc")

    _autostart.maybe_install_keypoint_controls_autostart(viewer)
    _autostart.maybe_install_keypoint_controls_autostart(viewer)  # a second proxy call: once only
    viewer.add_points(np.zeros((1, 2)), name="other")
    viewer.add_points(np.zeros((1, 2)), name="dlc")
    qtbot.waitUntil(lambda: len(opened) == 1, timeout=1000)
    qtbot.wait(20)
    assert len(opened) == 1 and opened[0] is _autostart.unwrap(viewer)
