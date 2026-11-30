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


def test_only_points_layers_with_a_dlc_header_qualify(viewer, points):
    assert _autostart._is_dlc_points_layer(points)
    assert not _autostart._is_dlc_points_layer(viewer.add_points(np.zeros((1, 2)), name="plain"))
    assert not _autostart._is_dlc_points_layer(viewer.add_image(np.zeros((4, 4))))


def test_opening_follows_the_setting_and_the_existing_dock(monkeypatch):
    added = []

    class Window:
        def add_plugin_dock_widget(self, plugin, name):
            added.append((plugin, name))

    viewer = type("Viewer", (), {"window": Window()})()
    existing = {"controls": None}
    monkeypatch.setattr(_autostart, "get_existing_keypoint_controls", lambda v: existing["controls"])

    monkeypatch.setattr(_autostart, "get_auto_open_keypoint_controls", lambda: False)
    _autostart._ensure_keypoint_controls_open(viewer)
    assert added == []

    monkeypatch.setattr(_autostart, "get_auto_open_keypoint_controls", lambda: True)
    _autostart._ensure_keypoint_controls_open(viewer)
    assert added == [("napari-deeplabcut", "Keypoint controls")]

    existing["controls"] = object()  # already docked
    _autostart._ensure_keypoint_controls_open(viewer)
    assert len(added) == 1


def test_a_failure_to_open_is_reported(monkeypatch):
    infos = []

    class Window:
        def add_plugin_dock_widget(self, plugin, name):
            raise RuntimeError("no such widget")

    monkeypatch.setattr(_autostart, "get_existing_keypoint_controls", lambda v: None)
    monkeypatch.setattr(_autostart, "get_auto_open_keypoint_controls", lambda: True)
    monkeypatch.setattr(_autostart.napari.utils.notifications, "show_info", infos.append)
    _autostart._ensure_keypoint_controls_open(type("Viewer", (), {"window": Window()})())
    assert infos and "open manually" in infos[0]


def test_a_late_install_opens_for_a_layer_already_there(make_napari_viewer_proxy, qtbot, monkeypatch):
    viewer = make_napari_viewer_proxy()
    viewer.add_points(np.zeros((1, 2)), name="dlc")
    opened = []
    monkeypatch.setattr(_autostart, "_ensure_keypoint_controls_open", opened.append)
    monkeypatch.setattr(_autostart, "_is_dlc_points_layer", lambda layer: layer.name == "dlc")
    _autostart.maybe_install_keypoint_controls_autostart(viewer)
    qtbot.waitUntil(lambda: len(opened) == 1, timeout=1000)
