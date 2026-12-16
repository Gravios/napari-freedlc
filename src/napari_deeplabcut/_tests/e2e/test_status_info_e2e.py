"""The status bar names the layer, the keypoint to place and the frame (ui/status_info.py)."""

from __future__ import annotations

import numpy as np
from napari.layers import Points

from napari_deeplabcut.core.workspace_config import DEFAULT_DOTSIZE
from napari_deeplabcut.events import unwrap

from ..workspace_utils import FRAMES, labels_long, make_workspace


def _open(viewer, qtbot, folder):
    viewer.open(str(folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    labels = unwrap(next(ly for ly in viewer.layers if ly.name.endswith(" labels")))
    viewer.layers.selection.active = labels
    return labels


def test_the_status_bar_names_layer_keypoint_and_frame(viewer, keypoint_controls, qtbot, tmp_path):
    labels = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))
    info = keypoint_controls.status_info
    viewer.dims.set_current_step(0, 2)
    qtbot.waitUntil(lambda: "frame 3/" in info.text(), timeout=2_000)
    text = info.text()
    assert labels.name in text and "next:" in text and FRAMES[2] in text

    store = keypoint_controls.get_layer_store(labels)
    store.next_keypoint()
    qtbot.waitUntil(lambda: f"{store.current_keypoint.label}" in info.text().split("next:")[1], timeout=2_000)

    image = next(ly for ly in viewer.layers if not isinstance(ly, Points))
    viewer.layers.selection.active = image
    qtbot.waitUntil(lambda: "next:" not in info.text() and image.name in info.text(), timeout=2_000)


def test_keypoint_layers_show_the_mouse_scheme_as_help_with_disc_markers(viewer, keypoint_controls, qtbot, tmp_path):
    labels = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))
    qtbot.waitUntil(lambda: "Alt + Left button: add" in labels.help, timeout=2_000)
    assert "for transform" not in labels.help
    assert str(labels.current_symbol) == "disc" and labels.current_size == DEFAULT_DOTSIZE == 12


def test_added_markers_take_the_layers_marker_size(viewer, keypoint_controls, qtbot, tmp_path):
    from napari_deeplabcut.core.layers import get_uniform_point_size, set_uniform_point_size

    labels = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))
    with labels.events.current_size.blocker():
        labels.current_size = 30  # as napari leaves it after selecting a marker of another size
    labels.add([[2, 10.0, 10.0]])
    assert float(np.asarray(labels.size)[-1]) == 12

    set_uniform_point_size(labels, 6)  # the Point size slider: markers added later follow it
    labels.add([[3, 12.0, 12.0]])
    assert set(np.asarray(labels.size, dtype=float)) == {6.0}

    labels.current_size = 20  # chosen in napari's layer controls: every marker, and later ones
    labels.add([[4, 14.0, 14.0]])
    assert set(np.asarray(labels.size, dtype=float)) == {20.0} and get_uniform_point_size(labels) == 20


def test_an_empty_layer_reports_the_size_its_markers_will_take(viewer, keypoint_controls, qtbot, tmp_path):
    from napari_deeplabcut.core.layers import get_uniform_point_size

    labels = _open(viewer, qtbot, make_workspace(tmp_path))
    assert len(labels.data) == 0 or get_uniform_point_size(labels) == 12
    empty = labels.__class__(ndim=3, metadata={"dotsize": 9.0})
    assert get_uniform_point_size(empty) == 9
    assert get_uniform_point_size(labels.__class__(ndim=3)) == 12
