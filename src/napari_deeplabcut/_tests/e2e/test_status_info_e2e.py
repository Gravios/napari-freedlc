"""The status bar names the layer, the keypoint to place and the frame (ui/status_info.py)."""

from __future__ import annotations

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
