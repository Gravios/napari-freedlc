"""The plugin's own layer additions and removals wait while napari changes the layer list."""

from __future__ import annotations

import numpy as np
from napari.layers import Tracks

from napari_deeplabcut.core.layer_changes import deferred_while_busy, layer_list_busy

from ..workspace_utils import FRAMES, labels_long, make_workspace
from .test_fdlc_panel_e2e import _open


def test_a_change_asked_for_inside_a_layer_list_event_runs_after_it(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    seen = []

    def on_inserted(event):
        seen.append(("busy", layer_list_busy(viewer)))
        put_off = deferred_while_busy(viewer, lambda: seen.append(("ran", len(viewer.layers))))
        seen.append(("put off", put_off))

    viewer.layers.events.inserted.connect(on_inserted)
    viewer.add_points(np.zeros((1, 2)))
    assert seen == [("busy", True), ("put off", True)]
    qtbot.waitUntil(lambda: len(seen) == 3, timeout=1000)
    assert seen[2] == ("ran", 1) and not layer_list_busy(viewer)
    assert not deferred_while_busy(viewer, lambda: seen.append("never"))  # outside events: the caller acts
    qtbot.wait(5)
    assert "never" not in seen


def _delete(viewer, qtbot, name):
    layer = next(ly for ly in viewer.layers if ly.name == name)
    viewer.layers.selection = {layer}
    viewer.window._qt_viewer.layerButtons.deleteButton.click()
    qtbot.wait(5)


def test_with_trails_shown_the_videos_layers_can_be_deleted_and_reloaded(viewer, keypoint_controls, qtbot, tmp_path):
    from skimage.io import imsave

    from ..workspace_utils import FRAME_SHAPE

    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:3]))
    labels = _open(viewer, qtbot, folder)["clip-01 labels"]
    viewer.layers.selection.active = labels
    keypoint_controls._trail_cb.setEnabled(True)
    keypoint_controls._trail_cb.setChecked(True)
    qtbot.waitUntil(lambda: any(isinstance(ly, Tracks) for ly in viewer.layers), timeout=2000)

    imsave(folder / "frames" / "original" / "img0004.png", np.zeros((*FRAME_SHAPE, 3), np.uint8), check_contrast=False)
    assert keypoint_controls._reload_video_frames()  # removes and adds the video's layers, trails following
    qtbot.wait(20)
    names = sorted(ly.name for ly in viewer.layers)
    assert names[:2] == ["clip-01 labels", "images"] and len(viewer.layers[0].metadata["paths"]) == len(FRAMES) + 1

    _delete(viewer, qtbot, "clip-01 labels")
    assert not any(isinstance(ly, Tracks) for ly in viewer.layers)  # the trails went with their labels
    _delete(viewer, qtbot, "images")
    assert not len(viewer.layers)
