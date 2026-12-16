"""The status panel counts a plain video's frames for a keypoint layer drawn over it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("qtbot")


def test_progress_over_a_plain_video_counts_its_frames(viewer, keypoint_controls, video_path, qtbot):
    config = Path(video_path).parent / "config.yaml"
    config.write_text(
        "scorer: me\nbodyparts: [nose, tail]\ndotsize: 6\npcutoff: 0.6\ncolormap: viridis\nmultianimalproject: false\n"
    )
    viewer.open(video_path, plugin="napari-deeplabcut")
    n_frames = viewer.layers[-1].data.shape[0]
    viewer.open(str(config), plugin="napari-deeplabcut")
    points = viewer.layers[-1]
    points.add(np.array([[1, 10.0, 10.0]]))
    viewer.layers.selection.active = points
    qtbot.wait(50)

    keypoint_controls.layer_status.refresh()
    shown = keypoint_controls.layer_status.panel._progress_value.text()
    expected = 100.0 / (n_frames * 2)  # one marker of two bodyparts over every frame
    assert shown.startswith(f"{expected:.1f}%"), shown
