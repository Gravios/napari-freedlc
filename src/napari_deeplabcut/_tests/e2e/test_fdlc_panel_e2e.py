"""Keypoint controls' Label frame with fdlc: runs `fdlc propose` on the frame shown (a stand-in here)."""

from __future__ import annotations

import sys
import textwrap

import numpy as np
import pytest
from napari.layers import Points
from qtpy.QtWidgets import QMessageBox

from napari_deeplabcut.config.models import AnnotationKind
from napari_deeplabcut.events import unwrap
from napari_deeplabcut.ui import fdlc_panel

from ..workspace_utils import FRAMES, labels_long, make_workspace

FAKE_FDLC = textwrap.dedent(
    """
    # stands in for `fdlc propose VIDEO --image NAME --project ROOT`
    import sys
    from pathlib import Path

    import pandas as pd

    args = sys.argv[1:]
    assert args[0] == "propose", args
    video, image, root = args[1], args[args.index("--image") + 1], Path(args[args.index("--project") + 1])
    if image == "{fail}":
        print("cannot run the model: no torch")
        sys.exit(2)
    path = root / "sources" / "annotations" / video / "proposals.parquet"
    rows = pd.DataFrame({{"image": image, "individual": "single", "bodypart": ["snout", "paw", "tail"],
                         "x": [5.0, 6.0, 7.0], "y": [8.0, 9.0, 10.0], "likelihood": 0.9}})
    if path.is_file():
        earlier = pd.read_parquet(path)
        rows = pd.concat([earlier[earlier["image"] != image], rows], ignore_index=True)
    rows.to_parquet(path, index=False)
    print(f"{{video}}: model m1 proposed 3 marker(s) on {{image}} -> {{path}}")
    """
)


@pytest.fixture
def fake_fdlc(tmp_path, monkeypatch):
    script = tmp_path / "fake_fdlc.py"
    script.write_text(FAKE_FDLC.format(fail=FRAMES[5]))
    monkeypatch.setattr(fdlc_panel, "fdlc_command", lambda: [sys.executable, str(script)])
    return script


def _open(viewer, qtbot, folder):
    viewer.open(str(folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    return {ly.name: ly for ly in viewer.layers}


def _press(panel, qtbot, viewer, frame):
    viewer.dims.set_current_step(0, frame)
    panel.button.click()
    qtbot.waitUntil(lambda: panel._running is None, timeout=30_000)


def _frames_of(layer):
    return sorted(set(np.asarray(layer.data)[:, 0].astype(int)))


def test_the_button_shows_for_workspace_videos_only(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc):
    panel = keypoint_controls.fdlc_panel
    plain = viewer.add_points(np.zeros((1, 3)), name="plain")
    viewer.layers.selection.active = plain
    assert panel.isHidden()
    layers = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))
    viewer.layers.selection.active = layers["clip-01 labels"]
    assert not panel.isHidden() and panel.button.isEnabled()
    viewer.dims.set_current_step(0, 2)
    assert FRAMES[2] in panel.button.toolTip()


def test_the_frame_on_screen_gets_proposals_and_open_edits_are_kept(
    viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc
):
    panel = keypoint_controls.fdlc_panel
    folder = make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))
    layers = _open(viewer, qtbot, folder)
    viewer.layers.selection.active = layers["clip-01 labels"]

    _press(panel, qtbot, viewer, 2)
    proposals = next(ly for ly in viewer.layers if ly.name == "clip-01 proposals")
    assert proposals.metadata["io"]["kind"] is AnnotationKind.MACHINE
    assert _frames_of(proposals) == [2]
    assert unwrap(viewer.layers.selection.active) is unwrap(proposals)  # the viewer is a napari proxy
    assert "proposed 3 marker(s)" in viewer.status

    moved = proposals.data.copy()  # an edit not saved yet
    moved[:, 1:] += 4.0
    proposals.data = moved
    _press(panel, qtbot, viewer, 3)
    assert len([ly for ly in viewer.layers if ly.name == "clip-01 proposals"]) == 1
    assert _frames_of(proposals) == [2, 3]
    on_2 = np.asarray(proposals.data)[np.asarray(proposals.data)[:, 0] == 2]
    np.testing.assert_allclose(on_2[:, 1:], moved[:, 1:])  # the edit is still there
    labels_of_3 = np.asarray(proposals.features["label"])[np.asarray(proposals.data)[:, 0] == 3]
    assert sorted(labels_of_3) == ["paw", "snout", "tail"]


def test_a_labeled_frame_is_not_sent_to_the_model(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc):
    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))
    viewer.layers.selection.active = layers["clip-01 labels"]
    _press(panel, qtbot, viewer, 0)
    assert "already has labels" in viewer.status
    assert not any(ly.name == "clip-01 proposals" for ly in viewer.layers)


def test_a_failure_is_shown(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]) or QMessageBox.StandardButton.Ok)
    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path))
    viewer.layers.selection.active = layers["clip-01 labels"]
    _press(panel, qtbot, viewer, 5)
    assert shown and "no torch" in shown[0]
    assert panel.button.text() == fdlc_panel.BUTTON_TEXT and panel.button.isEnabled()


def test_the_command_is_fdlc_or_freedlc_in_this_python(monkeypatch):
    monkeypatch.setattr(fdlc_panel.shutil, "which", lambda name: "/opt/env/bin/fdlc")
    assert fdlc_panel.fdlc_command() == ["/opt/env/bin/fdlc"]
    monkeypatch.setattr(fdlc_panel.shutil, "which", lambda name: None)
    monkeypatch.setattr(fdlc_panel.importlib.util, "find_spec", lambda name: object())
    assert fdlc_panel.fdlc_command() == [sys.executable, "-m", "deeplabcut.workspace.cli"]
    monkeypatch.setattr(fdlc_panel.importlib.util, "find_spec", lambda name: None)
    assert fdlc_panel.fdlc_command() is None


def test_shift_l_labels_the_frame_on_screen(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc, input_prefs):
    from napari.utils.key_bindings import coerce_keybinding

    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))
    labels = layers["clip-01 labels"]
    viewer.layers.selection.active = labels
    viewer.dims.set_current_step(0, 4)
    assert "(Shift+L)" in panel.button.toolTip()

    callback = unwrap(labels).keymap[coerce_keybinding("Shift+L")]
    callback(unwrap(labels))
    qtbot.waitUntil(lambda: panel._running is None, timeout=30_000)
    proposals = next(ly for ly in viewer.layers if ly.name == "clip-01 proposals")
    assert _frames_of(proposals) == [4]

    input_prefs.set_bindings({"annotation.label_frame_with_fdlc": ["Ctrl+L"]})  # rebound: the tooltip follows
    assert "(Ctrl+L)" in panel.button.toolTip()
