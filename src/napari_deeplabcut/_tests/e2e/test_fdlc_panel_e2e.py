"""Keypoint controls' Label frame with fdlc: runs `fdlc propose` on the frame shown (a stand-in here)."""

from __future__ import annotations

import sys
import textwrap

import numpy as np
import pytest
from napari.layers import Points
from qtpy.QtWidgets import QMessageBox

from napari_deeplabcut.events import unwrap
from napari_deeplabcut.ui import fdlc_panel

from ..workspace_utils import FRAMES, labels_long, make_workspace

FAKE_FDLC = textwrap.dedent(
    """
    # stands in for `fdlc propose VIDEO --image NAME --relabel --pcutoff P --project ROOT`
    import sys
    from pathlib import Path

    import pandas as pd

    args = sys.argv[1:]
    assert args[0] == "propose" and "--relabel" in args, args
    video, image, root = args[1], args[args.index("--image") + 1], Path(args[args.index("--project") + 1])
    if image == "{fail}":
        print("cannot run the model: no torch")
        sys.exit(2)
    path = root / "sources" / "annotations" / video / "proposals.parquet"
    pcutoff = float(args[args.index("--pcutoff") + 1])
    likelihood = 0.4 if image == "{unsure}" else 0.9  # the model is unsure of every marker there
    placed = likelihood >= pcutoff  # as FreeDLC: a marker below the pcutoff keeps no position
    rows = pd.DataFrame({{"image": image, "individual": "single", "bodypart": ["snout", "paw", "tail"],
                         "x": [5.0, 6.0, 7.0] if placed else [float("nan")] * 3,
                         "y": [8.0, 9.0, 10.0] if placed else [float("nan")] * 3, "likelihood": likelihood}})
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
    script.write_text(FAKE_FDLC.format(fail=FRAMES[5], unsure=FRAMES[4]))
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


def _on(layer, frame):
    """The (bodypart, position) of each marker of ``layer`` on ``frame``."""
    data = np.asarray(layer.data)
    rows = np.flatnonzero(data[:, 0] == frame) if len(data) else []
    return {str(layer.features["label"].iloc[i]): tuple(data[i, 1:]) for i in rows}


def test_the_models_markers_go_into_the_labels_layer_as_one_undo_step(
    viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc
):
    from napari_deeplabcut.core.edit_history import history_of

    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))
    labels = unwrap(layers["clip-01 labels"])
    viewer.layers.selection.active = labels
    before = len(labels.data)

    _press(panel, qtbot, viewer, 2)
    assert _on(labels, 2) == {"snout": (8.0, 5.0), "paw": (9.0, 6.0), "tail": (10.0, 7.0)}  # (y, x)
    assert labels.selected_data == set(range(before, before + 3))
    assert unwrap(viewer.layers.selection.active) is labels
    assert not any(ly.name == "clip-01 proposals" for ly in viewer.layers)
    assert "3 marker(s) on" in viewer.status

    qtbot.wait(1)  # the edit closes at the end of the event-loop turn
    assert history_of(labels).undo() and _on(labels, 2) == {}  # one step takes them all back


def test_a_labeled_frames_markers_are_replaced_and_one_undo_brings_them_back(
    viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc
):
    from napari_deeplabcut.core.edit_history import history_of

    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:2])))
    labels = unwrap(layers["clip-01 labels"])
    viewer.layers.selection.active = labels
    mine, other = _on(labels, 0), _on(labels, 1)
    shown = np.asarray(labels.shown).copy()
    hidden = int(np.flatnonzero(np.asarray(labels.data)[:, 0] == 1)[0])  # a marker on the other frame
    shown[hidden] = False
    labels.shown = shown
    qtbot.wait(1)

    _press(panel, qtbot, viewer, 0)
    assert _on(labels, 0) == {"snout": (8.0, 5.0), "paw": (9.0, 6.0), "tail": (10.0, 7.0)}  # the model's
    assert _on(labels, 1) == other  # the other frame as it was
    on_1 = np.flatnonzero(np.asarray(labels.data)[:, 0] == 1)
    assert not np.asarray(labels.shown)[on_1].all()  # and its hidden marker still hidden

    qtbot.wait(1)
    assert history_of(labels).undo()
    assert _on(labels, 0) == mine


def test_when_no_marker_reaches_p_the_frame_is_unchanged_and_a_message_says_so(
    viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc, monkeypatch
):
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long([FRAMES[4]])))
    labels = unwrap(layers["clip-01 labels"])
    viewer.layers.selection.active = labels
    mine = _on(labels, 4)
    _press(panel, qtbot, viewer, 4)  # every marker at 0.4, below the default P 0.6
    assert _on(labels, 4) == mine and "unchanged" in viewer.status
    assert shown and "P ≥ 0.60" in shown[0] and "Lower P" in shown[0]


def test_a_lower_p_places_the_unsure_markers_and_is_kept(
    viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc, fdlc_pcutoff
):
    panel = keypoint_controls.fdlc_panel
    assert panel.pcutoff.value() == 0.6
    layers = _open(viewer, qtbot, make_workspace(tmp_path))
    labels = unwrap(layers["clip-01 labels"])
    viewer.layers.selection.active = labels
    panel.pcutoff.setValue(0.3)
    assert fdlc_pcutoff["pcutoff"] == 0.3  # kept for the next session
    _press(panel, qtbot, viewer, 4)
    assert _on(labels, 4) == {"snout": (8.0, 5.0), "paw": (9.0, 6.0), "tail": (10.0, 7.0)}


def test_an_older_freedlc_is_named(viewer, keypoint_controls, qtbot, tmp_path, monkeypatch):
    old = tmp_path / "old_fdlc.py"
    old.write_text("import sys\nprint('fdlc: error: unrecognized arguments: --relabel')\nsys.exit(2)\n")
    monkeypatch.setattr(fdlc_panel, "fdlc_command", lambda: [sys.executable, str(old)])
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]) or QMessageBox.StandardButton.Ok)
    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path))
    viewer.layers.selection.active = layers["clip-01 labels"]
    _press(panel, qtbot, viewer, 1)
    assert shown and "update FreeDLC" in shown[0]


def test_the_frame_leaves_an_open_proposals_layer(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc):
    panel = keypoint_controls.fdlc_panel
    folder = make_workspace(
        tmp_path, labels=labels_long(FRAMES[:1]), proposals=labels_long(FRAMES[2:4], likelihood=0.8)
    )
    layers = _open(viewer, qtbot, folder)
    proposals = unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 proposals"))
    assert _frames_of(proposals) == [2, 3]
    viewer.layers.selection.active = layers["clip-01 labels"]
    _press(panel, qtbot, viewer, 2)
    assert _frames_of(proposals) == [3]  # frame 2's markers are in the labels now
    assert set(_on(unwrap(layers["clip-01 labels"]), 2)) == {"snout", "paw", "tail"}


def test_with_the_labels_layer_closed_they_go_to_the_proposals_layer(
    viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc
):
    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path, proposals=labels_long(FRAMES[3:4], likelihood=0.8)))
    viewer.layers.remove(layers["clip-01 labels"])
    proposals = layers["clip-01 proposals"]
    viewer.layers.selection.active = proposals
    _press(panel, qtbot, viewer, 2)
    assert _frames_of(proposals) == [2, 3]
    assert "proposed 3 marker(s)" in viewer.status


def test_a_failure_is_shown(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]) or QMessageBox.StandardButton.Ok)
    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path))
    viewer.layers.selection.active = layers["clip-01 labels"]
    _press(panel, qtbot, viewer, 5)
    assert shown and "no torch" in shown[0]
    assert panel.button.text() == fdlc_panel.BUTTON_TEXT and panel.button.isEnabled()


def test_an_fdlc_that_does_not_start_is_named_and_frees_the_button(
    viewer, keypoint_controls, qtbot, tmp_path, monkeypatch
):
    monkeypatch.setattr(fdlc_panel, "fdlc_command", lambda: [str(tmp_path / "no-such-fdlc")])
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]) or QMessageBox.StandardButton.Ok)
    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path))
    viewer.layers.selection.active = layers["clip-01 labels"]
    _press(panel, qtbot, viewer, 1)  # waits until the panel is free again
    assert shown and "did not start" in shown[0]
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
    viewer.dims.set_current_step(0, 3)
    assert "(Shift+L)" in panel.button.toolTip()

    callback = unwrap(labels).keymap[coerce_keybinding("Shift+L")]
    callback(unwrap(labels))
    qtbot.waitUntil(lambda: panel._running is None, timeout=30_000)
    assert set(_on(unwrap(labels), 3)) == {"snout", "paw", "tail"}

    input_prefs.set_bindings({"annotation.label_frame_with_fdlc": ["Ctrl+L"]})  # rebound: the tooltip follows
    assert "(Ctrl+L)" in panel.button.toolTip()
