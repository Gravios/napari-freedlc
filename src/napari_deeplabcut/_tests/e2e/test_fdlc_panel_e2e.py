"""Keypoint controls' Label frame with fdlc: runs `fdlc propose` on the frame shown (a stand-in here)."""

from __future__ import annotations

import sys
import textwrap

import numpy as np
import pytest
from napari.layers import Points
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QMessageBox

from napari_deeplabcut.events import unwrap
from napari_deeplabcut.ui import fdlc_panel

from ..workspace_utils import FRAMES, labels_long, make_workspace

FAKE_FDLC = textwrap.dedent(
    """
    # stands in for `fdlc propose VIDEO --image NAME... --relabel --pcutoff P [--model-id M] --project ROOT`
    import json
    import sys
    from pathlib import Path

    import pandas as pd

    args = sys.argv[1:]
    if args[:2] == ["version", "--json"]:  # a FreeDLC keeping contract 2, without propose --serve
        features = ["propose-relabel", "propose-images-from", "propose-progress", "display-dotsize"]
        print(json.dumps({{"freedlc": "fake", "contract": 2, "features": features}}))
        sys.exit(0)
    if args[0] == "display":
        root = Path(args[args.index("--project") + 1])
        (root / "fake_fdlc_calls.jsonl").open("a").write(json.dumps(args) + "\\n")
        print("[display] dotsize = " + args[args.index("--dotsize") + 1])
        sys.exit(0)
    assert args[0] == "propose" and "--relabel" in args, args
    video, root = args[1], Path(args[args.index("--project") + 1])
    images = [args[i + 1] for i, arg in enumerate(args) if arg == "--image"]
    if "--images-from" in args:  # from standard input; logged as if given with --image
        images += [line.strip() for line in sys.stdin if line.strip()]
        args = [a for i, a in enumerate(args) if a != "--images-from" and args[i - 1] != "--images-from"]
        args += [part for image in images for part in ("--image", image)]
    (root / "fake_fdlc_calls.jsonl").open("a").write(json.dumps(args) + "\\n")
    print(f"progress 0/{{len(images)}}", flush=True)
    if "{fail}" in images:
        print("cannot run the model: no torch")
        sys.exit(2)
    path = root / "sources" / "annotations" / video / "proposals.parquet"
    pcutoff = float(args[args.index("--pcutoff") + 1])
    parts = []
    for image in images:
        # the model is unsure of every marker on one frame, and of the tail on another
        likely = [0.4] * 3 if image == "{unsure}" else [0.9, 0.9, 0.5] if image == "{mixed}" else [0.9] * 3
        placed = [p >= pcutoff for p in likely]  # as FreeDLC: a marker below the pcutoff keeps no position
        parts.append(pd.DataFrame({{
            "image": image, "individual": "single", "bodypart": ["snout", "paw", "tail"],
            "x": [x if ok else float("nan") for x, ok in zip([5.0, 6.0, 7.0], placed)],
            "y": [y if ok else float("nan") for y, ok in zip([8.0, 9.0, 10.0], placed)],
            "likelihood": likely}}))
    rows = pd.concat(parts, ignore_index=True)
    if path.is_file():
        earlier = pd.read_parquet(path)
        rows = pd.concat([earlier[~earlier["image"].isin(images)], rows], ignore_index=True)
    rows.to_parquet(path, index=False)
    print(f"progress {{len(images)}}/{{len(images)}}", flush=True)
    placed = int(rows[rows["image"].isin(images)]["x"].notna().sum())
    print(f"{{video}}: model m1 proposed {{placed}} marker(s) on {{', '.join(images)}} -> {{path}}")
    """
)


def _calls(folder):
    """The argument lists the stand-in fdlc was run with."""
    import json

    path = folder.parent.parent.parent / "fake_fdlc_calls.jsonl"  # <root>/sources/annotations/<video>
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


@pytest.fixture
def fake_fdlc(tmp_path, monkeypatch):
    script = tmp_path / "fake_fdlc.py"
    script.write_text(FAKE_FDLC.format(fail=FRAMES[5], unsure=FRAMES[4], mixed=FRAMES[1]))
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


def test_markers_placed_below_the_sure_level_are_rings_until_moved(
    viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc
):
    from napari_deeplabcut.core.unsure_markers import UNSURE_SYMBOL, unsure_keys

    from .test_mouse_scheme_e2e import RIGHT, _mouse

    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path))
    labels = unwrap(layers["clip-01 labels"])
    viewer.layers.selection.active = labels
    panel.pcutoff.setValue(0.3)
    _press(panel, qtbot, viewer, 1)  # snout and paw at 0.9, the tail at 0.5

    def symbols():
        names = list(labels.features["label"].astype(str))
        return {name: str(sym) for name, sym in zip(names, np.asarray(labels.symbol).astype(str), strict=True)}

    assert unsure_keys(labels) == {(1, "tail", "")}
    assert symbols()["tail"] == UNSURE_SYMBOL and symbols()["snout"] != UNSURE_SYMBOL
    tail = next(i for i, name in enumerate(labels.features["label"]) if name == "tail")
    _mouse(labels, RIGHT, labels.data[tail], labels.data[tail] + (0, 3.0, 3.0))  # checked and moved
    qtbot.wait(1)
    assert not unsure_keys(labels) and UNSURE_SYMBOL not in symbols().values()


def test_on_a_frame_of_a_video_with_no_labels_yet_the_markers_are_drawn_in_their_colors(
    viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc
):
    # An empty labels layer opens in napari's direct color mode; the model's markers were
    # added transparent there: selectable, but not drawn.
    panel = keypoint_controls.fdlc_panel
    labels = unwrap(_open(viewer, qtbot, make_workspace(tmp_path))["clip-01 labels"])
    viewer.layers.selection.active = labels
    assert not len(labels.data)
    panel.pcutoff.setValue(0.1)
    _press(panel, qtbot, viewer, 4)  # every marker unsure: rings
    _press(panel, qtbot, viewer, 2)
    faces = np.asarray(labels.face_color)
    assert len(faces) == 6 and (faces[:, 3] == 1.0).all()
    from napari.utils.colormaps.standardize_color import transform_color

    cycle = labels.metadata["face_color_cycles"]["label"]
    for name, face in zip(labels.features["label"], faces, strict=True):
        assert np.allclose(face, transform_color(cycle[name])[0])


def test_the_only_labeled_frame_is_relabeled_and_undone(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc):
    # Emptying a cycle-colored layer's features made napari fail (KeyError: nan) inside the
    # button's slot: the button flashed and nothing happened.
    from napari_deeplabcut.core.edit_history import history_of

    panel = keypoint_controls.fdlc_panel
    labels = unwrap(_open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))["clip-01 labels"])
    viewer.layers.selection.active = labels
    before = _on(labels, 0)
    assert before and _frames_of(labels) == [0]
    _press(panel, qtbot, viewer, 0)
    assert _on(labels, 0) == {"snout": (8.0, 5.0), "paw": (9.0, 6.0), "tail": (10.0, 7.0)}
    assert "3 marker(s) on" in viewer.status
    qtbot.wait(1)
    assert history_of(labels).undo() and _on(labels, 0) == before


def test_an_open_proposals_layer_can_lose_its_last_frame(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc):
    from napari_deeplabcut.ui.fdlc_panel import show_frame_proposals

    panel = keypoint_controls.fdlc_panel
    folder = make_workspace(tmp_path)
    labels = unwrap(_open(viewer, qtbot, folder)["clip-01 labels"])
    viewer.layers.selection.active = labels
    _press(panel, qtbot, viewer, 2)  # proposals.parquet now holds frame 2
    proposals = show_frame_proposals(viewer, panel.target()[0], [FRAMES[2]])
    assert proposals is not None and _frames_of(proposals) == [2]
    viewer.layers.selection.active = labels
    _press(panel, qtbot, viewer, 2)  # its markers go into the labels; the proposals layer is left empty
    assert not len(proposals.data) and _frames_of(labels) == [2]
    assert "3 marker(s) on" in viewer.status


def test_the_point_size_slider_stops_at_32(keypoint_controls):
    from napari_deeplabcut.ui.layer_stats import MAX_POINT_SIZE

    slider = keypoint_controls.layer_status.panel._size_slider
    assert MAX_POINT_SIZE == 32 and slider.maximum() == 32
    keypoint_controls.layer_status.panel.set_point_size(80)
    assert slider.value() == 32


def test_rings_stay_when_another_frame_is_labeled_or_markers_are_selected(
    viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc
):
    from napari_deeplabcut.core.unsure_markers import UNSURE_SYMBOL, unsure_keys

    panel = keypoint_controls.fdlc_panel
    labels = unwrap(_open(viewer, qtbot, make_workspace(tmp_path))["clip-01 labels"])
    viewer.layers.selection.active = labels
    panel.pcutoff.setValue(0.3)
    _press(panel, qtbot, viewer, 4)  # all three unsure
    _press(panel, qtbot, viewer, 2)  # all three sure; selecting them set the current symbol
    assert unsure_keys(labels) == {(4, "snout", ""), (4, "paw", ""), (4, "tail", "")}
    labels.selected_data = {0}
    labels.selected_data = {3}
    assert len(unsure_keys(labels)) == 3
    symbols = np.asarray(labels.symbol).astype(str)
    frames = np.asarray(labels.data)[:, 0]
    assert (symbols[frames == 4] == UNSURE_SYMBOL).all() and (symbols[frames == 2] != UNSURE_SYMBOL).all()


def test_selecting_a_ring_turns_no_other_marker_into_a_ring(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc):
    """Selecting a ring sets napari's current symbol to "ring"; other and new markers keep the layer's."""
    from napari_deeplabcut.core.unsure_markers import UNSURE_SYMBOL, unsure_keys

    panel = keypoint_controls.fdlc_panel
    labels = unwrap(_open(viewer, qtbot, make_workspace(tmp_path))["clip-01 labels"])
    viewer.layers.selection.active = labels
    panel.pcutoff.setValue(0.3)
    _press(panel, qtbot, viewer, 4)  # three rings
    _press(panel, qtbot, viewer, 2)  # three discs
    frames = np.asarray(labels.data)[:, 0]
    ring = int(np.flatnonzero(frames == 4)[0])
    labels.selected_data = {ring}
    assert str(labels.current_symbol) == UNSURE_SYMBOL  # napari shows the selection's symbol

    moved = np.asarray(labels.data).copy()  # an edit elsewhere, with the ring still selected
    disc = int(np.flatnonzero(frames == 2)[0])
    moved[disc, -1] += 3.0
    labels.data = moved
    labels.selected_data = set()
    labels.add([[3, 10.0, 10.0]])  # a marker added after selecting a ring
    symbols = np.asarray(labels.symbol).astype(str)
    frames = np.asarray(labels.data)[:, 0]
    assert (symbols[frames == 4] == UNSURE_SYMBOL).all()
    assert (symbols[frames != 4] == "disc").all(), symbols
    assert len(unsure_keys(labels)) == 3


def test_the_model_can_be_chosen(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc):
    folder = make_workspace(tmp_path)
    models = folder.parent.parent.parent / "models"
    for model_id, error in (("20261001-100000-aaaaaa", 4.5), ("20261101-100000-bbbbbb", 2.25)):
        (models / model_id).mkdir(parents=True)
        (models / model_id / "model.toml").write_text(
            f'model_id = "{model_id}"\narchitecture = "resnet_50"\nframes = "processed"\n'
            f"[metrics]\nmean_error = {error}\n"
        )
    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, folder)
    viewer.layers.selection.active = layers["clip-01 labels"]
    items = [panel.model.itemText(i) for i in range(panel.model.count())]
    assert items == ["latest model", "20261101-100000-bbbbbb", "20261001-100000-aaaaaa"]  # newest first
    assert "mean error 2.25 px" in panel.model.itemData(1, Qt.ItemDataRole.ToolTipRole)

    _press(panel, qtbot, viewer, 2)
    assert "--model-id" not in _calls(folder)[-1]  # the latest
    panel.model.setCurrentIndex(2)
    _press(panel, qtbot, viewer, 3)
    call = _calls(folder)[-1]
    assert call[call.index("--model-id") + 1] == "20261001-100000-aaaaaa"
    viewer.dims.set_current_step(0, 4)  # a refresh keeps the choice
    assert panel.selected_model() == "20261001-100000-aaaaaa"


def test_all_unlabeled_frames_are_labeled_in_one_run_and_one_undo(
    viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc
):
    from napari_deeplabcut.core.edit_history import history_of

    panel = keypoint_controls.fdlc_panel
    folder = make_workspace(tmp_path, labels=labels_long([FRAMES[0], FRAMES[2], FRAMES[5]]))  # 5: fdlc fails there
    layers = _open(viewer, qtbot, folder)
    labels = unwrap(layers["clip-01 labels"])
    viewer.layers.selection.active = labels
    mine = {f: _on(labels, f) for f in (0, 2, 5)}
    unlabeled = [name for i, name in enumerate(FRAMES) if i not in (0, 2, 5)]
    assert panel.unlabeled_frames(panel.target()[0]) == unlabeled and panel.all_button.isEnabled()

    panel.all_button.click()
    qtbot.waitUntil(lambda: panel._running is None, timeout=30_000)
    call = _calls(folder)[-1]
    assert [call[i + 1] for i, a in enumerate(call) if a == "--image"] == unlabeled  # one run
    for i in range(len(FRAMES)):
        if FRAMES[i] in unlabeled and FRAMES[i] != FRAMES[4]:  # 4: nothing reaches the default P
            assert set(_on(labels, i)) == {"snout", "paw"} | ({"tail"} if i != 1 else set()), i
    assert _on(labels, 4) == {} and {f: _on(labels, f) for f in (0, 2, 5)} == mine
    assert "marker(s) on" in viewer.status

    qtbot.wait(1)
    assert history_of(labels).undo()  # one step takes them all back
    assert all(_on(labels, i) == {} for i in range(len(FRAMES)) if FRAMES[i] in unlabeled)


def test_the_command_is_freedlc_in_this_python_first_then_fdlc(monkeypatch, tmp_path):
    from types import SimpleNamespace

    package = tmp_path / "deeplabcut"
    (package / "workspace").mkdir(parents=True)
    (package / "workspace" / "cli.py").write_text("")
    monkeypatch.setattr(fdlc_panel.shutil, "which", lambda name: "/opt/other-env/bin/fdlc")
    freedlc = SimpleNamespace(submodule_search_locations=[str(package)])
    monkeypatch.setattr(fdlc_panel.importlib.util, "find_spec", lambda name: freedlc)
    assert fdlc_panel.fdlc_command() == [sys.executable, "-m", "deeplabcut.workspace.cli"]  # not another env's
    upstream = SimpleNamespace(submodule_search_locations=[str(tmp_path / "upstream")])  # DeepLabCut, no workspace
    monkeypatch.setattr(fdlc_panel.importlib.util, "find_spec", lambda name: upstream)
    assert fdlc_panel.fdlc_command() == ["/opt/other-env/bin/fdlc"]
    monkeypatch.setattr(fdlc_panel.importlib.util, "find_spec", lambda name: None)
    assert fdlc_panel.fdlc_command() == ["/opt/other-env/bin/fdlc"]
    monkeypatch.setattr(fdlc_panel.shutil, "which", lambda name: None)
    assert fdlc_panel.fdlc_command() is None


def test_l_labels_the_frame_on_screen(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc, input_prefs):
    from napari.utils.key_bindings import coerce_keybinding

    panel = keypoint_controls.fdlc_panel
    layers = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))
    labels = layers["clip-01 labels"]
    viewer.layers.selection.active = labels
    viewer.dims.set_current_step(0, 3)
    assert "(L)" in panel.button.toolTip()

    callback = unwrap(labels).keymap[coerce_keybinding("L")]
    callback(unwrap(labels))
    qtbot.waitUntil(lambda: panel._running is None, timeout=30_000)
    assert set(_on(unwrap(labels), 3)) == {"snout", "paw", "tail"}

    input_prefs.set_bindings({"annotation.label_frame_with_fdlc": ["Ctrl+L"]})  # rebound: the tooltip follows
    assert "(Ctrl+L)" in panel.button.toolTip()


def test_shift_l_labels_every_unlabeled_frame(viewer, keypoint_controls, qtbot, tmp_path, fake_fdlc):
    from napari.utils.key_bindings import coerce_keybinding

    panel = keypoint_controls.fdlc_panel
    folder = make_workspace(tmp_path, labels=labels_long([FRAMES[0], FRAMES[5]]))  # 5: the stand-in fails on it
    labels = _open(viewer, qtbot, folder)["clip-01 labels"]
    viewer.layers.selection.active = labels
    assert "(Shift+L)" in panel.all_button.toolTip()

    callback = unwrap(labels).keymap[coerce_keybinding("Shift+L")]
    callback(unwrap(labels))
    qtbot.waitUntil(lambda: panel._running is None, timeout=30_000)
    call = _calls(folder)[-1]
    assert [call[i + 1] for i, a in enumerate(call) if a == "--image"] == FRAMES[1:5]  # one run, every unlabeled frame
    assert set(_on(unwrap(labels), 2)) == {"snout", "paw", "tail"}
