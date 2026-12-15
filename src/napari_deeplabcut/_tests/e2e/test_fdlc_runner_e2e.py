"""How Label frame with fdlc runs FreeDLC: the version check, the server, progress, Stop, Point size."""

from __future__ import annotations

import json
import sys
import textwrap

from qtpy.QtWidgets import QMessageBox

from napari_deeplabcut.events import unwrap
from napari_deeplabcut.ui import fdlc_panel

from ..workspace_utils import FRAMES, labels_long, make_workspace
from .test_fdlc_panel_e2e import _on, _open, _press

FAKE_SERVER = textwrap.dedent(
    """
    # stands in for a FreeDLC with `fdlc propose --serve` (contract 2): requests on stdin, replies on stdout
    import json, os, sys, time
    from pathlib import Path

    import pandas as pd

    log = Path(os.environ["FAKE_FDLC_LOG"])
    args = sys.argv[1:]
    log.open("a").write(json.dumps(args) + "\\n")
    if args[:2] == ["version", "--json"]:
        features = ["propose-relabel", "propose-images-from", "propose-progress", "propose-serve", "display-dotsize"]
        contract = int(os.environ.get("FAKE_CONTRACT", 2))
        print(json.dumps({"freedlc": "fake", "contract": contract, "features": features}))
        sys.exit(0)
    if args[0] == "display":
        print("[display] dotsize = " + args[args.index("--dotsize") + 1])
        sys.exit(0)
    assert args[:2] == ["propose", "--serve"], args
    root = Path(args[args.index("--project") + 1])
    print(json.dumps({"ready": True, "contract": 2}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        log.open("a").write(json.dumps({"request": request}) + "\\n")
        if request["images"] == ["crash"] or os.environ.get("FAKE_CRASH"):
            print("Traceback: the model ran out of memory", file=sys.stderr, flush=True)
            sys.exit(3)
        if os.environ.get("FAKE_SLOW"):
            time.sleep(30)
        images, rid = request["images"], request["id"]
        print(json.dumps({"id": rid, "progress": [0, len(images)]}), flush=True)
        path = root / "sources" / "annotations" / request["video"] / "proposals.parquet"
        rows = pd.DataFrame([(im, "single", bp, x, y, 0.9) for im in images
                             for bp, x, y in (("snout", 5.0, 8.0), ("paw", 6.0, 9.0), ("tail", 7.0, 10.0))],
                            columns=["image", "individual", "bodypart", "x", "y", "likelihood"])
        if path.is_file():
            earlier = pd.read_parquet(path)
            rows = pd.concat([earlier[~earlier["image"].isin(images)], rows], ignore_index=True)
        rows.to_parquet(path, index=False)
        print(json.dumps({"id": rid, "progress": [len(images), len(images)]}), flush=True)
        print(json.dumps({"id": rid, "ok": True, "placed": 3 * len(images), "target": str(path),
                          "model": request.get("model") or "m1", "frames": images, "labeled": []}), flush=True)
    """
)


def _fake(tmp_path, monkeypatch, **env):
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER)
    log = tmp_path / "fake_server.jsonl"
    monkeypatch.setenv("FAKE_FDLC_LOG", str(log))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(fdlc_panel, "fdlc_command", lambda: [sys.executable, str(script)])
    fdlc_panel._versions.clear()
    return log


def _log(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []


def _boxes(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]) or QMessageBox.StandardButton.Ok)
    return shown


def test_the_server_starts_once_and_keeps_the_model_between_frames(
    viewer, keypoint_controls, qtbot, tmp_path, monkeypatch
):
    log = _fake(tmp_path, monkeypatch)
    panel = keypoint_controls.fdlc_panel
    labels = unwrap(_open(viewer, qtbot, make_workspace(tmp_path))["clip-01 labels"])
    viewer.layers.selection.active = labels
    for frame in (1, 3, 5):
        _press(panel, qtbot, viewer, frame)
        assert set(_on(labels, frame)) == {"snout", "paw", "tail"} and "3 marker(s) on" in viewer.status
    entries = _log(log)
    assert [e for e in entries if e == ["version", "--json"]] == [["version", "--json"]]  # asked once
    assert sum(1 for e in entries if isinstance(e, list) and e[:2] == ["propose", "--serve"]) == 1  # one server
    requests = [e["request"] for e in entries if isinstance(e, dict)]
    assert [r["images"] for r in requests] == [[FRAMES[1]], [FRAMES[3]], [FRAMES[5]]]
    assert all(r["relabel"] and r["pcutoff"] == 0.6 and r["video"] == "clip-01" for r in requests)
    panel.stop_servers()


def test_label_all_shows_its_progress(viewer, keypoint_controls, qtbot, tmp_path, monkeypatch):
    _fake(tmp_path, monkeypatch)
    panel = keypoint_controls.fdlc_panel
    labels = unwrap(_open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))["clip-01 labels"])
    viewer.layers.selection.active = labels
    texts = []
    panel.all_button.setText = lambda text, original=panel.all_button.setText: texts.append(text) or original(text)
    panel.all_button.click()
    qtbot.waitUntil(lambda: panel._running is None, timeout=30_000)
    assert f"Labeling {len(FRAMES) - 1}/{len(FRAMES) - 1} frames…" in texts
    assert all(set(_on(labels, i)) == {"snout", "paw", "tail"} for i in range(1, len(FRAMES)))
    panel.stop_servers()


def test_a_run_can_be_stopped(viewer, keypoint_controls, qtbot, tmp_path, monkeypatch):
    _fake(tmp_path, monkeypatch, FAKE_SLOW="1")
    panel = keypoint_controls.fdlc_panel
    labels = unwrap(_open(viewer, qtbot, make_workspace(tmp_path))["clip-01 labels"])
    viewer.layers.selection.active = labels
    viewer.dims.set_current_step(0, 2)
    panel.button.click()
    qtbot.waitUntil(lambda: panel._server is not None, timeout=10_000)
    assert panel.stop_button.isVisible() or not panel.isVisible()
    panel.stop_button.click()
    assert panel._running is None and panel.button.isEnabled() and "stopped labeling" in viewer.status
    assert panel.stop_button.isHidden() and not len(labels.data)


def test_a_freedlc_keeping_an_older_contract_is_refused(viewer, keypoint_controls, qtbot, tmp_path, monkeypatch):
    log = _fake(tmp_path, monkeypatch, FAKE_CONTRACT="1")
    shown = _boxes(monkeypatch)
    panel = keypoint_controls.fdlc_panel
    viewer.layers.selection.active = _open(viewer, qtbot, make_workspace(tmp_path))["clip-01 labels"]
    _press(panel, qtbot, viewer, 1)
    assert shown and "contract 1" in shown[0] and "update FreeDLC" in shown[0]
    assert not any(isinstance(e, list) and e[0] == "propose" for e in _log(log))  # never run
    assert panel.button.isEnabled()


def test_a_server_that_dies_says_why_and_the_next_run_starts_another(
    viewer, keypoint_controls, qtbot, tmp_path, monkeypatch
):
    log = _fake(tmp_path, monkeypatch, FAKE_CRASH="1")
    shown = _boxes(monkeypatch)
    panel = keypoint_controls.fdlc_panel
    labels = unwrap(_open(viewer, qtbot, make_workspace(tmp_path))["clip-01 labels"])
    viewer.layers.selection.active = labels
    _press(panel, qtbot, viewer, 1)
    assert shown and "stopped (exit 3)" in shown[0] and "out of memory" in shown[0]
    monkeypatch.delenv("FAKE_CRASH")
    _press(panel, qtbot, viewer, 1)
    assert set(_on(labels, 1)) == {"snout", "paw", "tail"}
    assert sum(1 for e in _log(log) if isinstance(e, list) and e[:2] == ["propose", "--serve"]) == 2
    panel.stop_servers()


def test_the_point_size_is_kept_through_fdlc_display(viewer, keypoint_controls, qtbot, tmp_path, monkeypatch):
    log = _fake(tmp_path, monkeypatch)
    folder = make_workspace(tmp_path)
    viewer.layers.selection.active = _open(viewer, qtbot, folder)["clip-01 labels"]
    keypoint_controls._commit_active_points_size_to_config(11)
    qtbot.waitUntil(lambda: "kept in" in str(viewer.status), timeout=10_000)
    root = str(folder.parent.parent.parent)
    assert ["display", "--dotsize", "11", "--project", root] in _log(log)
