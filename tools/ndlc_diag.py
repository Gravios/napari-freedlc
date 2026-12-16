"""Run napari-freedlc as `fdlc annotate` does, and record what happens to its layers.

    python tools/ndlc_diag.py <project>/sources/annotations/<video_id>   [--log ndlc_diag.log]

Run it with the Python napari runs in. It opens the video's annotation folder in
napari with the Keypoint controls, then records, to the log file (default:
ndlc_diag.log in the current folder):

* the installed versions: napari, Qt, napari-freedlc and where it is imported from,
  and whether its code has the fixes of the ndlc-0001..0014 patches;
* the annotation contract napari-freedlc keeps, which FreeDLC it would run, and that
  FreeDLC's ``fdlc version --json`` answer;
* the video folder's lock (``.napari.lock``) before opening, once open, and at the end;
* every layer inserted, removed or moved, the active layer and the frame shown;
* every error: Python exceptions (also the ones napari only logs), napari
  notifications, warnings of napari_deeplabcut, and message boxes;
* each Label frame with fdlc: the request, progress, the reply of FreeDLC's server
  (or the one-shot command's output), and the markers per frame in each points layer
  afterwards; Stop; Point size kept with ``fdlc display``;
* what a save kept from labels.parquet changed on disk meanwhile;
* every mouse press and release (the widget, whether it is enabled, the widget
  holding the mouse grab), the Label and trash buttons' presses and clicks, and each
  time the event loop stops answering for more than 150 ms, with where it is stuck;
* the full layer structure on opening, after each Label frame, every time you press
  F12 in the viewer, and when the window closes.

Use napari as usual -- label a few frames, try to delete layers -- close the window,
and send the log file.
"""

# ruff: noqa: E402, E501 -- a script: it sets up logging before importing napari
from __future__ import annotations

import argparse
import datetime as dt
import faulthandler
import importlib
import logging
import os
import platform
import sys
import traceback
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("folder", type=Path, help="a video's annotation folder: <project>/sources/annotations/<video_id>")
parser.add_argument("--log", type=Path, default=Path("ndlc_diag.log"))
parser.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)  # drives the viewer by itself
args = parser.parse_args()

log_file = open(args.log, "w", encoding="utf-8", buffering=1)  # noqa: SIM115 -- open for the session
faulthandler.enable(log_file)


def out(*parts) -> None:
    text = " ".join(str(p) for p in parts)
    stamp = dt.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    log_file.write(f"{stamp} {text}\n")
    print(text, flush=True)


# --------------------------------------------------------------------------- errors
def excepthook(kind, value, tb) -> None:
    out("EXCEPTION (uncaught)\n" + "".join(traceback.format_exception(kind, value, tb)))


sys.excepthook = excepthook


class ToLog(logging.Handler):
    def emit(self, record) -> None:
        text = self.format(record)
        if record.exc_info:
            text += "\n" + "".join(traceback.format_exception(*record.exc_info))
        out(f"LOG {record.levelname} {record.name}: {text}")


handler = ToLog(level=logging.WARNING)
handler.setFormatter(logging.Formatter("%(message)s"))
for name in ("napari_deeplabcut", "napari", "vispy", ""):
    logging.getLogger(name).addHandler(handler)
fdlc_info = logging.getLogger("napari_deeplabcut.ui.fdlc_panel")
fdlc_info.setLevel(logging.INFO)
info = ToLog(level=logging.INFO)
info.setFormatter(logging.Formatter("%(message)s"))
fdlc_info.addHandler(info)

# --------------------------------------------------------------------------- versions
import napari
import numpy as np
import qtpy
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import QApplication, QMessageBox

import napari_deeplabcut

out("=" * 70)
out("python", sys.version.split()[0], platform.platform())
out("napari", napari.__version__, "| Qt", qtpy.API_NAME, qtpy.QT_VERSION, "| numpy", np.__version__)
out("napari_deeplabcut from", Path(napari_deeplabcut.__file__).parent)
try:
    from importlib.metadata import distribution

    dist = distribution("napari-deeplabcut")
    direct = dist.read_text("direct_url.json") or ""
    out(
        "napari-deeplabcut",
        dist.version,
        "| installed",
        "editable" if '"editable": true' in direct else "as a copy",
        direct,
    )
except Exception as err:  # noqa: BLE001
    out("napari-deeplabcut distribution not found:", err)


def has(module: str, attribute: str) -> bool:
    try:
        return hasattr(importlib.import_module(module), attribute)
    except Exception:  # noqa: BLE001
        return False


def takes(module: str, function: str, parameter: str) -> bool:
    import inspect

    try:
        return parameter in inspect.signature(getattr(importlib.import_module(module), function)).parameters
    except Exception:  # noqa: BLE001
        return False


out("fixes in the running code:")
out("  ndlc-0001 recolor_by_bodypart:", has("napari_deeplabcut.core.layers", "recolor_by_bodypart"))
out("  ndlc-0002 set_features:", has("napari_deeplabcut.core.layers", "set_features"))
try:
    from napari_deeplabcut.ui.skeleton_overlay import SkeletonOverlay

    out("  ndlc-0003 deferred skeleton:", hasattr(SkeletonOverlay, "_apply_scheduled"))
except Exception as err:  # noqa: BLE001
    out("  ndlc-0003 skeleton overlay:", err)
out(
    "  ndlc-0004 reports_errors, set_markers:",
    has("napari_deeplabcut.ui.errors", "reports_errors"),
    has("napari_deeplabcut.core.layers", "set_markers"),
)
out("  ndlc-0005 video sessions:", has("napari_deeplabcut.core.video_sessions", "VideoSessions"))
out("  ndlc-0006 deferred layer changes:", has("napari_deeplabcut.core.layer_changes", "deferred_while_busy"))
out(
    "  ndlc-0007 contract, locks, safe save:",
    has("napari_deeplabcut.core.workspace_contract", "AnnotatorLock"),
    has("napari_deeplabcut.core.workspace_annotations", "three_way_merge"),
)
out(
    "  ndlc-0008 all frames in the keypoint layers:",
    takes("napari_deeplabcut.core.workspace_annotations", "long_to_wide", "images"),
)
out(
    "  ndlc-0009 FreeDLC server, progress, Stop:",
    has("napari_deeplabcut.ui.fdlc_panel", "_FdlcServer"),
    has("napari_deeplabcut.ui.fdlc_panel", "with_freedlc"),
)
out(
    "  ndlc-0010 buttons work on a normal press:",
    has("napari_deeplabcut.napari_compat.window", "_RELEASE_POLL_MS"),
)
out(
    "  ndlc-0011 save check and later saves keep FreeDLC's markers; another napari said:",
    has("napari_deeplabcut.core.workspace_annotations", "written_of"),
    has("napari_deeplabcut.core.video_sessions", "_warn_other_annotator"),
)
out("  ndlc-0012 module layers:", has("napari_deeplabcut.ui.layer_input", "install_layer_input"))
out(
    "  ndlc-0013 workspace labels saved straight to parquet:",
    has("napari_deeplabcut.core.workspace_save", "save_labels_layer"),
)
out(
    "  ndlc-0014 no h5 (workspace and config.yaml only):",
    not has("napari_deeplabcut.core.io", "write_hdf"),
    has("napari_deeplabcut.core.workspace_save", "accept_proposals_layer"),
)
try:
    from napari_deeplabcut.utils.display import forwarded_display

    forwarded = forwarded_display()
    out("display:", f"SSH X forwarding ({forwarded}): expect lag" if forwarded else "not forwarded over SSH")
except Exception as err:  # noqa: BLE001
    out("display check: none in this napari-freedlc (older than ndlc-0032):", err)
try:
    from napari_deeplabcut.core import workspace_contract as contract

    out("annotation contract kept:", contract.CONTRACT_VERSION)
except Exception as err:  # noqa: BLE001
    contract = None
    out("annotation contract: none in this napari-freedlc (older than ndlc-0007):", err)
try:
    from deeplabcut.workspace import __file__ as ws_file

    out("FreeDLC workspace from", Path(ws_file).parent)
except Exception as err:  # noqa: BLE001
    out("FreeDLC not importable here:", err)


def freedlc_answer() -> None:
    import json
    import subprocess

    try:
        from napari_deeplabcut.ui.fdlc_panel import fdlc_command

        command = fdlc_command()
    except Exception as err:  # noqa: BLE001
        out("FreeDLC command: not found by napari-freedlc:", err)
        return
    out("FreeDLC command napari would run:", command)
    if not command:
        return
    try:
        done = subprocess.run([*command, "version", "--json"], capture_output=True, text=True, timeout=120)
    except Exception as err:  # noqa: BLE001
        out("fdlc version --json failed to run:", err)
        return
    try:
        answer = json.loads(done.stdout.strip().splitlines()[-1])
        out(
            f"fdlc version --json: freedlc {answer.get('freedlc')} contract {answer.get('contract')}"
            f" features {answer.get('features')}"
        )
    except Exception:  # noqa: BLE001
        out(
            f"fdlc version --json gave no answer (exit {done.returncode}; FreeDLC older than fdlc-0006?):\n"
            f"{(done.stdout + done.stderr).strip()[-1500:]}"
        )


def lock_state(when: str) -> None:
    lock = args.folder / ".napari.lock"
    if not lock.exists():
        out(f"LOCK ({when}): none")
        return
    text = lock.read_text(encoding="utf-8", errors="replace").strip()
    other = None
    if contract is not None:
        try:
            other = contract.other_annotator(args.folder)
        except Exception as err:  # noqa: BLE001
            other = f"? {err}"
    out(f"LOCK ({when}): {text}  -> held by another live napari: {other is not None}  (this pid {os.getpid()})")


freedlc_answer()
lock_state("before opening")

# --------------------------------------------------------------------------- the viewer
viewer = napari.Viewer()
dock, controls = viewer.window.add_plugin_dock_widget("napari-deeplabcut", "Keypoint controls")
app = QApplication.instance()


def describe(why: str) -> None:
    from napari.layers import Image, Points

    out(f"---- layers ({why}) ----")
    step = tuple(int(s) for s in viewer.dims.current_step)
    active = viewer.layers.selection.active
    out(
        f"frame shown {step[:1]}  active {getattr(active, 'name', None)!r}  selected {[l.name for l in viewer.layers.selection]}"
    )
    for i, layer in enumerate(viewer.layers):
        md = layer.metadata or {}
        line = f"[{i}] {type(layer).__name__} {layer.name!r} visible={layer.visible} opacity={layer.opacity:g} id={id(layer):x}"
        paths = md.get("paths") or []
        if isinstance(layer, Image):
            line += f" shape={tuple(layer.data.shape) if hasattr(layer.data, 'shape') else '?'} root={md.get('root')} frames={len(paths)}"
        if isinstance(layer, Points):
            io = md.get("io") or {}
            data = np.asarray(layer.data)
            frames = data[:, 0].astype(int) if len(data) else np.zeros(0, int)
            per = {int(f): int((frames == f).sum()) for f in np.unique(frames)}
            line += (
                f"\n      table={io.get('source_relpath_posix')} root={io.get('project_root')}"
                f"\n      points={len(data)} features={len(layer.features)} frames={len(paths)} markers/frame={per}"
                f"\n      face_mode={layer.face_color_mode} transparent={int((np.asarray(layer.face_color)[:, 3] == 0).sum()) if len(data) else 0}"
                f" sizes={sorted(set(np.asarray(layer.size).round(1).tolist()))[:6]} symbols={sorted(set(map(str, np.asarray(layer.symbol).ravel())))}"
                f" mode={layer.mode} editable={layer.editable}"
            )
            if paths:
                line += f"\n      paths[0..2]={[Path(str(p)).name for p in paths[:3]]}"
        elif paths:
            line += f" paths[0..2]={[Path(str(p)).name for p in paths[:3]]}"
        out(line)
    try:
        from napari_deeplabcut.core.video_sessions import video_sessions

        sessions = video_sessions(viewer)
        out(f"video sessions: {sessions.sessions() if sessions is not None else 'not installed'}")
    except Exception as err:  # noqa: BLE001
        out("video sessions:", err)
    try:
        manager = controls.layer_manager
        out(
            f"lifecycle: managed points={[l.name for l in manager.managed_points_layers()]}"
            f" session image={getattr(manager.active_dlc_image_layer(), 'name', None)!r}"
        )
    except Exception as err:  # noqa: BLE001
        out("lifecycle manager:", err)
    out("-" * 24)


def on_inserted(event) -> None:
    out(f"INSERTED {type(event.value).__name__} {event.value.name!r} at {event.index}")


def on_removing(event) -> None:
    try:
        out(f"REMOVING {viewer.layers[event.index].name!r}\n" + "".join(traceback.format_stack(limit=12)[:-1]))
    except Exception:  # noqa: BLE001
        out(f"REMOVING index {event.index}")


def on_removed(event) -> None:
    out(f"REMOVED {type(event.value).__name__} {event.value.name!r}; left {[l.name for l in viewer.layers]}")


viewer.layers.events.inserted.connect(on_inserted)
viewer.layers.events.removing.connect(on_removing)
viewer.layers.events.removed.connect(on_removed)
viewer.layers.events.moved.connect(lambda e: out(f"MOVED {e.index} -> {e.new_index}"))
viewer.layers.selection.events.active.connect(lambda e: out(f"ACTIVE {getattr(e.value, 'name', None)!r}"))
viewer.dims.events.current_step.connect(lambda e: out(f"FRAME {tuple(int(s) for s in e.value)[:1]}"))

# napari shows errors of event callbacks as notifications: record those too
try:
    from napari.utils.notifications import notification_manager

    notification_manager.notification_ready.connect(
        lambda n: out(
            f"NOTIFICATION {type(n).__name__} {getattr(n, 'severity', '')}: {n.message}"
            + (("\n" + "".join(traceback.format_exception(n.exception))) if getattr(n, "exception", None) else "")
        )
    )
except Exception as err:  # noqa: BLE001
    out("notifications not recorded:", err)

# the delete-layer button and the Delete keys of the layer list
try:
    qt_viewer = viewer.window._qt_viewer
    qt_viewer.layerButtons.deleteButton.pressed.connect(
        lambda: out(
            f"TRASH BUTTON pressed; selected {[l.name for l in viewer.layers.selection]}"
            f" enabled={qt_viewer.layerButtons.deleteButton.isEnabled()}"
        )
    )
except Exception as err:  # noqa: BLE001
    out("trash button not watched:", err)


class KeyWatch(qtpy.QtCore.QObject):
    last = None  # a key press reaches each widget up the chain: record it once

    def eventFilter(self, obj, event):
        if event.type() == qtpy.QtCore.QEvent.Type.KeyPress and event.key() in (
            Qt.Key.Key_Delete,
            Qt.Key.Key_Backspace,
            Qt.Key.Key_F12,
        ):
            if (event.key(), event.timestamp()) == self.last:
                return False
            self.last = (event.key(), event.timestamp())
            focus = app.focusWidget()
            out(
                f"KEY {Qt.Key(event.key()).name} modifiers={int(event.modifiers().value) if hasattr(event.modifiers(), 'value') else event.modifiers()}"
                f" to {type(obj).__name__} focus={type(focus).__name__ if focus else None}"
            )
            if event.key() == Qt.Key.Key_F12:
                describe("F12")
        return False


key_watch = KeyWatch()
app.installEventFilter(key_watch)

# message boxes: record their text
_seen_boxes: set[int] = set()


def watch_boxes() -> None:
    for widget in app.topLevelWidgets():
        if isinstance(widget, QMessageBox) and widget.isVisible() and id(widget) not in _seen_boxes:
            _seen_boxes.add(id(widget))
            out(f"MESSAGE BOX {widget.windowTitle()!r}: {widget.text()}")


box_timer = QTimer()
box_timer.timeout.connect(watch_boxes)
box_timer.start(250)


# mouse presses and releases: which widget gets them, and which widget holds the mouse grab
class MouseWatch(qtpy.QtCore.QObject):
    last = None

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind in (qtpy.QtCore.QEvent.Type.MouseButtonPress, qtpy.QtCore.QEvent.Type.MouseButtonRelease):
            stamp = (int(kind.value) if hasattr(kind, "value") else int(kind), event.timestamp())
            if stamp != self.last and isinstance(obj, qtpy.QtWidgets.QWidget):
                self.last = stamp
                grab = qtpy.QtWidgets.QWidget.mouseGrabber()
                text = obj.text() if callable(getattr(obj, "text", None)) else ""
                out(
                    f"MOUSE {'press' if kind == qtpy.QtCore.QEvent.Type.MouseButtonPress else 'release'}"
                    f" -> {type(obj).__name__} {text!r} enabled={obj.isEnabled()}"
                    f" grabber={type(grab).__name__ if grab else None} popup={type(app.activePopupWidget()).__name__ if app.activePopupWidget() else None}"
                    f" modal={type(app.activeModalWidget()).__name__ if app.activeModalWidget() else None}"
                )
        return False


mouse_watch = MouseWatch()
app.installEventFilter(mouse_watch)

# the event loop: a watchdog thread logs where the GUI thread is when it stops answering
import threading
import time

_beat = [time.monotonic()]
heartbeat = QTimer()
heartbeat.timeout.connect(lambda: _beat.__setitem__(0, time.monotonic()))
heartbeat.start(20)
_main_id = threading.main_thread().ident


def watchdog() -> None:
    reported = 0.0
    while True:
        time.sleep(0.05)
        stalled = time.monotonic() - _beat[0]
        if stalled > 0.15 and _beat[0] != reported:
            reported = _beat[0]
            frame = sys._current_frames().get(_main_id)
            stack = "".join(traceback.format_list(traceback.extract_stack(frame)[-25:])) if frame is not None else "?"
            out(f"EVENT LOOP BLOCKED {stalled * 1000:.0f} ms so far; the GUI thread is at:\n{stack}")


threading.Thread(target=watchdog, daemon=True).start()


def watch_buttons() -> None:
    try:
        panel = controls.fdlc_panel
        for button in (panel.button, panel.all_button):
            button.pressed.connect(lambda b=button: out(f"BUTTON pressed {b.text()!r}"))
            button.clicked.connect(lambda *_, b=button: out(f"BUTTON clicked {b.text()!r}"))
    except Exception as err:  # noqa: BLE001
        out("Label buttons not watched:", err)
    try:
        delete = viewer.window._qt_viewer.layerButtons.deleteButton
        delete.clicked.connect(
            lambda *_: out(f"TRASH BUTTON clicked; selected {[l.name for l in viewer.layers.selection]}")
        )
    except Exception as err:  # noqa: BLE001
        out("trash button clicks not watched:", err)


watch_buttons()

# Label frame with fdlc: the command, its output and the markers afterwards
try:
    from napari_deeplabcut.ui import fdlc_panel

    panel_cls = fdlc_panel.FdlcPanel if hasattr(fdlc_panel, "FdlcPanel") else type(controls.fdlc_panel)

    def wrap(name, before=None, after=None):
        original = getattr(panel_cls, name, None)
        if original is None:
            return

        def wrapper(self, *a, **k):
            if before is not None:
                before(self, *a, **k)
            try:
                return original(self, *a, **k)
            except Exception:
                out(f"EXCEPTION in {name}\n" + traceback.format_exc())
                raise
            finally:
                if after is not None:
                    after(self, *a, **k)

        setattr(panel_cls, name, wrapper)

    def on_start(self, annotation, frames, *, all_unlabeled):
        out(
            f"LABEL FRAME start: video={annotation.video_id} frames={list(frames)[:8]}{'…' if len(frames) > 8 else ''}"
            f" ({len(frames)}) all_unlabeled={all_unlabeled} P>={self.pcutoff.value():g} model={self.selected_model()}"
            f" command={fdlc_panel.fdlc_command()}"
        )

    def on_launch(self, info):
        out(
            f"LABEL FRAME FreeDLC {info.get('freedlc')} contract {info.get('contract')} features {info.get('features')}"
            f" -> {'server' if 'propose-serve' in (info.get('features') or ()) else 'one-shot propose'}"
        )

    def on_finished(self, exit_code, exit_status=None):
        out(f"LABEL FRAME fdlc exited {exit_code}; output:\n" + "\n".join(getattr(self, "_output", None) or []).strip())

    def after_done(self, *a, **k):
        out(f"LABEL FRAME done; status: {viewer.status!r}")
        describe("after Label frame")

    wrap("_start", before=on_start)
    wrap("_launch", before=on_launch)
    wrap("_on_progress", before=lambda self, d, t: out(f"LABEL FRAME progress {d}/{t}"))
    wrap("_on_reply", before=lambda self, reply: out(f"LABEL FRAME server reply: {reply}"))
    wrap("_on_finished", before=on_finished)
    wrap("_complete", after=after_done)
    wrap("_fail", before=lambda self, message: out(f"LABEL FRAME failed: {message}"), after=after_done)
    wrap("stop", before=lambda self: out("LABEL FRAME Stop pressed"))
    wrap("set_dotsize", before=lambda self, root, size: out(f"POINT SIZE {size:g} -> fdlc display ({root})"))
except Exception as err:  # noqa: BLE001
    out("Label frame not watched:", err)

for name in (
    "XDG_SESSION_TYPE",
    "WAYLAND_DISPLAY",
    "DISPLAY",
    "QT_QPA_PLATFORM",
    "QT_API",
    "SSH_CONNECTION",
    "LIBGL_ALWAYS_SOFTWARE",
    "LIBGL_ALWAYS_INDIRECT",
    "__GLX_VENDOR_LIBRARY_NAME",
    "VGL_DISPLAY",
):
    out(f"env {name}={os.environ.get(name)!r}")
out("Qt platform:", app.platformName())
try:
    import vispy

    for line in vispy.sys_info().splitlines():
        if line.split(":")[0].strip() in ("Platform", "Backend", "GL version", "MAX_TEXTURE_SIZE", "Extensions"):
            out("vispy", line[:300])
except Exception as err:  # noqa: BLE001
    out("vispy sys_info:", err)
try:
    from vispy.gloo import gl

    viewer.window._qt_viewer.canvas.native.makeCurrent()
    out(
        "OpenGL renderer:",
        gl.glGetParameter(gl.GL_RENDERER),
        "| vendor:",
        gl.glGetParameter(gl.GL_VENDOR),
        "| version:",
        gl.glGetParameter(gl.GL_VERSION),
    )
except Exception as err:  # noqa: BLE001
    out("OpenGL renderer not read:", err)


# how long the canvas takes to draw
def time_paints() -> None:
    try:
        canvas_cls = type(viewer.window._qt_viewer.canvas.native)
        original = canvas_cls.paintGL
        times: list[float] = []

        def timed(self, *a):
            start = time.perf_counter()
            try:
                return original(self, *a)
            finally:
                times.append((time.perf_counter() - start) * 1000)
                if len(times) % 20 == 0:
                    recent = sorted(times[-20:])
                    out(f"CANVAS paint: last 20 took median {recent[10]:.0f} ms, max {recent[-1]:.0f} ms")

        canvas_cls.paintGL = timed
    except Exception as err:  # noqa: BLE001
        out("canvas paints not timed:", err)


time_paints()
viewer.open(str(args.folder), plugin="napari-deeplabcut")
QTimer.singleShot(1500, lambda: (describe("opened"), lock_state("open")))
viewer.window._qt_window.destroyed.connect(lambda *_: out("window closed"))
app.aboutToQuit.connect(lambda: describe("closing"))
app.aboutToQuit.connect(lambda: lock_state("closing"))
if args.self_test:
    from qtpy.QtTest import QTest

    def drive() -> None:
        panel = controls.fdlc_panel
        panel.pcutoff.setValue(0.1)
        labels = next(l for l in viewer.layers if l.name.endswith("labels"))
        viewer.layers.selection.active = labels
        for frame in (0, 1, 2):
            viewer.dims.set_current_step(0, frame)
            QTest.mouseClick(panel.button, Qt.MouseButton.LeftButton)
            for _ in range(300):
                QTest.qWait(50)
                if panel._running is None:
                    break
        QTest.mouseClick(panel.all_button, Qt.MouseButton.LeftButton)
        for _ in range(300):
            QTest.qWait(50)
            if panel._running is None:
                break
        QTest.keyClick(viewer.window._qt_viewer.canvas.native, Qt.Key.Key_F12)
        for layer in list(viewer.layers)[::-1]:
            viewer.layers.selection = {layer}
            QTest.mouseClick(viewer.window._qt_viewer.layerButtons.deleteButton, Qt.MouseButton.LeftButton)
            QTest.qWait(100)
        QTest.qWait(300)
        viewer.close()

    QTimer.singleShot(2500, drive)
out("ready: label frames, try deleting layers; F12 writes the layer structure; close the window when done")
napari.run()
lock_state("after closing")
out("done; send", args.log)
