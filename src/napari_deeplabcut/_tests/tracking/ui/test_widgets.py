from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from qtpy.QtCore import Qt

from napari_deeplabcut.events import unwrap
from napari_deeplabcut.tracking._widgets import TrackingControls
from napari_deeplabcut.tracking.core.data import TrackingWorkerData
from napari_deeplabcut.tracking.core.models import AVAILABLE_TRACKERS

if TYPE_CHECKING:
    import napari

_DUMMY_VIDEO_N_FRAMES = 10


def _get_tracking_controls(viewer: napari.Viewer) -> TrackingControls:
    """Create and retrieve the tracking controls dock widget for a viewer."""
    viewer.window.add_dock_widget(
        TrackingControls(viewer),
        name="Tracking controls",
        area="right",
    )
    for _title, wdg in viewer.window.dock_widgets.items():
        if isinstance(wdg, TrackingControls) and wdg.property("ndlc_tracking_controls"):
            return wdg
    raise RuntimeError("Tracking controls dock widget not found")


@pytest.fixture
def patch_tracking_side_effects(monkeypatch):
    """Disable plugin hooks that assume full DLC metadata / plot state."""
    monkeypatch.setattr(
        "napari_deeplabcut._widgets.KeypointControls.on_insert",
        lambda *args, **kwargs: None,
        raising=False,
    )
    monkeypatch.setattr(
        "napari_deeplabcut.ui.plots.trajectory.TrajectoryMatplotlibCanvas._load_dataframe",
        lambda *args, **kwargs: None,
        raising=False,
    )


@pytest.fixture
def empty_tracking_env(qtbot, viewer, patch_tracking_side_effects):
    """Fresh viewer + tracking controls, without any layers."""
    tc = _get_tracking_controls(viewer)
    qtbot.addWidget(tc)
    return viewer, tc


@pytest.fixture
def tracking_env(qtbot, viewer, patch_tracking_side_effects):
    """Fresh viewer + tracking controls + minimal deterministic video/points layers."""
    tc = _get_tracking_controls(viewer)
    qtbot.addWidget(tc)

    video_layer = viewer.add_image(
        np.zeros((_DUMMY_VIDEO_N_FRAMES, 4, 4), dtype=np.uint8),
        name="video_stack",
    )
    points_layer = viewer.add_points(
        np.array([[0, 1.0, 2.0], [0, 3.0, 4.0]]),
        features=pd.DataFrame({"id": [0, 1], "name": ["kp0", "kp1"]}),
        name="keypoints",
    )

    tc._video_layer_combo.value = video_layer
    tc._keypoint_layer_combo.value = points_layer
    return viewer, tc, video_layer, points_layer


def _put_all_points_on_frame(points_layer, frame: int) -> None:
    """Move all test points onto a specific frame while preserving row order/features."""
    data = np.asarray(points_layer.data, dtype=float).copy()
    assert data.size > 0, "Test fixture produced no points."
    data[:, 0] = float(frame)
    points_layer.data = data


def _set_current_tracking_frame(tc: TrackingControls, viewer, frame: int) -> None:
    """Mirror the real UI flow: the reference frame follows the viewer current step."""
    viewer.dims.current_step = (frame,) + (0,) * (viewer.dims.ndim - 1)
    tc._video_layer_changed()
    assert tc._reference_spinbox.value() == frame


def _stub_worker_start(tc: TrackingControls) -> None:
    """Prevent spawning a real worker thread in request-dispatch tests."""
    tc._start_worker = lambda: setattr(tc, "worker_started", True)


def _capture_tracking_requests(tc: TrackingControls):
    captured = []
    tc.trackingRequested.connect(captured.append)
    return captured


# -----------------------------------------------------------------------------
# Light integration tests: real viewer + widget, but minimal behavior surface
# -----------------------------------------------------------------------------


def test_tracking_controls_initial_state(empty_tracking_env):
    _viewer, tc = empty_tracking_env

    items = [tc._tracking_method_combo.itemText(i) for i in range(tc._tracking_method_combo.count())]
    assert set(items) >= set(AVAILABLE_TRACKERS.keys())

    current = tc._tracking_method_combo.currentText()
    info = AVAILABLE_TRACKERS[current]["class"].info_text
    assert tc._model_info_button.toolTip() == info


def test_tracking_frame_controls_layer_selection_and_ranges(tracking_env):
    viewer, tc, _video_layer, _points_layer = tracking_env

    _set_current_tracking_frame(tc, viewer, 2)

    # Forward range
    assert tc._forward_slider.minimum() == 0
    assert tc._forward_slider.maximum() == _DUMMY_VIDEO_N_FRAMES - 1 - 2
    assert tc._forward_spinbox_absolute.minimum() == 2
    assert tc._forward_spinbox_absolute.maximum() == _DUMMY_VIDEO_N_FRAMES - 1

    # Backward range
    assert tc._backward_slider.minimum() == -2
    assert tc._backward_slider.maximum() == 0
    assert tc._backward_spinbox_absolute.minimum() == 0
    assert tc._backward_spinbox_absolute.maximum() == 2

    # Reference spinbox
    assert tc._reference_spinbox.value() == 2
    assert tc._reference_spinbox.minimum() == 0
    assert tc._reference_spinbox.maximum() == _DUMMY_VIDEO_N_FRAMES - 1

    # Swap to a larger video and re-check at a later frame.
    big_video_n_frames = 200
    new_video = np.zeros((big_video_n_frames, 4, 4), dtype=np.uint8)
    tc._video_layer_combo.value = viewer.add_image(new_video, name="big_video")
    frame = 150
    _set_current_tracking_frame(tc, viewer, frame)

    assert tc._forward_slider.minimum() == 0
    assert tc._forward_slider.maximum() == big_video_n_frames - 1 - frame
    assert tc._forward_spinbox_absolute.minimum() == frame
    assert tc._forward_spinbox_absolute.maximum() == big_video_n_frames - 1

    assert tc._backward_slider.minimum() == -frame
    assert tc._backward_slider.maximum() == 0
    assert tc._backward_spinbox_absolute.minimum() == 0
    assert tc._backward_spinbox_absolute.maximum() == frame

    assert tc._reference_spinbox.value() == frame
    assert tc._reference_spinbox.minimum() == 0
    assert tc._reference_spinbox.maximum() == big_video_n_frames - 1


# -----------------------------------------------------------------------------
# Guard / no-op behavior: direct method calls, no button clicks needed
# -----------------------------------------------------------------------------


def test_track_does_nothing_without_video_layer(empty_tracking_env, qtbot):
    _viewer, tc = empty_tracking_env

    captured = _capture_tracking_requests(tc)
    tc.track_forward()
    qtbot.wait(20)

    assert captured == []


@pytest.mark.parametrize(
    "method_name, ref_frame, target_value",
    [
        ("track_forward", 3, 3),
        ("track_backward", 3, 3),
    ],
)
def test_invalid_target_does_not_emit_request(tracking_env, qtbot, method_name, ref_frame, target_value):
    viewer, tc, _video_layer, points_layer = tracking_env

    _put_all_points_on_frame(points_layer, ref_frame)
    _set_current_tracking_frame(tc, viewer, ref_frame)

    if method_name == "track_forward":
        tc._forward_spinbox_absolute.setValue(target_value)
    else:
        tc._backward_spinbox_absolute.setValue(target_value)

    captured = _capture_tracking_requests(tc)
    getattr(tc, method_name)()
    qtbot.wait(20)

    assert captured == []


def test_track_is_ignored_while_already_tracking(tracking_env, qtbot):
    viewer, tc, _video_layer, points_layer = tracking_env

    _put_all_points_on_frame(points_layer, 0)
    _set_current_tracking_frame(tc, viewer, 0)
    tc._forward_spinbox_absolute.setValue(3)

    tc.worker_started = True
    tc.is_tracking = True

    captured = _capture_tracking_requests(tc)
    tc.track_forward()
    qtbot.wait(20)

    assert captured == []


# -----------------------------------------------------------------------------
# Request-dispatch tests: still real widget/viewer, but call slots directly
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "direction, ref_frame, target_frame, expected_range, expected_len, backward",
    [
        ("forward", 0, 3, (0, 4), 4, False),
        ("backward", 2, 0, (0, 3), 3, True),
    ],
)
def test_track_emits_expected_worker_data(
    tracking_env,
    direction,
    ref_frame,
    target_frame,
    expected_range,
    expected_len,
    backward,
):
    viewer, tc, _video_layer, points_layer = tracking_env
    _stub_worker_start(tc)

    _put_all_points_on_frame(points_layer, ref_frame)
    _set_current_tracking_frame(tc, viewer, ref_frame)

    if direction == "forward":
        tc._forward_spinbox_absolute.setValue(target_frame)
        action = tc.track_forward
    else:
        tc._backward_spinbox_absolute.setValue(target_frame)
        action = tc.track_backward

    captured = _capture_tracking_requests(tc)
    action()

    assert len(captured) == 1
    twd = captured[0]
    assert isinstance(twd, TrackingWorkerData)
    assert twd.tracker_name == tc._tracking_method_combo.currentText()
    assert twd.backward_tracking is backward
    assert twd.reference_frame_index == ref_frame
    assert twd.keypoint_range == expected_range
    assert twd.video.shape[0] == expected_len

    # Seed keypoints are rebased to local frame 0 inside the sliced tracking video.
    assert np.all(twd.keypoints[:, 0] == 0)

    # Original point properties should still be present on the worker input.
    assert "id" in twd.keypoint_features.columns
    assert "name" in twd.keypoint_features.columns

    # Tracking identity columns should also be present.
    assert "tracking_query_index" in twd.keypoint_features.columns
    assert "tracking_query_frame" in twd.keypoint_features.columns
    assert set(twd.keypoint_features["tracking_query_frame"]) == {ref_frame}


def test_forward_button_click_emits_request(tracking_env, qtbot):
    viewer, tc, _video_layer, points_layer = tracking_env
    _stub_worker_start(tc)

    _put_all_points_on_frame(points_layer, 0)
    _set_current_tracking_frame(tc, viewer, 0)
    tc._forward_spinbox_absolute.setValue(3)

    with qtbot.waitSignal(tc.trackingRequested, timeout=1500) as req:
        qtbot.mouseClick(tc._tracking_forward_button, Qt.MouseButton.LeftButton)

    twd = req.args[0]
    assert isinstance(twd, TrackingWorkerData)
    assert twd.backward_tracking is False
    assert twd.keypoint_range == (0, 4)
    assert twd.reference_frame_index == 0


def test_bothway_track_emits_forward_then_backward(tracking_env, qtbot):
    viewer, tc, _video_layer, points_layer = tracking_env
    _stub_worker_start(tc)

    _put_all_points_on_frame(points_layer, 3)
    _set_current_tracking_frame(tc, viewer, 3)
    tc._forward_spinbox_absolute.setValue(6)
    tc._backward_spinbox_absolute.setValue(0)

    captured = _capture_tracking_requests(tc)

    qtbot.mouseClick(tc._tracking_bothway_button, Qt.MouseButton.LeftButton)
    tc.trackedKeypointsAdded.emit()
    qtbot.waitUntil(lambda: len(captured) == 2, timeout=1500)

    assert captured[0].backward_tracking is False
    assert captured[1].backward_tracking is True
    assert captured[0].reference_frame_index == 3
    assert captured[1].reference_frame_index == 3

    # When forward == reference, bothway should degenerate to backward only.
    captured.clear()
    _set_current_tracking_frame(tc, viewer, 3)
    tc._forward_spinbox_absolute.setValue(3)
    tc._backward_spinbox_absolute.setValue(0)

    tc.track_bothway()
    qtbot.waitUntil(lambda: len(captured) == 1, timeout=1000)

    assert captured[0].backward_tracking is True
    assert captured[0].reference_frame_index == 3


def test_bothway_backward_is_connected_single_shot(tracking_env, qtbot):
    viewer, tc, _video_layer, points_layer = tracking_env
    _stub_worker_start(tc)

    _put_all_points_on_frame(points_layer, 3)
    _set_current_tracking_frame(tc, viewer, 3)
    tc._forward_spinbox_absolute.setValue(6)
    tc._backward_spinbox_absolute.setValue(0)

    captured = _capture_tracking_requests(tc)

    tc.track_bothway()
    assert len(captured) == 1
    assert captured[0].backward_tracking is False

    tc.trackedKeypointsAdded.emit()
    qtbot.waitUntil(lambda: len(captured) == 2, timeout=1000)
    assert captured[1].backward_tracking is True

    # Must not trigger backward a second time.
    tc.trackedKeypointsAdded.emit()
    qtbot.wait(20)
    assert len(captured) == 2


# -----------------------------------------------------------------------------
# Widget logic tests that still benefit from real controls, but avoid click paths
# -----------------------------------------------------------------------------


def test_forward_controls_stay_in_sync(tracking_env):
    viewer, tc, _video_layer, _points_layer = tracking_env

    _set_current_tracking_frame(tc, viewer, 3)

    # absolute -> relative + slider
    tc._forward_spinbox_absolute.setValue(7)
    assert tc._forward_spinbox_relative.value() == 4
    assert tc._forward_slider.value() == 4

    # slider -> absolute + relative
    tc._forward_slider.setValue(2)
    assert tc._forward_spinbox_relative.value() == 2
    assert tc._forward_spinbox_absolute.value() == 5


def test_backward_controls_stay_in_sync(tracking_env):
    viewer, tc, _video_layer, _points_layer = tracking_env

    _set_current_tracking_frame(tc, viewer, 6)

    # absolute -> relative + slider
    tc._backward_spinbox_absolute.setValue(2)
    assert tc._backward_spinbox_relative.value() == -4
    assert tc._backward_slider.value() == -4

    # slider -> absolute + relative
    tc._backward_slider.setValue(-1)
    assert tc._backward_spinbox_relative.value() == -1
    assert tc._backward_spinbox_absolute.value() == 5


def test_seed_query_points_and_features_extracts_ref_frame_only(tracking_env):
    _viewer, tc, _video_layer, points_layer = tracking_env

    points_layer.data = np.array(
        [
            [2, 1.0, 2.0],
            [2, 3.0, 4.0],
            [4, 5.0, 6.0],
        ]
    )
    points_layer.features = pd.DataFrame(
        {
            "id": [0, 1, 2],
            "name": ["kp0", "kp1", "kp2"],
        }
    )

    keypoints, features = tc._seed_query_points_and_features(ref_frame_idx=2)

    assert keypoints.shape == (2, 3)
    assert np.all(keypoints[:, 0] == 0)
    assert list(features["id"]) == [0, 1]
    assert "tracking_query_index" in features.columns
    assert "tracking_query_frame" in features.columns
    assert set(features["tracking_query_frame"]) == {2}


def test_seed_query_points_and_features_raises_when_no_points_on_ref_frame(tracking_env):
    _viewer, tc, _video_layer, points_layer = tracking_env

    points_layer.data = np.array(
        [
            [1, 1.0, 2.0],
            [1, 3.0, 4.0],
        ]
    )

    with pytest.raises(ValueError, match="No keypoints found on reference frame"):
        tc._seed_query_points_and_features(ref_frame_idx=3)


# -----------------------------------------------------------------------------
# Result-layer integration behavior
# -----------------------------------------------------------------------------


def test_tracking_finished_creates_and_selects_result_layer(tracking_env, qtbot):
    viewer, tc, _video_layer, points_layer = tracking_env
    tc._keypoint_layer_combo.value = points_layer

    out = type("Out", (), {})()
    out.keypoints = np.array(
        [
            [0, 1.0, 2.0],
            [1, 1.1, 2.1],
        ]
    )
    out.keypoint_features = pd.DataFrame(
        {
            "id": [0, 0],
            "name": ["kp0", "kp0"],
            "tracking_query_frame": [0, 0],
        }
    )

    before = len(viewer.layers)

    with qtbot.waitSignal(tc.trackedKeypointsAdded, timeout=1000):
        tc.tracking_finished(out)

    qtbot.waitUntil(lambda: len(viewer.layers) == before + 1, timeout=1000)
    new_layer = viewer.layers[-1]

    assert new_layer in viewer.layers.selection
    assert viewer.layers.selection.active.name == new_layer.name

    # The combo update is deferred by _select_keypoint_combo_layer(...),
    # so wait for the event loop turn that applies it.
    qtbot.waitUntil(
        lambda: tc.keypoint_layer is not None and tc.keypoint_layer.name == new_layer.name,
        timeout=1000,
    )


# -----------------------------------------------------------------------------
# Delete the selected points in future frames (tracking-result layers)
# -----------------------------------------------------------------------------
@pytest.fixture
def tracked(tracking_env, monkeypatch):
    """A tracking-result layer: snout and paw tracked on frames 0..4."""
    from napari_deeplabcut.tracking import _widgets as widgets_mod
    from napari_deeplabcut.tracking.core.data import TRACKING_LAYER_METADATA_KEY

    viewer, tc, _video, _points = tracking_env
    rows, labels = [], []
    for frame in range(5):
        for label, y in (("snout", 1.0), ("paw", 2.0)):
            rows.append([frame, y, 1.0 + frame])
            labels.append(label)
    layer = viewer.add_points(
        np.array(rows),
        features=pd.DataFrame({"label": labels, "id": [""] * len(labels)}),
        metadata={TRACKING_LAYER_METADATA_KEY: {"kind": "cotracker-result"}},
        name="tracked",
    )
    viewer.layers.selection.active = layer
    shown = {"warnings": [], "infos": [], "answer": None}
    monkeypatch.setattr(widgets_mod.napari.utils.notifications, "show_warning", shown["warnings"].append)
    monkeypatch.setattr(widgets_mod.napari.utils.notifications, "show_info", shown["infos"].append)

    def question(*args, **kwargs):
        shown["answer"] = "asked"
        return shown.get("reply", widgets_mod.QMessageBox.StandardButton.Ok)

    monkeypatch.setattr(widgets_mod.QMessageBox, "question", staticmethod(question))
    return viewer, tc, layer, shown


def _rows_of(layer, label):
    labels = np.asarray(layer.features["label"])
    return sorted(int(f) for f in np.asarray(layer.data)[labels == label][:, 0])


def test_delete_in_future_frames_removes_the_selected_keypoints_after_the_frame(tracked):
    viewer, tc, layer, shown = tracked
    viewer.dims.set_current_step(0, 2)
    snout_on_2 = next(
        i for i in range(len(layer.data)) if layer.data[i][0] == 2 and layer.features["label"][i] == "snout"
    )
    layer.selected_data = {snout_on_2}
    tc._delete_selected_in_future_frames()
    assert shown["answer"] == "asked" and not shown["warnings"]
    assert _rows_of(layer, "snout") == [0, 1, 2]  # kept up to and with the reference frame
    assert _rows_of(layer, "paw") == [0, 1, 2, 3, 4]
    assert "Removed 2 tracked points" in viewer.status


def test_cancelling_the_future_deletion_keeps_everything(tracked):
    from napari_deeplabcut.tracking import _widgets as widgets_mod

    viewer, tc, layer, shown = tracked
    shown["reply"] = widgets_mod.QMessageBox.StandardButton.Cancel
    viewer.dims.set_current_step(0, 0)
    layer.selected_data = {0, 1}
    tc._delete_selected_in_future_frames()
    assert len(layer.data) == 10


def test_future_deletion_needs_a_tracking_layer_and_a_selection(tracked, tracking_env):
    viewer, tc, layer, shown = tracked
    layer.selected_data = set()
    tc._delete_selected_in_future_frames()
    viewer.layers.selection.active = tracking_env[3]  # the keypoint layer: not a tracking result
    tc._delete_selected_in_future_frames()
    assert len(shown["warnings"]) == 2 and shown["answer"] is None
    assert "tracked points on the current frame" in shown["warnings"][0]
    assert "tracking-result Points layer" in shown["warnings"][1]


def test_nothing_ahead_to_delete_says_so(tracked):
    viewer, tc, layer, shown = tracked
    viewer.dims.set_current_step(0, 4)  # the last frame
    layer.selected_data = {8}
    tc._delete_selected_in_future_frames()
    assert shown["infos"] and shown["answer"] is None and len(layer.data) == 10


def test_merging_offers_the_active_tracking_layer_as_the_source(tracked, monkeypatch):
    from napari_deeplabcut.tracking import _widgets as widgets_mod

    viewer, tc, layer, _shown = tracked
    runs = []

    class Workflow:
        def __init__(self, **kwargs):
            from napari_deeplabcut.events import unwrap

            assert unwrap(kwargs["viewer"]) is unwrap(viewer) and kwargs["layer_manager"] is tc.lifecycle_manager

        def run(self, *, source_layer):
            runs.append(source_layer)

    monkeypatch.setattr(widgets_mod, "TrackingMergeWorkflow", Workflow)
    tc._merge_tracked_button.click()
    viewer.layers.selection.active = viewer.layers[0]  # not a tracking result: no hint
    tc._open_merge_workflow()
    assert runs[0] is not None and runs[0].name == layer.name
    assert runs[1] is None


def test_frame_controls_sync_with_a_video_open_before_the_panel(viewer, qtbot):
    """The reference frame and the ranges follow the viewer, for layers that were there first."""
    video = viewer.add_image(np.zeros((40, 4, 4), dtype=np.uint8), name="video")
    viewer.dims.set_current_step(0, 10)
    tc = _get_tracking_controls(viewer)
    qtbot.addWidget(tc)
    qtbot.wait(20)
    assert unwrap(tc._video_layer_combo.value) is unwrap(video) and tc._reference_spinbox.value() == 10
    assert (tc._forward_slider.maximum(), tc._backward_slider.minimum()) == (29, -10)

    viewer.dims.set_current_step(0, 30)
    assert tc._reference_spinbox.value() == 30
    assert (tc._forward_slider.maximum(), tc._backward_slider.minimum()) == (9, -30)

    tc._forward_slider.setValue(5)  # the slider moves both spin boxes
    assert (tc._forward_spinbox_relative.value(), tc._forward_spinbox_absolute.value()) == (5, 35)
    tc._backward_spinbox_absolute.setValue(20)  # and an absolute frame moves the others
    assert (tc._backward_spinbox_relative.value(), tc._backward_slider.value()) == (-10, -10)

    short = viewer.add_image(np.zeros((10, 4, 4), dtype=np.uint8), name="short")
    tc._video_layer_combo.value = short  # a shorter video clamps the frames to it
    assert tc._reference_spinbox.value() == 9 and tc._forward_spinbox_absolute.maximum() == 9


# -----------------------------------------------------------------------------
# Tracking shortcuts, runs to the ends, the worker's reports
# -----------------------------------------------------------------------------
def _press_points_key(layer, key):
    """Press ``key`` on a Points layer, through the bindings napari would look up (instance, then class)."""
    from napari.utils.key_bindings import coerce_keybinding

    binding = coerce_keybinding(key)
    keymaps = (unwrap(layer).keymap, type(unwrap(layer)).class_keymap)
    callback = next(cb for keymap in keymaps for kb, cb in keymap.items() if coerce_keybinding(kb) == binding)
    callback(unwrap(layer))


class _ShownDock:
    def isVisible(self):
        return True


def test_tracking_keys_act_only_while_the_panel_is_shown(tracking_env, monkeypatch):
    from napari_deeplabcut.config.keybinds import MOVE_FORWARD_FRAME, TRACK_FORWARD

    viewer, tc, _video, points = tracking_env
    _stub_worker_start(tc)
    _put_all_points_on_frame(points, 2)
    _set_current_tracking_frame(tc, viewer, 2)
    tc._forward_spinbox_absolute.setValue(5)
    captured = _capture_tracking_requests(tc)

    _press_points_key(points, TRACK_FORWARD.default_key)  # the test window is never shown
    _press_points_key(points, MOVE_FORWARD_FRAME.default_key)
    assert captured == [] and viewer.dims.current_step[0] == 2

    monkeypatch.setattr(tc, "_dock_widget", lambda: _ShownDock())
    _press_points_key(points, TRACK_FORWARD.default_key)
    assert captured[0].keypoint_range == (2, 6)
    _press_points_key(points, MOVE_FORWARD_FRAME.default_key)
    assert viewer.dims.current_step[0] == 3


@pytest.mark.parametrize(
    ("method", "ref", "expected_range", "backward"),
    [
        ("track_forward_end", 3, (3, _DUMMY_VIDEO_N_FRAMES), False),
        ("track_backward_end", 3, (0, 4), True),
        ("track_forward_end", _DUMMY_VIDEO_N_FRAMES - 1, None, None),  # nothing after the last frame
        ("track_backward_end", 0, None, None),  # nor before the first
    ],
)
def test_tracking_to_the_ends_of_the_video(tracking_env, method, ref, expected_range, backward):
    viewer, tc, _video, points = tracking_env
    _stub_worker_start(tc)
    _put_all_points_on_frame(points, ref)
    _set_current_tracking_frame(tc, viewer, ref)
    captured = _capture_tracking_requests(tc)
    getattr(tc, method)()
    if expected_range is None:
        assert captured == []
    else:
        assert captured[0].keypoint_range == expected_range and captured[0].backward_tracking is backward


def test_a_reference_frame_without_points_warns_and_tracks_nothing(tracking_env, monkeypatch):
    from napari_deeplabcut.tracking import _widgets as widgets_mod

    viewer, tc, _video, points = tracking_env
    _stub_worker_start(tc)
    _put_all_points_on_frame(points, 4)
    _set_current_tracking_frame(tc, viewer, 1)
    tc._forward_spinbox_absolute.setValue(3)
    warnings = []
    monkeypatch.setattr(widgets_mod.napari.utils.notifications, "show_warning", warnings.append)
    captured = _capture_tracking_requests(tc)
    tc.track_forward()
    assert captured == [] and warnings


def test_the_progress_bar_follows_the_worker(tracking_env):
    _viewer, tc, _video, _points = tracking_env
    bar = tc._tracking_progress_bar
    tc._on_worker_started()
    tc.tracking_started()
    assert tc.worker_started and tc.is_tracking and bar.maximum() == 0  # busy until the first report
    tc._on_worker_progress(3, 8)
    assert (bar.value(), bar.maximum()) == (3, 8)
    tc.tracking_stopped()
    assert not tc.is_tracking and bar.value() == 8 and bar.format() == "%p% Stopped"
    tc._on_worker_finished()
    assert not tc.worker_started


def test_stop_asks_the_worker_to_stop(tracking_env):
    _viewer, tc, _video, _points = tracking_env
    asked = []
    tc.worker = SimpleNamespace(request_stop=lambda: asked.append(1))
    tc._request_worker_stop()
    tc.worker = None
    tc._request_worker_stop()  # no worker yet: nothing to stop
    assert asked == [1]


def test_future_deletion_reports_ambiguous_rows_and_failures(tracked, monkeypatch):
    from napari_deeplabcut.tracking import _widgets as widgets_mod

    viewer, tc, layer, shown = tracked
    viewer.dims.set_current_step(0, 0)
    layer.selected_data = {0}

    ambiguous = SimpleNamespace(
        is_valid=False,
        invalid_reason="Some rows match more than one keypoint.",
        ambiguous_slot_frames=[(f, "", "snout") for f in range(1, 10)] + [(2, "mouse1", "paw")],
    )
    monkeypatch.setattr(widgets_mod, "preview_delete_tracking_points_in_future", lambda *a, **k: ambiguous)
    tc._delete_selected_in_future_frames()
    message = shown["warnings"][-1]
    assert "frame 1: snout" in message and "… and 2 more" in message and shown["answer"] is None

    def broken(*args, **kwargs):
        raise RuntimeError("bad table")

    monkeypatch.setattr(widgets_mod, "preview_delete_tracking_points_in_future", broken)
    tc._delete_selected_in_future_frames()
    assert "Could not prepare future deletion" in shown["warnings"][-1]
    assert len(layer.data) == 10
