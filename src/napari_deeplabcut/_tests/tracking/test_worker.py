from napari_deeplabcut.tracking.core.data import TrackingWorkerOutput
from napari_deeplabcut.tracking.ui.worker import TrackingWorker


def test_tracking_worker(qtbot, track_worker_inputs):
    worker = TrackingWorker()

    with qtbot.waitSignal(worker.trackingFinished, timeout=1000) as await_finished:
        worker.track(track_worker_inputs)

    output: TrackingWorkerOutput = await_finished.args[0]
    assert isinstance(output, TrackingWorkerOutput)
    # Expect (T * K, 3) with columns [frame_idx, x, y]
    T = track_worker_inputs.video.shape[0]
    K = track_worker_inputs.keypoints.shape[0]
    assert output.keypoints.shape == (T * K, 3)
    # Check frame indices
    frames = output.keypoints[:, 0]
    assert frames.min() == 0
    assert frames.max() == T - 1


def test_progress_emitted(track_worker_inputs):
    worker = TrackingWorker()

    progress_events = []
    worker.progress.connect(lambda current, total: progress_events.append((current, total)))
    worker.track(track_worker_inputs)

    T = track_worker_inputs.video.shape[0]
    assert len(progress_events) >= T  # at least one per frame
    assert progress_events[-1] == (T - 1, T)  # final progress emit is done elsewhere


def test_stop_tracking_emits_stopped(qtbot, track_worker_inputs):
    worker = TrackingWorker()
    await_stopped = qtbot.waitSignal(worker.trackingStopped, timeout=1000)

    def stop_on_first_progress(current, total):
        worker.stop_tracking()

    worker.progress.connect(stop_on_first_progress)
    worker.track(track_worker_inputs)
    assert await_stopped.signal_triggered


def test_unknown_tracker_emits_stopped(qtbot, track_worker_inputs):
    worker = TrackingWorker()
    inval_cfg = track_worker_inputs
    inval_cfg.tracker_name = "DoesNotExist"
    await_stopped = qtbot.waitSignal(worker.trackingStopped, timeout=1000)
    worker.track(inval_cfg)
    assert await_stopped.signal_triggered


def _stopped_and_finished(qtbot, worker, cfg):
    with qtbot.waitSignals([worker.trackingStopped, worker.finished], timeout=1000):
        worker.track(cfg)


def test_a_failing_tracker_stops_and_finishes(qtbot, monkeypatch, track_worker_inputs):
    from napari_deeplabcut._tests.tracking.conftest import DummyTracker

    def fail(self, cfg, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(DummyTracker, "prepare_inputs", fail)
    worker = TrackingWorker()
    finished = []
    worker.trackingFinished.connect(finished.append)
    _stopped_and_finished(qtbot, worker, track_worker_inputs)
    assert not finished


def test_outputs_that_do_not_validate_are_not_sent(qtbot, monkeypatch, track_worker_inputs):
    from napari_deeplabcut._tests.tracking.conftest import DummyTracker

    monkeypatch.setattr(DummyTracker, "validate_outputs", lambda self, inputs, outputs: (False, "wrong"))
    worker = TrackingWorker()
    finished = []
    worker.trackingFinished.connect(finished.append)
    _stopped_and_finished(qtbot, worker, track_worker_inputs)
    assert not finished


def test_the_worker_tracks_on_its_own_thread(qtbot, track_worker_inputs):
    from qtpy.QtCore import QThread

    worker = TrackingWorker()
    with qtbot.waitSignal(worker.started, timeout=2000):
        worker.start()
    assert worker.thread is not None and worker.thread is not QThread.currentThread()
    worker.request_stop()
    assert worker._should_stop()
    with qtbot.waitSignal(worker.thread.finished, timeout=2000):
        worker.finished.emit()  # the end of a run quits the thread
