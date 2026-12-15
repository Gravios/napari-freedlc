from __future__ import annotations

import logging

import numpy as np
import pytest
from napari.layers import Image, Points

import napari_deeplabcut.ui.ui_dialogs.save as save_mod
from napari_deeplabcut.core.layer_record import LayerRecord, LayerRole, stamp

# ---------------------------------------------------------------------
# Lightweight test doubles
# ---------------------------------------------------------------------


class DummySelection(list):
    def __init__(self, items=(), *, active=None):
        super().__init__(items)
        self.active = active

    def select_only(self, layer):
        self[:] = [layer]
        self.active = layer


class DummyLayers(list):
    def __init__(self, items=()):
        super().__init__(items)
        self.selection = DummySelection()
        self.save_calls = []

    def save(self, *args, **kwargs):
        self.save_calls.append((args, kwargs))


class DummyViewer:
    def __init__(self, layers=()):
        self.layers = DummyLayers(layers)


class DummyLayerManager:
    def __init__(self):
        self._managed_points = ()

    def managed_points_layers(self):
        return tuple(self._managed_points)


class DummyTrailsController:
    def __init__(self):
        self.persist_calls = []

    def persist_folder_ui_state_for_points_layer(self, layer, *, checkbox_checked: bool):
        self.persist_calls.append((layer, checkbox_checked))


# ---------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------


@pytest.fixture
def points_layer():
    return Points(
        np.empty((0, 3), dtype=float),
        name="points",
        metadata={},
        properties={},
    )


@pytest.fixture
def points_layer_2():
    return Points(
        np.empty((0, 3), dtype=float),
        name="points-2",
        metadata={},
        properties={},
    )


@pytest.fixture
def image_layer():
    return Image(
        np.zeros((5, 8, 8), dtype=np.uint8),
        name="img-stack",
        metadata={},
    )


@pytest.fixture
def workflow_factory():
    def _make(*, viewer=None, layer_manager=None, trails_controller=None, trail_checked=False):
        viewer = viewer or DummyViewer()
        layer_manager = layer_manager or DummyLayerManager()
        trails_controller = trails_controller or DummyTrailsController()

        wf = save_mod.PointsLayerSaveWorkflow(
            parent=None,
            viewer=viewer,
            layer_manager=layer_manager,
            trails_controller=trails_controller,
            trail_checkbox_getter=lambda: trail_checked,
            logger=logging.getLogger("test.save_workflow"),
        )
        return wf, viewer, layer_manager, trails_controller

    return _make


# ---------------------------------------------------------------------
# _save_with_napari
# ---------------------------------------------------------------------


def test_save_with_napari_returns_false_when_dialog_cancelled(
    monkeypatch,
    workflow_factory,
    points_layer,
):
    class FakeDialog:
        def __init__(self):
            self.history = None

        def setHistory(self, hist):
            self.history = hist

        def getSaveFileName(self, **kwargs):
            return "", ""

    monkeypatch.setattr(save_mod, "QFileDialog", FakeDialog)
    monkeypatch.setattr(save_mod, "get_save_history", lambda: [r"C:\tmp"])

    viewer = DummyViewer([points_layer])
    wf, viewer, _lm, trails = workflow_factory(viewer=viewer)

    outcome = wf._save_with_napari(selected=True, selected_layers=[points_layer])

    assert outcome.saved is False
    assert viewer.layers.save_calls == []
    assert trails.persist_calls == []


def test_save_with_napari_selected_persists_only_selected_points_layers(
    monkeypatch,
    workflow_factory,
    points_layer,
    image_layer,
):
    captured = {}

    class FakeDialog:
        def __init__(self):
            self.history = None

        def setHistory(self, hist):
            self.history = hist
            captured["history"] = hist

        def getSaveFileName(self, **kwargs):
            captured["dialog_kwargs"] = kwargs
            return r"C:\tmp\out.tif", "ignored"

    monkeypatch.setattr(save_mod, "QFileDialog", FakeDialog)
    monkeypatch.setattr(save_mod, "get_save_history", lambda: [r"C:\start"])

    viewer = DummyViewer([points_layer, image_layer])
    wf, viewer, _lm, trails = workflow_factory(viewer=viewer, trail_checked=True)

    selected_layers = [points_layer, image_layer]
    outcome = wf._save_with_napari(selected=True, selected_layers=selected_layers)

    assert outcome.saved is True
    assert outcome.status_message == "Data successfully saved"

    assert viewer.layers.save_calls == [((r"C:\tmp\out.tif",), {"selected": True})]

    # Only Points layers from the selected set should be persisted
    assert trails.persist_calls == [(points_layer, True)]

    assert captured["history"] == [r"C:\start"]
    assert captured["dialog_kwargs"]["caption"] == "Save selected layers"
    assert captured["dialog_kwargs"]["dir"] == r"C:\start"


def test_save_with_napari_all_uses_managed_points_layers(
    monkeypatch,
    workflow_factory,
    points_layer,
    points_layer_2,
):
    class FakeDialog:
        def setHistory(self, hist):
            pass

        def getSaveFileName(self, **kwargs):
            return r"C:\tmp\all_layers.npy", "ignored"

    monkeypatch.setattr(save_mod, "QFileDialog", FakeDialog)
    monkeypatch.setattr(save_mod, "get_save_history", lambda: [r"C:\start"])

    viewer = DummyViewer([points_layer, points_layer_2])
    lm = DummyLayerManager()
    lm._managed_points = (points_layer, points_layer_2)

    wf, viewer, _lm, trails = workflow_factory(
        viewer=viewer,
        layer_manager=lm,
        trail_checked=False,
    )

    outcome = wf._save_with_napari(selected=False, selected_layers=[])

    assert outcome.saved is True
    assert viewer.layers.save_calls == [((r"C:\tmp\all_layers.npy",), {"selected": False})]
    assert trails.persist_calls == [
        (points_layer, False),
        (points_layer_2, False),
    ]


def test_save_layers_dispatches_to_save_multiple_for_non_single_points_selection(
    monkeypatch,
    workflow_factory,
    points_layer,
    image_layer,
):
    viewer = DummyViewer([points_layer, image_layer])
    viewer.layers.selection[:] = [points_layer, image_layer]
    viewer.layers.selection.active = points_layer

    wf, _viewer, _lm, _trails = workflow_factory(viewer=viewer)

    called = {}

    def _fake_save_multiple(*, selected, selected_layers):
        called["selected"] = selected
        called["selected_layers"] = list(selected_layers)
        return save_mod.SaveOutcome(saved=True, status_message="ok")

    monkeypatch.setattr(wf, "_save_with_napari", _fake_save_multiple)

    outcome = wf.save_layers(selected=True)

    assert outcome.saved is True
    assert called["selected"] is True
    assert called["selected_layers"] == [points_layer, image_layer]


# ---------------------------------------------------------------------
# A keypoint schema with no video
# ---------------------------------------------------------------------


@pytest.fixture
def warnings_shown(monkeypatch):
    shown = []
    monkeypatch.setattr(
        save_mod.QMessageBox,
        "warning",
        lambda *args, **kwargs: shown.append(args) or save_mod.QMessageBox.StandardButton.Ok,
    )
    return shown


def test_a_config_yaml_schema_layer_is_not_saved_and_says_how_to_open_a_video(
    workflow_factory, points_layer, warnings_shown
):
    stamp(points_layer.metadata, LayerRecord(LayerRole.SCHEMA, project="/somewhere/dlc-project"))
    points_layer.add(np.array([0, 1.0, 2.0]))  # a schema with points placed is still a schema
    viewer = DummyViewer([points_layer])
    viewer.layers.selection.select_only(points_layer)
    wf, viewer, _lm, _trails = workflow_factory(viewer=viewer)

    outcome = wf.save_layers(selected=True)

    assert outcome.saved is False and viewer.layers.save_calls == []
    assert warnings_shown[0][1] == "No video to save these labels to"
    assert "fdlc annotate" in warnings_shown[0][2]


def test_a_layer_of_another_plugin_is_saved_with_napari_s_writers(monkeypatch, workflow_factory, points_layer):
    class FakeDialog:
        def setHistory(self, hist):
            pass

        def getSaveFileName(self, **kwargs):
            return "/tmp/tracked.csv", "ignored"

    monkeypatch.setattr(save_mod, "QFileDialog", FakeDialog)
    monkeypatch.setattr(save_mod, "get_save_history", lambda: [])
    viewer = DummyViewer([points_layer])
    viewer.layers.selection.select_only(points_layer)
    wf, viewer, _lm, _trails = workflow_factory(viewer=viewer)

    outcome = wf.save_layers(selected=True)

    assert outcome.saved is True
    assert viewer.layers.save_calls == [(("/tmp/tracked.csv",), {"selected": True})]
