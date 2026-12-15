from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from napari.layers import Points

from napari_deeplabcut.ui.plots.plot_models import TrajectoryPlotState
from napari_deeplabcut.ui.plots.trajectory import TrajectoryMatplotlibCanvas


class DummyTrajectoryLayerManager:
    def __init__(self, viewer, *, plottable_layer=None, suggested_layer=None):
        self.viewer = viewer
        self.plottable_layer = plottable_layer
        self.suggested_layer = suggested_layer

    def _same_layer(self, a, b):
        if a is None or b is None:
            return False
        return getattr(a, "name", None) == getattr(b, "name", None)

    def is_plottable_traj_layer(self, layer):
        return isinstance(layer, Points) and self._same_layer(layer, self.plottable_layer)

    def active_plottable_traj_layer(self):
        active = getattr(self.viewer.layers.selection, "active", None)
        return active if self.is_plottable_traj_layer(active) else None

    def suggest_plottable_traj_layer(self):
        return self.suggested_layer

    def is_tracking_result_layer(self, layer):
        return False


def _make_canvas(viewer, qtbot, *, layer_manager=None, get_color_mode=None):
    canvas = TrajectoryMatplotlibCanvas(
        viewer,
        layer_manager=layer_manager,
        get_color_mode=get_color_mode,
    )
    qtbot.addWidget(canvas)

    # Keep tests deterministic: do not let the initial deferred refresh run.
    canvas._cancel_scheduled("initial_trajectory_refresh")

    return canvas


def _select_layer(viewer, layer):
    viewer.layers.selection.clear()
    viewer.layers.selection.add(layer)
    viewer.layers.selection.active = layer


@pytest.mark.e2e
@pytest.mark.usefixtures("qtbot")
def test_get_plot_points_layer_strict_does_not_fallback_when_active_is_none(viewer, qtbot):
    points = viewer.add_points(
        np.array([[0, 0], [1, 1]]),
        properties={"label": np.array(["nose", "tail"], dtype=object)},
    )

    viewer.layers.selection.clear()

    manager = DummyTrajectoryLayerManager(
        viewer,
        plottable_layer=points,
        suggested_layer=points,
    )
    canvas = _make_canvas(viewer, qtbot, layer_manager=manager)

    assert viewer.layers.selection.active is None
    assert canvas._get_plot_points_layer(allow_fallback=False) is None


@pytest.mark.e2e
@pytest.mark.usefixtures("qtbot")
def test_get_plot_points_layer_allows_fallback_for_explicit_initialization(viewer, qtbot):
    points = viewer.add_points(
        np.array([[0, 0], [1, 1]]),
        properties={"label": np.array(["nose", "tail"], dtype=object)},
    )

    viewer.layers.selection.clear()

    manager = DummyTrajectoryLayerManager(
        viewer,
        plottable_layer=points,
        suggested_layer=points,
    )
    canvas = _make_canvas(viewer, qtbot, layer_manager=manager)

    assert canvas._get_plot_points_layer(allow_fallback=True) is points


@pytest.mark.e2e
@pytest.mark.usefixtures("qtbot")
def test_get_plot_points_layer_strict_returns_active_plottable_layer(viewer, qtbot):
    points = viewer.add_points(
        np.array([[0, 0], [1, 1]]),
        properties={"label": np.array(["nose", "tail"], dtype=object)},
    )

    manager = DummyTrajectoryLayerManager(
        viewer,
        plottable_layer=points,
        suggested_layer=None,
    )
    canvas = _make_canvas(viewer, qtbot, layer_manager=manager)

    _select_layer(viewer, points)

    result = canvas._get_plot_points_layer(allow_fallback=False)

    assert result is not None
    assert isinstance(result, type(points))
    assert result.name == points.name


@pytest.mark.e2e
@pytest.mark.usefixtures("qtbot")
def test_get_plot_points_layer_rejects_suggested_layer_not_in_viewer(viewer, qtbot):
    points = viewer.add_points(
        np.array([[0, 0], [1, 1]]),
        properties={"label": np.array(["nose", "tail"], dtype=object)},
    )

    manager = DummyTrajectoryLayerManager(
        viewer,
        plottable_layer=points,
        suggested_layer=points,
    )
    canvas = _make_canvas(viewer, qtbot, layer_manager=manager)

    viewer.layers.remove(points)

    assert canvas._get_plot_points_layer(allow_fallback=True) is None


@pytest.mark.e2e
@pytest.mark.usefixtures("qtbot")
def test_refresh_from_viewer_layers_strict_does_not_build_from_fallback_layer(viewer, qtbot, monkeypatch):
    points = viewer.add_points(
        np.array([[0, 0], [1, 1]]),
        properties={"label": np.array(["nose", "tail"], dtype=object)},
    )

    viewer.layers.selection.clear()

    manager = DummyTrajectoryLayerManager(
        viewer,
        plottable_layer=points,
        suggested_layer=points,
    )
    canvas = _make_canvas(viewer, qtbot, layer_manager=manager)

    def _fail_if_called(layer):
        raise AssertionError("Trajectory plot should not build from fallback layer in strict mode")

    monkeypatch.setattr(canvas, "_build_plot_state", _fail_if_called)

    canvas.refresh_from_viewer_layers(allow_fallback=False)

    assert canvas._plot_state is None
    assert canvas._plot_layer is None
    assert canvas._lines == {}


@pytest.mark.e2e
@pytest.mark.usefixtures("qtbot")
def test_refresh_from_viewer_layers_allows_fallback_for_explicit_initialization(viewer, qtbot, monkeypatch):
    points = viewer.add_points(
        np.array([[0, 0], [1, 1]]),
        properties={"label": np.array(["nose", "tail"], dtype=object)},
    )

    viewer.layers.selection.clear()

    manager = DummyTrajectoryLayerManager(
        viewer,
        plottable_layer=points,
        suggested_layer=points,
    )
    canvas = _make_canvas(viewer, qtbot, layer_manager=manager)

    calls = []

    def _fake_build_plot_state(layer):
        calls.append(layer)

        df = pd.DataFrame(index=[0, 1])
        state = TrajectoryPlotState(
            df=df,
            series=(),
            frame_min=0.0,
            frame_max=1.0,
            image_height=None,
        )
        return df, state

    monkeypatch.setattr(canvas, "_build_plot_state", _fake_build_plot_state)

    canvas.refresh_from_viewer_layers(allow_fallback=True)

    assert calls == [points]
    assert canvas._plot_state is not None
    assert canvas._plot_layer is points


@pytest.mark.e2e
@pytest.mark.usefixtures("qtbot")
def test_selected_line_keys_uses_strict_layer_resolution(viewer, qtbot, monkeypatch):
    canvas = _make_canvas(viewer, qtbot)

    calls = []

    def _fake_get_plot_points_layer(*, allow_fallback=False):
        calls.append(allow_fallback)
        return None

    monkeypatch.setattr(canvas, "_get_plot_points_layer", _fake_get_plot_points_layer)

    assert canvas._selected_line_keys_from_points_layer() is None
    assert calls == [False]


@pytest.mark.usefixtures("qtbot")
def test_the_plot_follows_the_viewer_through_the_bus_until_it_is_deleted(viewer, qtbot, monkeypatch):
    from qtpy.QtCore import QEvent
    from qtpy.QtWidgets import QApplication

    from napari_deeplabcut.events import FrameChanged, event_bus

    canvas = TrajectoryMatplotlibCanvas(viewer)  # not handed to qtbot: the test deletes it
    canvas._cancel_scheduled("initial_trajectory_refresh")
    refreshed, themed = [], []
    monkeypatch.setattr(canvas, "refresh_from_viewer_layers", lambda **kw: refreshed.append(kw))
    monkeypatch.setattr(canvas, "_apply_napari_theme", lambda: themed.append(viewer.theme))
    canvas.show()

    viewer.add_image(np.zeros((6, 8, 8)), name="frames")  # inserted, then handled by the manager
    assert refreshed and all(kw == {"allow_fallback": False} for kw in refreshed)
    assert canvas.slider.maximum() == 5  # the dims range: frames 0..5
    viewer.dims.set_current_step(0, 4)
    assert canvas._n == 4
    viewer.theme = "light" if viewer.theme != "light" else "dark"
    assert themed == [viewer.theme]

    bus = event_bus(viewer)
    canvas.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)  # processEvents() leaves these
    bus.publish(FrameChanged(step=(2,)))  # delivered to nobody: the plot is gone
    assert not [s for s in bus.subscriptions() if s.owner_ref is not None and s.owner_ref() is canvas]


# -----------------------------------------------------------------------------
# Plot properties and the frame axis
# -----------------------------------------------------------------------------
class _TrackingResults(DummyTrajectoryLayerManager):
    def is_tracking_result_layer(self, layer):
        return getattr(layer, "name", "") == "tracked"


def test_a_tracking_result_plots_its_features_and_keeps_extra_properties(viewer, qtbot):
    layer = viewer.add_points(
        np.array([[0, 1.0, 1.0], [1, 2.0, 2.0]]),
        features=pd.DataFrame({"label": ["snout", "snout"], "id": ["", ""]}),
        name="tracked",
    )
    canvas = _make_canvas(viewer, qtbot, layer_manager=_TrackingResults(viewer))
    props = canvas._plot_properties_for_layer(layer)
    assert list(props["label"]) == ["snout", "snout"] and list(props["id"]) == ["", ""]

    plain = viewer.add_points(np.array([[0, 1.0, 1.0]]), properties={"label": ["paw"]}, name="labels")
    assert list(canvas._plot_properties_for_layer(plain)["label"]) == ["paw"]


def test_the_plot_table_has_a_row_per_frame_and_a_column_per_marker(viewer, qtbot):
    canvas = _make_canvas(viewer, qtbot, layer_manager=DummyTrajectoryLayerManager(viewer))
    layer = viewer.add_points(
        np.array([[2, 1.0, 1.0], [5, 2.0, 2.0], [5, 3.0, 3.0], [5, 4.0, 4.0]]),
        properties={"label": ["nose", "nose", "tail", "tail"], "id": ["a", "a", "a", "a"]},
    )
    table = canvas._y_by_frame(layer, layer.properties)
    assert list(table.index) == [2.0, 5.0]
    assert list(table.columns) == [("a", "nose"), ("a", "tail")]
    np.testing.assert_array_equal(table[("a", "nose")].to_numpy(), [1.0, 2.0])
    np.testing.assert_array_equal(table[("a", "tail")].to_numpy(), [np.nan, 4.0])  # the last marker counts

    empty = viewer.add_points(np.empty((0, 3)), properties={"label": np.array([], dtype=str)})
    assert canvas._y_by_frame(empty, empty.properties).empty

    with pytest.raises(KeyError):  # not a keypoint layer
        canvas._y_by_frame(layer, {})


# -----------------------------------------------------------------------------
# The frames on screen, and showing/hiding the lines
# -----------------------------------------------------------------------------
def _with_frames(canvas, frame_min, frame_max, window):
    from types import SimpleNamespace

    canvas._plot_state = SimpleNamespace(frame_min=frame_min, frame_max=frame_max)
    canvas._window = window


@pytest.mark.parametrize(
    ("frames", "window", "frame", "expected"),
    [
        ((0, 100), 20, 50, (40, 60)),  # centred on the frame
        ((0, 100), 20, 3, (0, 20)),  # kept inside the data at its start
        ((0, 100), 20, 99, (80, 100)),  # and at its end
        ((0, 100), 500, 50, (-5, 105)),  # a window wider than the data shows all of it, padded
        ((0, 4), 50, 2, (-0.5, 4.5)),  # short data: half a frame of padding
        ((7, 7), 50, 7, (6.5, 7.5)),  # a single frame
    ],
)
def test_the_plot_shows_the_window_around_the_frame(viewer, qtbot, frames, window, frame, expected):
    canvas = _make_canvas(viewer, qtbot, layer_manager=DummyTrajectoryLayerManager(viewer))
    _with_frames(canvas, *frames, window)
    canvas._refresh_canvas(value=frame)
    np.testing.assert_allclose(canvas.ax.get_xlim(), expected)
    assert list(canvas.vline.get_xdata()) == [frame, frame]


def test_a_double_click_hides_then_shows_every_line(viewer, qtbot):
    from types import SimpleNamespace

    canvas = _make_canvas(viewer, qtbot, layer_manager=DummyTrajectoryLayerManager(viewer))
    (a,) = canvas.ax.plot([0, 1], [0, 1])
    (b,) = canvas.ax.plot([0, 1], [1, 0])
    canvas._lines = {("", "snout"): [a], ("", "paw"): [b]}
    canvas.on_doubleclick(SimpleNamespace(dblclick=False))
    assert a.get_visible() and b.get_visible()
    canvas.on_doubleclick(SimpleNamespace(dblclick=True))
    assert not a.get_visible() and not b.get_visible()
    canvas.on_doubleclick(SimpleNamespace(dblclick=True))
    assert a.get_visible() and b.get_visible()


def test_the_window_slider_is_capped_by_the_plotted_frames(viewer, qtbot):
    canvas = _make_canvas(viewer, qtbot, layer_manager=DummyTrajectoryLayerManager(viewer))
    _with_frames(canvas, 10, 40, 50)
    canvas.slider.setValue(50)
    canvas._update_slider_max()
    assert canvas.slider.maximum() == 30 and canvas._window == 30 and canvas.slider_value.text() == "30"
