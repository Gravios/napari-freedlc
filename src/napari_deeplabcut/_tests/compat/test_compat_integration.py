"""Integration/smoke tests for napari API compatibility code.
Validate the overrides and monkeypatches don't crash and have the intended effect on napari layers"""
# src/napari_deeplabcut/_tests/compat/test_compat_integration.py

from __future__ import annotations

import numpy as np

from napari_deeplabcut.napari_compat import apply_points_layer_ui_tweaks, install_add_wrapper
from napari_deeplabcut.napari_compat.window import layer_controls_of


def _get_point_controls(viewer, layer):
    return layer_controls_of(viewer, layer)


def test_apply_points_layer_ui_tweaks_smoke_real_viewer(viewer, qtbot, dropdown_cls, plt_module):
    """Smoke test against a real napari viewer + real Points controls.

    This should fail if napari's private control wiring changed in a way that
    breaks our compat layer for supported versions.
    """
    layer = viewer.add_points(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        features={"label": ["a", "b"], "id": [1, 2]},
    )
    layer.metadata["colormap_name"] = "magma"

    # Ensure this layer is the active one so napari builds/shows its controls.
    viewer.layers.selection.active = layer

    qtbot.waitUntil(
        lambda: layer_controls_of(viewer, layer) is not None,
        timeout=3000,
    )

    point_controls = _get_point_controls(viewer, layer)
    before_rows = point_controls.layout().rowCount()

    selector = apply_points_layer_ui_tweaks(
        viewer,
        layer,
        dropdown_cls=dropdown_cls,
        plt_module=plt_module,
    )

    # True smoke-test expectation:
    # on supported napari versions, we expect the compat hook to really wire in.
    assert selector is not None
    assert selector.updated_to == "magma"
    assert point_controls.layout().rowCount() == before_rows + 1

    # These are the real private widgets our compat layer is supposed to hide.
    assert point_controls._face_color_control.face_color_edit.isHidden()
    assert point_controls._face_color_control.face_color_label.isHidden()
    assert point_controls._border_color_control.border_color_edit.isHidden()
    assert point_controls._border_color_control.border_color_edit_label.isHidden()


def test_install_add_wrapper_smoke_real_points_layer(viewer):
    """Smoke test that method rebinding works on a real napari Points layer."""
    layer = viewer.add_points(np.array([[0.0, 0.0]]))

    calls = []

    def add_impl(*args, **kwargs):
        calls.append((args, kwargs))
        return "added"

    def schedule_recolor(layer_obj):
        calls.append(layer_obj)

    install_add_wrapper(layer, add_impl=add_impl, schedule_recolor=schedule_recolor)

    # Bound method really installed on a real layer
    assert layer.add.__self__ is layer

    payload = np.array([[1.0, 2.0]])
    result = layer.add(payload, source="smoke-test")

    assert result == "added"

    add_args, add_kwargs = calls[0]
    np.testing.assert_array_equal(add_args[0], payload)
    assert add_kwargs == {"source": "smoke-test"}

    assert calls[1] is layer


def test_apply_points_layer_ui_tweaks_real_dropdown(qtbot):
    from types import SimpleNamespace

    import matplotlib.pyplot as plt
    from qtpy.QtWidgets import QFormLayout, QLabel, QLineEdit, QWidget

    from napari_deeplabcut.ui.labels_and_dropdown import DropdownMenu

    class FaceColorControl:
        def __init__(self):
            self.face_color_edit = QLineEdit()
            self.face_color_label = QLabel("face")

    class BorderColorControl:
        def __init__(self):
            self.border_color_edit = QLineEdit()
            self.border_color_edit_label = QLabel("border")

    class PointControls(QWidget):
        def __init__(self):
            super().__init__()
            self._layout = QFormLayout(self)
            self.setLayout(self._layout)
            self._face_color_control = FaceColorControl()
            self._border_color_control = BorderColorControl()

        def layout(self):
            return self._layout

    class DummyLayer:
        def __init__(self):
            self.metadata = {"colormap_name": "magma"}

    layer = DummyLayer()

    point_controls = PointControls()
    qtbot.addWidget(point_controls)

    dock_layer_controls = SimpleNamespace(widget=lambda: SimpleNamespace(widgets={layer: point_controls}))
    viewer = SimpleNamespace(window=SimpleNamespace(_qt_viewer=SimpleNamespace(dockLayerControls=dock_layer_controls)))

    selector = apply_points_layer_ui_tweaks(viewer, layer, dropdown_cls=DropdownMenu, plt_module=plt)
    assert selector is not None

    assert point_controls._face_color_control.face_color_edit.isHidden()
    assert point_controls._face_color_control.face_color_label.isHidden()
    assert point_controls._border_color_control.border_color_edit.isHidden()
    assert point_controls._border_color_control.border_color_edit_label.isHidden()
