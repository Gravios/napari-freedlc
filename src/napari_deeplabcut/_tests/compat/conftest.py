from __future__ import annotations

from types import SimpleNamespace

import pytest
from qtpy.QtWidgets import (
    QFormLayout,
    QLabel,
    QLineEdit,
    QWidget,
)


class DummyDropdown(QWidget):
    """Simple QWidget-based dropdown stand-in for QFormLayout.addRow()."""

    def __init__(self, colormaps, parent=None):
        super().__init__(parent)
        self.colormaps = colormaps
        self.updated_to = None

    def update_to(self, value):
        self.updated_to = value


@pytest.fixture
def dropdown_cls():
    return DummyDropdown


@pytest.fixture
def plt_module():
    # minimal matplotlib-like object for compat function
    return SimpleNamespace(colormaps=["viridis", "magma", "plasma"])


class _FaceColorControl:
    def __init__(self):
        self.face_color_edit = QLineEdit()
        self.face_color_label = QLabel("face")


class _BorderColorControl:
    def __init__(self):
        self.border_color_edit = QLineEdit()
        self.border_color_edit_label = QLabel("border")


class DummyPointControls(QWidget):
    def __init__(self):
        super().__init__()
        self._layout = QFormLayout(self)
        self.setLayout(self._layout)

        self._face_color_control = _FaceColorControl()
        self._border_color_control = _BorderColorControl()

    def layout(self):
        return self._layout


@pytest.fixture
def ui_env(qtbot):
    """
    Minimal viewer/layer environment for apply_points_layer_ui_tweaks().
    Uses real Qt widgets and a tiny viewer-shaped object.
    """
    layer = object()

    point_controls = DummyPointControls()
    qtbot.addWidget(point_controls)

    dock_layer_controls = SimpleNamespace(widget=lambda: SimpleNamespace(widgets={layer: point_controls}))
    viewer = SimpleNamespace(window=SimpleNamespace(_qt_viewer=SimpleNamespace(dockLayerControls=dock_layer_controls)))

    layer_obj = SimpleNamespace(metadata={"colormap_name": "magma"})

    plt_module = SimpleNamespace(colormaps=["viridis", "magma", "plasma"])

    return SimpleNamespace(
        viewer=viewer,
        layer_key=layer,
        layer_obj=layer_obj,
        point_controls=point_controls,
        dropdown_cls=DummyDropdown,
        plt_module=plt_module,
    )
