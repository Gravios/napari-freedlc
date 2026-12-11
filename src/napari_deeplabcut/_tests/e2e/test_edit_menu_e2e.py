"""The Edit menu (ui/edit_menu.py), the keypoint layer controls without mode buttons, and
a workspace video opening with its labels layer active."""

from __future__ import annotations

from napari.layers import Points
from qtpy.QtWidgets import QFormLayout, QMenu

from napari_deeplabcut.core.edit_history import history_of
from napari_deeplabcut.events import unwrap
from napari_deeplabcut.napari_compat.window import layer_controls_of
from napari_deeplabcut.ui.edit_menu import EDIT_MENU_NAME, install_edit_menu

from ..workspace_utils import FRAMES, labels_long, make_workspace
from .test_mouse_scheme_e2e import MIDDLE, _mouse, _position_of


def _open(viewer, qtbot, folder):
    viewer.open(str(folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    qtbot.wait(10)  # let the opening settle: none of it is an edit
    return unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels"))


def _edit_menu(viewer):
    return viewer.window.main_menu.findChild(QMenu, EDIT_MENU_NAME)


def _items(menu):
    menu.aboutToShow.emit()  # as when it opens
    undo, redo = menu.actions()
    return undo, redo


def test_the_edit_menu_comes_after_file_once(viewer, keypoint_controls):
    menus = [action.menu() for action in viewer.window.main_menu.actions()]
    menu = _edit_menu(viewer)
    assert menus.index(menu) == menus.index(viewer.window.file_menu) + 1
    assert install_edit_menu(viewer) is menu  # a second install finds it
    assert sum(m is not None and m.objectName() == EDIT_MENU_NAME for m in menus) == 1


def test_undo_and_redo_from_the_menu(viewer, keypoint_controls, qtbot, tmp_path):
    layer = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))
    undo, redo = _items(_edit_menu(viewer))
    assert not undo.isEnabled() and not redo.isEnabled()  # opening is not an edit
    assert undo.text() == "&Undo\tCtrl+Z" and redo.text() == "&Redo\tCtrl+Shift+Z"

    viewer.dims.set_current_step(0, 0)  # the labeled frame
    before = len(layer.data)
    tail, _ = _position_of(layer, "tail")
    _mouse(layer, MIDDLE, tail)  # delete a marker
    qtbot.wait(1)
    undo, redo = _items(_edit_menu(viewer))
    assert undo.isEnabled() and not redo.isEnabled()

    undo.trigger()
    assert len(layer.data) == before and "Undo" in viewer.status
    undo, redo = _items(_edit_menu(viewer))
    assert not undo.isEnabled() and redo.isEnabled()

    redo.trigger()
    assert len(layer.data) == before - 1
    assert history_of(layer).can_undo


def test_the_menu_shows_rebound_keys(viewer, keypoint_controls, input_prefs):
    input_prefs.set_bindings({"edit.redo": ["Ctrl+Y"]})
    _, redo = _items(_edit_menu(viewer))
    assert redo.text() == "&Redo\tCtrl+Y"


def test_the_keypoint_layer_controls_have_no_mode_buttons(viewer, keypoint_controls, qtbot, tmp_path):
    layer = _open(viewer, qtbot, make_workspace(tmp_path, labels=labels_long(FRAMES[:1])))
    controls = layer_controls_of(viewer, layer)
    for name in ("delete_button", "addition_button", "select_button", "panzoom_button", "transform_button"):
        assert getattr(controls, name).isHidden(), name
    layout = controls.layout()
    row, role = layout.getLayoutPosition(controls.button_grid)
    assert role == QFormLayout.ItemRole.SpanningRole and not layout.isRowVisible(row)  # its spacing goes too


def test_a_video_with_proposals_opens_with_its_labels_layer_active(viewer, keypoint_controls, qtbot, tmp_path):
    folder = make_workspace(
        tmp_path, labels=labels_long(FRAMES[:1]), proposals=labels_long(FRAMES[2:4], likelihood=0.8)
    )
    labels = _open(viewer, qtbot, folder)
    names = [ly.name for ly in viewer.layers]
    assert names.index("clip-01 proposals") < names.index("clip-01 labels")  # drawn under the labels
    assert unwrap(viewer.layers.selection.active) is labels
