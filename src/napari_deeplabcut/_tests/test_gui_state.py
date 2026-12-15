"""GUI state of Keypoint controls: unsaved edits, closing, menus per layer, loop mode, frame."""

from types import SimpleNamespace

import numpy as np
from napari.layers import Points
from qtpy.QtWidgets import QMessageBox

from napari_deeplabcut._tests.workspace_utils import open_labels_layer, workspace_from_wide
from napari_deeplabcut.core import keypoints
from napari_deeplabcut.ui.layer_status import STATUS_REFRESH_MS


def _open(viewer, tmp_path_factory, df, name):
    """The labels layer of a workspace video holding ``df``'s labels."""
    folder = workspace_from_wide(tmp_path_factory.mktemp(name), df, video_id=f"video-{name}")
    return open_labels_layer(viewer, folder)


class _CloseEvent:
    def __init__(self):
        self.accepted = None

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.accepted = False

    def isAccepted(self):
        return bool(self.accepted)


def _answer_close(monkeypatch, answer):
    asked = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: asked.append(a[2]) or answer)
    return asked


def test_an_edit_after_saving_is_unsaved_again(
    viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints, monkeypatch
):
    layer = _open(viewer, tmp_path_factory, fake_keypoints, "a")
    qtbot.wait(50)
    monkeypatch.setattr(
        keypoint_controls._save_workflow,
        "save_layers",
        lambda selected=False: SimpleNamespace(saved=True, status_message=None, notes=()),
    )
    keypoint_controls._save_layers_dialog(selected=True)
    asked = _answer_close(monkeypatch, QMessageBox.StandardButton.No)
    event = _CloseEvent()
    keypoint_controls.on_close(event)
    assert not asked and event.accepted  # saved: no question

    layer.data = np.vstack([layer.data, [[0, 1.0, 1.0]]])  # moved/added after the save
    event = _CloseEvent()
    keypoint_controls.on_close(event)
    assert asked and event.accepted is False  # asked again; "No" keeps it open

    layer.properties = {**layer.properties, "label": np.roll(layer.properties["label"], 1)}
    keypoint_controls._save_layers_dialog(selected=True)
    asked.clear()
    keypoint_controls.on_close(_CloseEvent())
    assert not asked
    keypoint_controls.layer_manager.set_placeholder_config_decision_provider(keypoint_controls.config_merge_dialog)


def test_a_cancelled_close_keeps_the_config_merge_question(
    viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints, monkeypatch
):
    _open(viewer, tmp_path_factory, fake_keypoints, "a")
    qtbot.wait(50)
    manager = keypoint_controls.layer_manager
    _answer_close(monkeypatch, QMessageBox.StandardButton.No)
    keypoint_controls.on_close(_CloseEvent())
    assert manager._placeholder_config_decision_provider is keypoint_controls.config_merge_dialog

    _answer_close(monkeypatch, QMessageBox.StandardButton.Yes)
    keypoint_controls.on_close(_CloseEvent())
    assert manager._placeholder_config_decision_provider is None  # closing for real tears down
    manager.set_placeholder_config_decision_provider(keypoint_controls.config_merge_dialog)


def test_opening_a_layer_keeps_the_current_frame(viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints):
    _open(viewer, tmp_path_factory, fake_keypoints, "a")
    qtbot.wait(50)
    viewer.dims.set_current_step(0, 4)
    _open(viewer, tmp_path_factory, fake_keypoints, "b")
    qtbot.wait(50)
    assert viewer.dims.current_step[0] == 4


def test_loop_mode_holds_the_keypoint_on_a_layer_opened_later(
    viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints
):
    controls = keypoint_controls
    _open(viewer, tmp_path_factory, fake_keypoints, "a")
    qtbot.wait(50)
    controls.label_mode = keypoints.LabelMode.LOOP
    later = _open(viewer, tmp_path_factory, fake_keypoints.iloc[:0], "b")
    qtbot.wait(50)
    assert controls._keypoint_menu._locked

    viewer.layers.selection.active = later
    viewer.dims.set_current_step(0, 0)
    store = controls.get_layer_store(later)
    store.current_keypoint = store._keypoints[2]
    later.add(np.array([0, 1.0, 1.0]))
    qtbot.wait(50)
    assert viewer.dims.current_step[0] == 1 and store.current_keypoint == store._keypoints[2]

    controls.label_mode = keypoints.LabelMode.SEQUENTIAL
    assert not controls._keypoint_menu._locked


def test_one_keypoint_menu_follows_the_active_layer(viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints):
    controls = keypoint_controls
    a = _open(viewer, tmp_path_factory, fake_keypoints, "a")
    b = _open(viewer, tmp_path_factory, fake_keypoints, "b")
    qtbot.wait(50)
    menu = controls._keypoint_menu
    viewer.layers.selection.active = a
    qtbot.wait(20)
    assert menu.store is controls.get_layer_store(a) and not menu.isHidden()

    store_a = controls.get_layer_store(a)
    store_a.current_keypoint = store_a._keypoints[2]
    viewer.layers.selection.active = b
    qtbot.wait(20)
    assert menu.store is controls.get_layer_store(b)
    viewer.layers.selection.active = a  # each layer keeps its own keypoint, and the menu shows it
    qtbot.wait(20)
    assert store_a.current_keypoint == store_a._keypoints[2]
    assert menu.menus["label"].currentText() == store_a._keypoints[2].label

    viewer.layers.remove(a)
    qtbot.wait(50)
    assert controls._keypoint_menu is menu and menu.store is not store_a

    viewer.add_image(np.zeros((2, 4, 4)), name="not keypoints")
    qtbot.wait(20)
    assert menu.isHidden() and menu.store is None  # nothing to pick a keypoint for


def test_a_plain_points_layer_does_not_keep_the_controls_alive(
    viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints
):
    controls = keypoint_controls
    layer = _open(viewer, tmp_path_factory, fake_keypoints, "a")
    viewer.add_points(np.zeros((1, 3)), name="plain")
    qtbot.wait(50)
    viewer.layers.remove(layer)
    qtbot.wait(50)
    assert any(isinstance(ly, Points) for ly in viewer.layers)
    assert controls._keypoint_menu is None
    assert not controls._radio_box.isEnabled()


def test_previous_keypoint_from_outside_the_sequence_is_ignored(store):
    store.current_keypoint = keypoints.Keypoint("not-a-bodypart", "")
    store.prev_keypoint()  # used to raise ValueError
    assert store.current_keypoint.label == "not-a-bodypart"


def test_an_edit_refreshes_the_status_panel_once_for_the_active_layer_only(
    viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints, monkeypatch
):
    controls = keypoint_controls
    a = _open(viewer, tmp_path_factory, fake_keypoints.iloc[:0], "a")
    b = _open(viewer, tmp_path_factory, fake_keypoints, "b")
    viewer.layers.selection.active = a
    qtbot.wait(STATUS_REFRESH_MS * 3)
    refreshes = []
    monkeypatch.setattr(controls.layer_status, "refresh", lambda: refreshes.append(1))

    a.add(np.array([0, 1.0, 1.0]))  # data + properties + size events
    qtbot.wait(STATUS_REFRESH_MS * 3)
    assert len(refreshes) == 1

    refreshes.clear()
    b.data = b.data + 1.0  # an edit to a layer not shown
    qtbot.wait(STATUS_REFRESH_MS * 3)
    assert refreshes == []


def test_the_menu_hears_frames_and_only_its_layers_keypoint(
    viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints
):
    from napari_deeplabcut.events import FrameChanged, LayerEdited

    controls = keypoint_controls
    a = _open(viewer, tmp_path_factory, fake_keypoints, "a")
    b = _open(viewer, tmp_path_factory, fake_keypoints, "b")
    viewer.layers.selection.active = a
    qtbot.wait(50)
    menu = controls._keypoint_menu

    def owned_by(owner):
        return [s for s in controls.bus.subscriptions() if s.owner_ref and s.owner_ref() is owner]

    assert [s.event_type for s in owned_by(menu)] == [FrameChanged]
    first = owned_by(menu._binding)
    assert [s.event_type for s in first] == [LayerEdited]

    viewer.layers.selection.active = b  # rebinding ends the old layer's subscription
    qtbot.wait(20)
    assert not first[0].active and len(owned_by(menu._binding)) == 1

    viewer.layers.remove(a)
    viewer.layers.remove(b)  # the last keypoint layer: the menu goes, with its subscriptions
    qtbot.wait(50)
    assert controls._keypoint_menu is None and not owned_by(menu)


def test_only_edits_of_managed_keypoint_layers_need_saving(
    viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints
):
    controls = keypoint_controls
    keypoint_layer = _open(viewer, tmp_path_factory, fake_keypoints, "a")
    plain = viewer.add_points(np.zeros((2, 3)), name="plain")  # watched by the legend, not managed
    controls._is_saved = True
    plain.data = plain.data + 1.0
    plain.selected_data = {0}
    viewer.layers.selection.active = keypoint_layer
    keypoint_layer.selected_data = {0}  # a selection is not an edit
    assert controls._is_saved

    keypoint_layer.data = keypoint_layer.data + 1.0
    assert not controls._is_saved
