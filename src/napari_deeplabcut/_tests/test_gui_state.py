"""GUI state of Keypoint controls: unsaved edits, closing, menus per layer, loop mode, frame."""

from types import SimpleNamespace

import numpy as np
from napari.layers import Points
from qtpy.QtWidgets import QMessageBox

from napari_deeplabcut.core import keypoints


def _open(viewer, tmp_path_factory, df, name):
    path = str(tmp_path_factory.mktemp(name) / f"{name}.h5")
    df.to_hdf(path, key="data")
    return viewer.open(path, plugin="napari-deeplabcut")[0]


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
        lambda selected=False: SimpleNamespace(saved=True, status_message=None),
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
    keypoint_controls.layer_manager.set_placeholder_config_decision_provider(keypoint_controls)


def test_a_cancelled_close_keeps_the_config_merge_question(
    viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints, monkeypatch
):
    _open(viewer, tmp_path_factory, fake_keypoints, "a")
    qtbot.wait(50)
    manager = keypoint_controls.layer_manager
    _answer_close(monkeypatch, QMessageBox.StandardButton.No)
    keypoint_controls.on_close(_CloseEvent())
    assert manager._placeholder_config_decision_provider is keypoint_controls

    _answer_close(monkeypatch, QMessageBox.StandardButton.Yes)
    keypoint_controls.on_close(_CloseEvent())
    assert manager._placeholder_config_decision_provider is None  # closing for real tears down
    manager.set_placeholder_config_decision_provider(keypoint_controls)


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
    assert all(menu._locked for menu in controls._menus)

    viewer.layers.selection.active = later
    viewer.dims.set_current_step(0, 0)
    store = controls.get_layer_store(later)
    store.current_keypoint = store._keypoints[2]
    later.add(np.array([0, 1.0, 1.0]))
    qtbot.wait(50)
    assert viewer.dims.current_step[0] == 1 and store.current_keypoint == store._keypoints[2]

    controls.label_mode = keypoints.LabelMode.SEQUENTIAL
    assert not any(menu._locked for menu in controls._menus)


def test_a_removed_layer_takes_its_menu_and_the_others_keep_theirs(
    viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints
):
    controls = keypoint_controls
    a = _open(viewer, tmp_path_factory, fake_keypoints, "a")
    b = _open(viewer, tmp_path_factory, fake_keypoints, "b")
    c = _open(viewer, tmp_path_factory, fake_keypoints, "c")
    qtbot.wait(50)
    assert len(controls._menus) == 3
    menu_c = controls._menus[controls._layer_to_menu[c]]

    viewer.layers.remove(a)
    qtbot.wait(50)
    assert len(controls._menus) == 2 and a not in controls._layer_to_menu
    assert controls._menus[controls._layer_to_menu[c]] is menu_c  # indices follow the removal
    assert controls._menus[controls._layer_to_menu[b]].store.layer is b
    viewer.layers.selection.active = c
    qtbot.wait(20)
    assert not menu_c.isHidden() and controls._menus[controls._layer_to_menu[b]].isHidden()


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
    assert controls._menus == [] and controls._layer_to_menu == {}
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
    qtbot.wait(controls.STATUS_REFRESH_MS * 3)
    refreshes = []
    monkeypatch.setattr(controls, "_refresh_layer_status_panel", lambda: refreshes.append(1))

    a.add(np.array([0, 1.0, 1.0]))  # data + properties + size events
    qtbot.wait(controls.STATUS_REFRESH_MS * 3)
    assert len(refreshes) == 1

    refreshes.clear()
    b.data = b.data + 1.0  # an edit to a layer not shown
    qtbot.wait(controls.STATUS_REFRESH_MS * 3)
    assert refreshes == []


def test_a_removed_layers_menu_stops_hearing_frame_changes_at_once(
    viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints, monkeypatch
):
    from napari_deeplabcut.events import FrameChanged
    from napari_deeplabcut.ui.labels_and_dropdown import KeypointsDropdownMenu

    resets = []
    original = KeypointsDropdownMenu.smart_reset

    def recording(menu, event=None):  # patched before the menus exist, so subscriptions bind to it
        resets.append(menu)
        return original(menu, event)

    monkeypatch.setattr(KeypointsDropdownMenu, "smart_reset", recording)
    controls = keypoint_controls
    a = _open(viewer, tmp_path_factory, fake_keypoints, "a")
    b = _open(viewer, tmp_path_factory, fake_keypoints, "b")
    qtbot.wait(50)
    menu_a = controls._menus[controls._layer_to_menu[a]]
    menu_b = controls._menus[controls._layer_to_menu[b]]
    # the menu hears frames (from Keypoint controls) and its layer's chosen keypoint (its own)
    owned = [s for s in controls.bus.subscriptions() if s.owner_ref and s.owner_ref() is menu_a]
    assert sorted(s.event_type.__name__ for s in owned) == ["FrameChanged", "LayerEdited"]
    owned = [s for s in owned if s.event_type is FrameChanged]

    resets.clear()
    viewer.dims.set_current_step(0, 1)
    assert menu_a in resets and menu_b in resets  # both hear frames

    viewer.layers.remove(a)  # its menu is only scheduled for deletion
    resets.clear()
    viewer.dims.set_current_step(0, 2)
    assert menu_a not in resets and menu_b in resets and not owned[0].active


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
