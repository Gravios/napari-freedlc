"""The input preferences dialog: key capture, conflicts, Reset/Unbind, layouts, applying."""

from __future__ import annotations

import pytest
from qtpy.QtCore import Qt
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import QDialogButtonBox, QInputDialog, QMessageBox

from napari_deeplabcut._tests.workspace_utils import open_labels_layer, workspace_from_wide
from napari_deeplabcut.config.input_prefs import Layout
from napari_deeplabcut.ui.input_prefs_dialog import InputPreferencesDialog, napari_to_qt, qt_to_napari


@pytest.fixture
def dialog(qtbot, input_prefs):
    dlg = InputPreferencesDialog(prefs=input_prefs)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
    qtbot.addWidget(dlg)
    return dlg


def _row(dialog, command_id):
    return next(row for row in dialog._rows if row.command.id == command_id)


def _apply_enabled(dialog) -> bool:
    return dialog.buttons.button(QDialogButtonBox.StandardButton.Apply).isEnabled()


@pytest.mark.parametrize(
    "qt_text, napari_key",
    [("PgUp", "PageUp"), ("Esc", "Escape"), ("Del", "Delete"), ("Shift+Right", "Shift+Right"), ("Ctrl+D", "Ctrl+D")],
)
def test_qt_and_napari_key_names_round_trip(qapp, qt_text, napari_key):
    assert qt_to_napari(QKeySequence(qt_text)) == napari_key
    assert qt_to_napari(napari_to_qt(napari_key)) == napari_key


def test_napari_cannot_bind_plus(qapp):
    with pytest.raises(ValueError):
        qt_to_napari(QKeySequence("+"))


def test_the_fields_show_the_current_keys_and_a_pressed_key_is_captured(dialog, qtbot, input_prefs):
    row = _row(dialog, "navigation.next_frame")
    assert row.keys() == ("D", "Space") and not _apply_enabled(dialog)
    row.slots[1].edit.setFocus()
    qtbot.keyClick(row.slots[1].edit, Qt.Key.Key_Right)
    assert row.keys() == ("D", "Right") and _apply_enabled(dialog)
    dialog.apply()
    assert input_prefs.overrides() == {"navigation.next_frame": ("D", "Right")} and not _apply_enabled(dialog)


def test_conflicts_and_napari_keys_are_tinted(dialog):
    next_keypoint = _row(dialog, "navigation.next_keypoint")
    assert "230, 160, 0" in next_keypoint.slots[1].edit.styleSheet()  # S: napari's select mode
    assert "napari" in next_keypoint.slots[1].edit.toolTip()
    next_frame = _row(dialog, "navigation.next_frame")
    next_frame.slots[0].set_key("M", notify=True)  # M already cycles label modes
    assert "220, 50, 47" in next_frame.slots[0].edit.styleSheet()
    assert "Change labeling mode" in next_frame.slots[0].edit.toolTip()
    assert "220, 50, 47" in _row(dialog, "annotation.cycle_label_mode").slots[0].edit.styleSheet()


def test_reset_restores_the_shipped_keys_and_then_unbinds(dialog):
    row = _row(dialog, "navigation.prev_frame")
    assert row.reset_button.text() == "Unbind"
    row.reset_button.click()
    assert row.keys() == () and row.reset_button.text() == "Reset"
    row.reset_button.click()
    assert row.keys() == ("A", "Ctrl+Space") and row.reset_button.text() == "Unbind"


def test_restore_defaults_and_cancel_leave_the_preferences_alone(dialog, input_prefs):
    input_prefs.set_bindings({"navigation.next_frame": ["F"]})
    dialog.load_current()
    assert _row(dialog, "navigation.next_frame").keys() == ("F",)
    dialog.buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).click()
    assert _row(dialog, "navigation.next_frame").keys() == ("D", "Space") and _apply_enabled(dialog)
    dialog.reject()
    assert input_prefs.overrides() == {"navigation.next_frame": ("F",)}


def test_layouts_save_load_rename_delete_and_travel_as_files(dialog, input_prefs, monkeypatch, tmp_path):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    _row(dialog, "navigation.next_frame").slots[0].set_key("F", notify=True)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Lefty", True))
    dialog.save_as_layout()
    assert input_prefs.layouts()["Lefty"].bindings == {"navigation.next_frame": ("F", "Space")}
    assert dialog.layout_combo.currentText() == "Lefty" and dialog.rename_button.isEnabled()

    dialog.restore_defaults()
    dialog.load_selected_layout()
    assert _row(dialog, "navigation.next_frame").keys() == ("F", "Space")

    path = tmp_path / "lefty.toml"
    dialog.export_layout_file(str(path))
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Righty", True))
    dialog.rename_layout()
    assert list(input_prefs.layouts()) == ["Righty"]
    dialog.delete_layout()
    assert input_prefs.layouts() == {} and dialog.layout_combo.currentText() == "Shipped defaults"
    assert not dialog.rename_button.isEnabled()

    dialog.import_layout_file(str(path))
    assert input_prefs.layouts()["Lefty"].bindings == {"navigation.next_frame": ("F", "Space")}


def test_importing_keys_for_unknown_commands_says_so(dialog, input_prefs, monkeypatch, tmp_path):
    told = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: told.append(a[2]))
    path = tmp_path / "future.toml"
    path.write_text('name = "Future"\n[bindings]\n"navigation.next_frame" = ["F"]\n"teleport.home" = ["T"]\n')
    dialog.import_layout_file(str(path))
    assert input_prefs.layouts()["Future"].bindings == {"navigation.next_frame": ("F",)}
    assert told and "teleport.home" in told[0]
    assert Layout  # the type the dialog stores


def test_keypoint_controls_open_the_dialog(keypoint_controls, qtbot, monkeypatch):
    opened = []
    monkeypatch.setattr(InputPreferencesDialog, "show", lambda self: opened.append(self))
    keypoint_controls.help.customize_shortcuts_btn.click()
    assert opened and isinstance(opened[0], InputPreferencesDialog)


def test_applying_moves_the_keys_of_open_layers_and_the_viewer(
    viewer, keypoint_controls, qtbot, tmp_path_factory, fake_keypoints, input_prefs
):
    from napari.utils.key_bindings import coerce_keybinding

    layer = open_labels_layer(viewer, workspace_from_wide(tmp_path_factory.mktemp("a"), fake_keypoints))
    qtbot.wait(50)
    d_key, f_key = coerce_keybinding("D"), coerce_keybinding("F")
    assert d_key in layer.keymap and d_key in viewer.keymap

    dialog = InputPreferencesDialog(prefs=input_prefs)
    qtbot.addWidget(dialog)
    _row(dialog, "navigation.next_frame").slots[0].set_key("F", notify=True)
    _row(dialog, "display.cycle_color_mode").set_keys(())  # F was this command's
    dialog.apply()
    assert d_key not in layer.keymap and d_key not in viewer.keymap
    assert f_key in layer.keymap and f_key in viewer.keymap

    viewer.layers.selection.active = layer
    viewer.dims.set_current_step(0, 0)
    next(layer.keymap[f_key](layer), None)  # press: one frame on
    assert viewer.dims.current_step[0] == 1


def test_mouse_rows_record_a_pressed_button_or_a_turned_wheel(dialog, qtbot, input_prefs):
    from qtpy.QtCore import QPoint, QPointF
    from qtpy.QtGui import QWheelEvent
    from qtpy.QtWidgets import QApplication

    add = _row(dialog, "mouse.add")
    assert add.slots[0].key() == "Alt+LeftButton" and add.slots[0].edit.text() == "Alt + Left button"
    qtbot.mouseClick(add.slots[0].edit, Qt.MouseButton.MiddleButton, Qt.KeyboardModifier.ShiftModifier)
    assert add.keys() == ("Shift+MiddleButton",) and _apply_enabled(dialog)

    zoom = _row(dialog, "wheel.zoom")
    edit = zoom.slots[1].edit  # its second chord: Meta+Wheel
    event = QWheelEvent(
        QPointF(5, 5),
        QPointF(edit.mapToGlobal(QPoint(5, 5))),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.AltModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(edit, event)
    assert zoom.keys() == ("Ctrl+Wheel", "Alt+Wheel")

    dialog.apply()
    assert input_prefs.resolve_pointer("Shift+MiddleButton") == "mouse.add"
    assert input_prefs.resolve_pointer("Alt+Wheel") == "wheel.zoom"


def test_a_mouse_chord_used_twice_is_tinted(dialog, qtbot):
    select = _row(dialog, "mouse.select")
    qtbot.mouseClick(select.slots[0].edit, Qt.MouseButton.RightButton)  # the move's chord
    assert "also bound to" in select.slots[0].edit.toolTip()
