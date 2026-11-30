"""The input preferences dialog: rebind the plugin's shortcuts, save and share layouts.

Built from :func:`~napari_deeplabcut.config.input_prefs.input_preferences`, one row per
command (as in neurosuite-3's klusters Input page), so a new shortcut in
:mod:`~napari_deeplabcut.config.keybinds` appears here without changes to this file.

- Each row has two key fields; click one and press the key. ``✕`` clears a field.
- The row button reads **Reset** while the row differs from the shipped keys (press it
  to restore them) and **Unbind** while it matches them (press it to clear the row).
- A key used by two commands is tinted red; a key that replaces one of napari's own
  shortcuts on keypoint layers is tinted amber. The tooltip says which.
- **Layouts** are named sets of keys: *Load* fills the fields from one, *Save as…*
  stores the fields under a name, and *Import…* / *Export…* read and write them as
  TOML files for other machines. Layouts are stored when saved; the fields take
  effect on *Apply* or *OK*.
"""

from __future__ import annotations

import html
import logging
from collections import defaultdict
from pathlib import Path

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QKeySequenceEdit,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from napari_deeplabcut.config.chords import display_chord
from napari_deeplabcut.config.input_prefs import (
    MAX_KEYS_PER_COMMAND,
    InputPreferences,
    Layout,
    canonical_key,
    export_layout,
    import_layout,
    input_preferences,
)
from napari_deeplabcut.ui.chord_edit import ChordEdit

logger = logging.getLogger(__name__)

#: Qt's short key names that napari spells out, and back
_QT_TO_NAPARI = {
    "Return": "Enter",
    "Esc": "Escape",
    "Del": "Delete",
    "Ins": "Insert",
    "PgUp": "PageUp",
    "PgDown": "PageDown",
}
_NAPARI_TO_QT = {"PageUp": "PgUp", "PageDown": "PgDown"}
_DEFAULTS_ENTRY = "Shipped defaults"
_CONFLICT_STYLE = "background-color: rgba(220, 50, 47, 0.35);"
_NAPARI_STYLE = "background-color: rgba(230, 160, 0, 0.30);"
_INVALID_STYLE = "background-color: rgba(220, 50, 47, 0.35); text-decoration: line-through;"


def qt_to_napari(sequence: QKeySequence) -> str:
    """The napari key for the first combination of ``sequence`` ("" if empty).

    Raises:
        ValueError: if napari cannot bind it (``+`` and ``*``, which napari uses as syntax).
    """
    if sequence.isEmpty():
        return ""
    text = QKeySequence(sequence[0]).toString(QKeySequence.SequenceFormat.PortableText)
    *modifiers, key = text.split("+") if text != "+" else ["+"]
    return canonical_key("+".join([*modifiers, _QT_TO_NAPARI.get(key, key)]))


def napari_to_qt(key: str) -> QKeySequence:
    if not key:
        return QKeySequence()
    *modifiers, name = key.split("+")
    return QKeySequence("+".join([*modifiers, _NAPARI_TO_QT.get(name, name)]))


class KeySlot(QWidget):
    """One key field: press a key to set it, ``✕`` to clear it."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        self.edit = QKeySequenceEdit(self)
        self.edit.setFixedWidth(120)
        # one combination per field; with that, Qt reports the key as soon as it is pressed
        self.edit.setMaximumSequenceLength(1)
        self.edit.keySequenceChanged.connect(self._on_changed)
        self.clear_button = QToolButton(self)
        self.clear_button.setText("✕")
        self.clear_button.setToolTip("Clear this key")
        self.clear_button.setAutoRaise(True)
        self.clear_button.clicked.connect(lambda: self.set_key("", notify=True))
        layout.addWidget(self.edit)
        layout.addWidget(self.clear_button)

    def key(self) -> str:
        """The napari key, "" when empty; raises ValueError for a key napari cannot bind."""
        return qt_to_napari(self.edit.keySequence())

    def set_key(self, key: str, *, notify: bool = False) -> None:
        self.edit.blockSignals(True)
        self.edit.setKeySequence(napari_to_qt(key))
        self.edit.blockSignals(False)
        if notify:
            self.changed.emit()

    def mark(self, style: str, tooltip: str) -> None:
        self.edit.setStyleSheet(f"QKeySequenceEdit, QLineEdit {{ {style} }}" if style else "")
        self.edit.setToolTip(tooltip)

    def _on_changed(self, sequence: QKeySequence) -> None:
        self.changed.emit()


class PointerSlot(QWidget):
    """One mouse or wheel chord field: press a button (turn the wheel) on it to set it, ``✕`` to clear it.

    The same interface as :class:`KeySlot`, for a command of device ``"button"`` or ``"wheel"``.
    """

    changed = Signal()

    def __init__(self, device: str, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        self.edit = ChordEdit(device, self)
        self.edit.setFixedWidth(120)
        self.edit.chordChanged.connect(lambda _chord: self.changed.emit())
        self.clear_button = QToolButton(self)
        self.clear_button.setText("✕")
        self.clear_button.setToolTip("Clear this chord")
        self.clear_button.setAutoRaise(True)
        self.clear_button.clicked.connect(lambda: self.set_key("", notify=True))
        layout.addWidget(self.edit)
        layout.addWidget(self.clear_button)

    def key(self) -> str:
        return self.edit.chord()

    def set_key(self, key: str, *, notify: bool = False) -> None:
        self.edit.set_chord(key)
        if notify:
            self.changed.emit()

    def mark(self, style: str, tooltip: str) -> None:
        self.edit.setStyleSheet(f"QLineEdit {{ {style} }}" if style else "")
        self.edit.setToolTip(tooltip or self.edit.placeholderText())


class _Row:
    def __init__(self, command, slots, reset_button, label):
        self.command = command
        self.slots = slots
        self.reset_button = reset_button
        self.label = label

    def keys(self) -> tuple[str, ...]:
        out = []
        for slot in self.slots:
            try:
                key = slot.key()
            except ValueError:
                continue
            if key and key not in out:
                out.append(key)
        return tuple(out)

    def set_keys(self, keys) -> None:
        keys = list(keys)[: len(self.slots)]
        for i, slot in enumerate(self.slots):
            slot.set_key(keys[i] if i < len(keys) else "")


class InputPreferencesDialog(QDialog):
    """Rebind the plugin's keyboard shortcuts (see the module docstring)."""

    def __init__(self, parent=None, *, prefs: InputPreferences | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Keyboard shortcuts — preferences")
        self.resize(760, 640)
        self.prefs = prefs if prefs is not None else input_preferences()
        self._rows: list[_Row] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        intro = QLabel(
            "Click a field and press a key. Changes take effect on <b>Apply</b> or <b>OK</b>. "
            "Red: the key is used twice. Amber: it replaces one of napari's own shortcuts "
            "while a keypoint layer is selected."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)
        root.addLayout(self._build_layout_bar())

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # labels wrap instead
        body = QWidget(scroll)
        self._body_layout = QVBoxLayout(body)
        self._body_layout.setContentsMargins(2, 2, 2, 2)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)
        self._build_rows()

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Apply
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults,
            parent=self,
        )
        self.buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).setToolTip(
            "Fill every field with the shipped keys"
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Apply).setEnabled(False)
        self.buttons.accepted.connect(self._ok)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self.apply)
        self.buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self.restore_defaults)
        root.addWidget(self.buttons)

        self.load_current()

    # ------------------------------------------------------------------ building
    def _build_layout_bar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Layout:"))
        self.layout_combo = QComboBox(self)
        self.layout_combo.setMinimumWidth(180)
        self.layout_combo.currentIndexChanged.connect(self._update_layout_buttons)
        bar.addWidget(self.layout_combo)

        def button(text, tip, slot):
            b = QToolButton(self)
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            bar.addWidget(b)
            return b

        self.load_button = button("Load", "Fill the fields from the selected layout", self.load_selected_layout)
        self.save_as_button = button("Save as…", "Store the fields as a new layout", self.save_as_layout)
        self.rename_button = button("Rename…", "Rename the selected layout", self.rename_layout)
        self.delete_button = button("Delete", "Delete the selected layout", self.delete_layout)
        bar.addSpacing(12)
        self.import_button = button("Import…", "Add a layout from a .toml file", self.import_layout_file)
        self.export_button = button("Export…", "Write the fields as a layout .toml file", self.export_layout_file)
        bar.addStretch(1)
        self._refresh_layout_combo()
        return bar

    def _build_rows(self) -> None:
        # one grid for every group, so the key columns line up down the whole page
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(3)
        grid.setColumnStretch(0, 1)
        grouped = defaultdict(list)
        for command in self.prefs.commands():
            grouped[command.group].append(command)
        line = 0
        for group in sorted(grouped):
            heading = QLabel(f"<b>{html.escape(group)}</b>", self)
            heading.setContentsMargins(0, 10 if line else 0, 0, 2)
            grid.addWidget(heading, line, 0, 1, 2 + MAX_KEYS_PER_COMMAND)
            line += 1
            for command in grouped[group]:
                text = html.escape(command.label)
                if command.when:
                    text += f"<br><span style='color: gray; font-size: small'>{html.escape(command.when)}</span>"
                label = QLabel(text, self)
                label.setWordWrap(True)
                label.setToolTip(f"{command.id}" + (f" — {command.when}" if command.when else ""))
                grid.addWidget(label, line, 0)
                slots = []
                for slot_index in range(MAX_KEYS_PER_COMMAND):
                    slot = KeySlot(self) if command.device == "key" else PointerSlot(command.device, self)
                    slot.changed.connect(self._on_edit)
                    grid.addWidget(slot, line, 1 + slot_index)
                    slots.append(slot)
                reset = QPushButton("Reset", self)
                reset.setFixedWidth(72)
                grid.addWidget(reset, line, 1 + MAX_KEYS_PER_COMMAND)
                row = _Row(command, slots, reset, label)
                reset.clicked.connect(lambda _=False, r=row: self._reset_or_unbind(r))
                self._rows.append(row)
                line += 1
        self._body_layout.addLayout(grid)
        self._body_layout.addStretch(1)

    # -------------------------------------------------------------- the fields
    def bindings(self) -> dict[str, tuple[str, ...]]:
        """The keys in the fields, command id -> keys."""
        return {row.command.id: row.keys() for row in self._rows}

    def set_bindings(self, bindings) -> None:
        for row in self._rows:
            row.set_keys(bindings.get(row.command.id, row.command.default_keys))
        self._on_edit()

    def load_current(self) -> None:
        self.set_bindings(self.prefs.effective_bindings())
        self.buttons.button(QDialogButtonBox.StandardButton.Apply).setEnabled(False)

    def restore_defaults(self) -> None:
        self.set_bindings({})

    def apply(self) -> None:
        self.prefs.set_bindings(self.bindings())
        self.load_current()  # the stored form: deduplicated, unbindable keys dropped

    def _ok(self) -> None:
        self.apply()
        self.accept()

    def _reset_or_unbind(self, row: _Row) -> None:
        row.set_keys(() if row.keys() == row.command.default_keys else row.command.default_keys)
        self._on_edit()

    def _on_edit(self) -> None:
        self.buttons.button(QDialogButtonBox.StandardButton.Apply).setEnabled(
            self.prefs.diff_from_defaults(self.bindings()) != self.prefs.overrides()
        )
        self._refresh_marks()

    def _refresh_marks(self) -> None:
        bindings = self.bindings()
        conflicts = self.prefs.conflicts(bindings)
        labels = {command.id: command.label for command in self.prefs.commands()}
        for row in self._rows:
            at_default = row.keys() == row.command.default_keys
            if not at_default:
                row.reset_button.setText("Reset")
                shipped = " / ".join(display_chord(key) for key in row.command.default_keys) or "no key"
                row.reset_button.setToolTip(f"Restore the shipped keys ({shipped}). Press again to unbind.")
                row.reset_button.setEnabled(True)
            elif row.command.default_keys:
                row.reset_button.setText("Unbind")
                row.reset_button.setToolTip("These are the shipped keys. Press to leave the command without a key.")
                row.reset_button.setEnabled(True)
            else:
                row.reset_button.setText("Reset")
                row.reset_button.setToolTip("The command ships without a key.")
                row.reset_button.setEnabled(False)
            for slot in row.slots:
                try:
                    key = slot.key()
                except ValueError:
                    slot.mark(_INVALID_STYLE, "napari cannot bind this key; it is ignored.")
                    continue
                if not key:
                    slot.mark("", "")
                elif key in conflicts:
                    others = [labels[c] for c in conflicts[key] if c != row.command.id]
                    slot.mark(
                        _CONFLICT_STYLE,
                        f"{display_chord(key)} is also bound to: {', '.join(others)}. Only one will get it.",
                    )
                elif uses := self.prefs.napari_uses(key):
                    slot.mark(_NAPARI_STYLE, f"Replaces on keypoint layers: {'; '.join(uses)}")
                else:
                    slot.mark("", "")

    # ------------------------------------------------------------------ layouts
    def _selected_layout(self) -> Layout | None:
        name = self.layout_combo.currentData()
        return self.prefs.layouts().get(name) if name else None

    def _refresh_layout_combo(self, select: str | None = None) -> None:
        self.layout_combo.blockSignals(True)
        self.layout_combo.clear()
        self.layout_combo.addItem(_DEFAULTS_ENTRY, None)
        for name, layout in sorted(self.prefs.layouts().items()):
            self.layout_combo.addItem(name, name)
            if layout.description:
                self.layout_combo.setItemData(
                    self.layout_combo.count() - 1, layout.description, Qt.ItemDataRole.ToolTipRole
                )
        if select is not None:
            index = self.layout_combo.findData(select)
            self.layout_combo.setCurrentIndex(max(index, 0))
        self.layout_combo.blockSignals(False)
        self._update_layout_buttons()

    def _update_layout_buttons(self) -> None:
        user = self._selected_layout() is not None
        self.rename_button.setEnabled(user)
        self.delete_button.setEnabled(user)

    def load_selected_layout(self) -> None:
        layout = self._selected_layout()
        self.set_bindings(layout.bindings if layout is not None else {})

    def save_as_layout(self) -> None:
        name, ok = QInputDialog.getText(self, "Save layout", "Name of the new layout:")
        name = name.strip()
        if not ok or not name:
            return
        if name in self.prefs.layouts() and not self._confirm(f"Replace the layout {name!r}?"):
            return
        self.prefs.save_layout(Layout(name=name, bindings=self.bindings()))
        self._refresh_layout_combo(select=name)

    def rename_layout(self) -> None:
        layout = self._selected_layout()
        if layout is None:
            return
        name, ok = QInputDialog.getText(self, "Rename layout", "New name:", text=layout.name)
        name = name.strip()
        if not ok or not name or name == layout.name:
            return
        try:
            self.prefs.rename_layout(layout.name, name)
        except ValueError as err:
            QMessageBox.warning(self, "Rename layout", str(err))
            return
        self._refresh_layout_combo(select=name)

    def delete_layout(self) -> None:
        layout = self._selected_layout()
        if layout is not None and self._confirm(f"Delete the layout {layout.name!r}?"):
            self.prefs.delete_layout(layout.name)
            self._refresh_layout_combo()

    def import_layout_file(self, path: str | None = None) -> None:
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Import layout", "", "Keymap layouts (*.toml)")
        if not path:
            return
        try:
            layout = import_layout(path)
        except ValueError as err:
            QMessageBox.warning(self, "Import layout", str(err))
            return
        unknown = sorted(set(layout.bindings) - {command.id for command in self.prefs.commands()})
        if layout.name in self.prefs.layouts() and not self._confirm(f"Replace the layout {layout.name!r}?"):
            return
        self.prefs.save_layout(layout)
        self._refresh_layout_combo(select=layout.name)
        if unknown:
            QMessageBox.information(
                self, "Import layout", "Skipped keys for commands this version does not have: " + ", ".join(unknown)
            )

    def export_layout_file(self, path: str | None = None) -> None:
        selected = self._selected_layout()
        name = selected.name if selected is not None else "My shortcuts"
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Export layout", f"{name}.toml", "Keymap layouts (*.toml)")
        if not path:
            return
        layout = Layout(name=name, bindings=self.prefs.diff_from_defaults(self.bindings()))
        try:
            export_layout(layout, Path(path))
        except OSError as err:
            QMessageBox.warning(self, "Export layout", str(err))

    def _confirm(self, question: str) -> bool:
        return QMessageBox.question(self, self.windowTitle(), question) == QMessageBox.StandardButton.Yes
