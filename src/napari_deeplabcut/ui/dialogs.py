"""Common dialogs used in napari-deeplabcut.

NOTE: could be split into dialogs/tutorial.py, dialogs/shortcuts.py, dialogs/config_prompt.py, etc.
"""

# src/napari_deeplabcut/ui/dialogs.py
from __future__ import annotations

import html
from collections import defaultdict, namedtuple

from napari.layers import Points
from qtpy.QtCore import QPoint, Qt
from qtpy.QtGui import QPalette
from qtpy.QtWidgets import (
    QDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from napari_deeplabcut.config.keybinds import iter_shortcuts
from napari_deeplabcut.config.settings import get_overwrite_confirmation_enabled
from napari_deeplabcut.core.models import OverwriteConflictReport
from napari_deeplabcut.events import ActiveLayerChanged, KeybindingsChanged, app_bus, event_bus
from napari_deeplabcut.napari_compat.window import dock_of, docked_widgets
from napari_deeplabcut.ui.input_prefs_dialog import InputPreferencesDialog

# from napari_deeplabcut.core.dataframes import summarize_keypoint_conflicts

Tip = namedtuple("Tip", ["msg", "pos"])

# --------------------------------------------------------------------------------
# Keyboard shortcuts dialog, generated from the keybinding registry
# --------------------------------------------------------------------------------

_KEY_LABELS = {
    "Shift": "Shift",
    "Right": "→",
    "Left": "←",
    "Up": "↑",
    "Down": "↓",
    "Space": "Space",
    "Enter": "Enter",
    "Return": "Enter",
    "Backspace": "⌫",
    "Delete": "Del",
    "Escape": "Esc",
    "Ctrl": "Ctrl",
    "Alt": "Alt",
    "Meta": "Meta",
    "LeftButton": "Left button",
    "RightButton": "Right button",
    "MiddleButton": "Middle button",
    "Wheel": "Wheel",
}


def _split_key_sequence(seq: str) -> list[str]:
    """Convert a napari key like 'Shift+Right' (or the older 'Shift-Right') into display parts."""
    separator = "+" if "+" in seq.strip("+") else "-"
    parts = seq.split(separator) if len(seq) > 1 and separator in seq.strip(separator) else [seq]
    return [_KEY_LABELS.get(part, part) for part in parts]


def _scope_label(scope: str) -> str:
    if scope == "points-layer":
        return "Points layer"
    if scope == "global-points":
        return "All Points layers"
    if scope == "tracking-points-layer":
        return "Points layer + tracking widget"
    if scope == "mouse":
        return "Keypoint layer (mouse)"
    return scope


class KeycapLabel(QLabel):
    def __init__(self, text: str, parent=None):
        super().__init__(text, parent=parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            """
            QLabel {
                border: 1px solid palette(mid);
                border-radius: 4px;
                padding: 1px 5px;
                background: palette(base);
                font-weight: 600;
                min-width: 16px;
            }
            """
        )


class ShortcutKeysWidget(QWidget):
    def __init__(self, keys: tuple[str, ...], parent=None):
        super().__init__(parent=parent)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        for i, seq in enumerate(keys):
            if i > 0:
                sep = QLabel("/")
                layout.addWidget(sep)

            parts = _split_key_sequence(seq)
            for j, part in enumerate(parts):
                if j > 0:
                    plus = QLabel("+")
                    layout.addWidget(plus)

                layout.addWidget(KeycapLabel(part))

        layout.addStretch(1)


class ShortcutRow(QFrame):
    """One shortcut row that can be enabled/dimmed based on availability."""

    KEY_COL_WIDTH = 200

    def __init__(self, spec, parent=None):
        super().__init__(parent=parent)
        self.spec = spec

        self.setFrameShape(QFrame.Shape.NoFrame)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 4, 2, 4)
        layout.setSpacing(10)

        self.keys_widget = ShortcutKeysWidget(spec.keys)
        self.keys_widget.setFixedWidth(self.KEY_COL_WIDTH)
        self.keys_widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.title_label = QLabel(spec.description)
        self.title_label.setStyleSheet("font-weight: 600;")
        self.title_label.setWordWrap(False)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.title_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout.addWidget(self.keys_widget, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.title_label, 1, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self._opacity_effect = QGraphicsOpacityEffect(self)
        self._opacity_effect.setOpacity(1.0)
        self.setGraphicsEffect(self._opacity_effect)

    def set_available(self, available: bool, reason: str | None = None) -> None:
        """Dim row when unavailable and expose context via tooltip only."""
        self._opacity_effect.setOpacity(1.0 if available else 0.45)

        tooltip_parts = [self.spec.description, _scope_label(self.spec.scope)]

        if getattr(self.spec, "when", None):
            tooltip_parts.append(self.spec.when)

        if not available and reason:
            tooltip_parts.append(reason)

        tooltip = "\n".join(tooltip_parts)

        self.setToolTip(tooltip)
        self.title_label.setToolTip(tooltip)
        self.keys_widget.setToolTip(tooltip)


class Shortcuts(QDialog):
    def __init__(self, parent=None, *, viewer=None):
        super().__init__(parent=parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.viewer = viewer
        self._rows: list[ShortcutRow] = []

        self.setWindowTitle("Keyboard shortcuts")
        self.resize(720, 560)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        intro = QLabel("These shortcuts are generated from the napari-deeplabcut keybinding registry.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: palette(mid);")
        root.addWidget(intro)

        self.context_banner = QLabel("")
        self.context_banner.setTextFormat(Qt.TextFormat.RichText)
        self.context_banner.setWordWrap(True)
        self.context_banner.setStyleSheet(
            """
            QLabel {
                border: 1px solid palette(mid);
                border-radius: 8px;
                padding: 8px;
                background: palette(alternate-base);
            }
            """
        )
        root.addWidget(self.context_banner)

        # Scroll area for future scalability
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        root.addWidget(scroll, 1)

        self._scroll_container = QWidget()
        scroll.setWidget(self._scroll_container)

        self._content_layout = QVBoxLayout(self._scroll_container)
        self._content_layout.setContentsMargins(2, 2, 2, 2)
        self._content_layout.setSpacing(12)

        self._build_rows()
        self._refresh_availability()

        customize = QPushButton("Customize shortcuts…")
        customize.setToolTip("Rebind these keys, and save or share layouts")
        customize.clicked.connect(self._open_preferences)
        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(customize)
        root.addLayout(footer)

        # live updates: the keys change in the preferences, the active layer in the viewer
        app_bus().subscribe(KeybindingsChanged, self._rebuild_rows, owner=self)
        if self.viewer is not None:
            event_bus(self.viewer).subscribe(ActiveLayerChanged, self._refresh_availability, owner=self)

    def _open_preferences(self) -> None:
        InputPreferencesDialog(self).show()

    def _rebuild_rows(self, event=None) -> None:
        """The keys changed in the preferences: list the new ones."""
        while self._content_layout.count():
            item = self._content_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._rows = []
        self._build_rows()
        self._refresh_availability()

    def closeEvent(self, event):
        app_bus().cancel_owned(self)
        if self.viewer is not None:
            event_bus(self.viewer).cancel_owned(self)
        super().closeEvent(event)

    def _find_tracking_dock(self):
        if self.viewer is None:
            return None

        try:
            for _, widget in docked_widgets(self.viewer):
                if not hasattr(widget, "objectName"):
                    continue
                if widget.objectName() == "napari-deeplabcut-tracking-controls" or bool(
                    widget.property("ndlc_tracking_controls")
                ):
                    return dock_of(widget)
        except Exception:
            return None

        return None

    def _tracking_widget_is_open(self) -> bool:
        dock = self._find_tracking_dock()
        return dock is not None and dock.isVisible()

    def _build_rows(self) -> None:
        grouped = defaultdict(list)
        for spec in iter_shortcuts():
            grouped[spec.group].append(spec)

        for group_name in sorted(grouped):
            box = QGroupBox(group_name)
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(6, 14, 6, 4)
            box_layout.setSpacing(1)

            for spec in grouped[group_name]:
                row = ShortcutRow(spec)
                self._rows.append(row)
                box_layout.addWidget(row)

            self._content_layout.addWidget(box)

        self._content_layout.addStretch(1)

    def _active_layer(self):
        if self.viewer is None:
            return None
        try:
            return self.viewer.layers.selection.active
        except Exception:
            return None

    def _availability_for_spec(self, spec) -> tuple[bool, str | None]:
        """
        Return (available, reason) for a shortcut in the current viewer context.
        """
        if self.viewer is None:
            return False, "No viewer available."

        active = self._active_layer()
        active_is_points = isinstance(active, Points)

        if spec.scope == "points-layer" and not active_is_points:
            return False, "No active Points layer."

        if spec.scope == "tracking-points-layer":
            if not self._tracking_widget_is_open():
                return False, "Tracking widget is not open."
            if not active_is_points:
                return False, "No active Points layer."
            return True, None

        # Optional: support extra conditions later, e.g. multi-animal-only
        # if getattr(spec, "requires_multianimal", False):
        #     if not active_is_points or not self._is_multianimal(active):
        #         return False, "Only available for multi-animal Points layers."

        return True, None

    def _refresh_availability(self, event=None) -> None:
        active = self._active_layer()
        active_is_points = isinstance(active, Points)

        if self.viewer is None:
            self.context_banner.setText(
                "Showing all known shortcuts. Availability cannot be determined without a viewer context."
            )
        elif active_is_points:
            layer_name = html.escape(getattr(active, "name", "active layer"))
            self.context_banner.setText(
                f"Active Points layer: <b>{layer_name}</b>. "
                "Shortcuts specific to Points layers are currently available."
            )
        else:
            self.context_banner.setText("No active <b>Points</b> layer — some shortcuts are currently unavailable.")

        for row in self._rows:
            available, reason = self._availability_for_spec(row.spec)
            row.set_available(available, reason)


# --------------------------------------------------------------------------------------
# Tutorial dialog with a small set of tips for new users
# --------------------------------------------------------------------------------------


class Tutorial(QDialog):
    """Walkthrough window with a small set of tips."""

    def __init__(self, parent):
        super().__init__(parent=parent)
        self.setParent(parent)
        self.setWindowTitle("💡Tutorial")
        self.setModal(True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowOpacity(0.96)
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowCloseButtonHint)

        self._current_tip = -1
        self._tips = [
            Tip(
                "Load a folder of annotated data\n"
                "(and optionally a config file if labeling from scratch)\n"
                "from the menu File > Open File or Open Folder.\n"
                "Alternatively, files and folders of images can be dragged\n"
                "and dropped onto the main window.",
                (0.35, 0.15),
            ),
            Tip(
                "Data layers will be listed at the bottom left;\n"
                "their visibility can be toggled by clicking on the small eye icon.",
                (0.1, 0.65),
            ),
            Tip(
                "Corresponding layer controls can be found at the top left.\n"
                "Alt + left click adds the current keypoint, left click selects a marker,\n"
                "left drag selects, right drag moves, middle click deletes; Ctrl + left drag pans.\n"
                "The wheel picks the keypoint to label, Ctrl + wheel zooms; Ctrl+Z undoes, Ctrl+Shift+Z redoes.",
                (0.1, 0.2),
            ),
            Tip(
                "There are three keypoint labeling modes:\nthe key M can be used to cycle between them.",
                (0.65, 0.05),
            ),
            Tip(
                "When done labeling, save your data by selecting the Points layer\n"
                "and hitting Ctrl+S (or File > Save Selected Layer(s)...).",
                (0.1, 0.65),
            ),
            Tip(
                "Read more at <a href='https://github.com/DeepLabCut/napari-deeplabcut#usage'>napari-deeplabcut</a>",
                (0.4, 0.4),
            ),
        ]

        self.setStyleSheet(
            """
            QDialog {
                background: #1E1F26;
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 14px;
            }
            QLabel {
                color: #F5F7FF;
            }
            QLabel#messageLabel {
                background: #2A2D38;
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 12px;
                padding: 18px 20px;
                font-size: 14px;
                line-height: 1.45em;
            }
            QLabel#countLabel {
                color: #B8BED3;
                font-size: 12px;
                padding-left: 2px;
            }
            QPushButton {
                background: #34394A;
                color: white;
                border: 1px solid rgba(255, 255, 255, 0.10);
                border-radius: 8px;
                min-width: 30px;
                min-height: 30px;
                padding: 2px 8px;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #42485C;
            }
            QPushButton:pressed {
                background: #2D3140;
            }
            QPushButton:disabled {
                background: #262935;
                color: #7E859C;
                border: 1px solid rgba(255, 255, 255, 0.05);
            }
            """
        )

        vlayout = QVBoxLayout()
        vlayout.setContentsMargins(14, 14, 14, 12)
        vlayout.setSpacing(10)

        self.message = QLabel("Let's get started with a quick walkthrough!")
        self.message.setObjectName("messageLabel")
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self.message.setOpenExternalLinks(True)
        self.message.setMinimumWidth(360)
        self.message.setMaximumWidth(460)
        self.message.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        vlayout.addWidget(self.message)

        nav_layout = QHBoxLayout()
        nav_layout.setSpacing(6)

        self.prev_button = QPushButton("←")
        self.prev_button.clicked.connect(self.prev_tip)
        nav_layout.addWidget(self.prev_button)

        self.next_button = QPushButton("→")
        self.next_button.clicked.connect(self.next_tip)
        nav_layout.addWidget(self.next_button)

        nav_layout.addStretch(1)

        self.count = QLabel("")
        self.count.setObjectName("countLabel")

        footer = QHBoxLayout()
        footer.setContentsMargins(2, 0, 2, 0)
        footer.addWidget(self.count)
        footer.addStretch(1)
        footer.addLayout(nav_layout)

        vlayout.addLayout(footer)
        self.setLayout(vlayout)

        self.update_nav_buttons()

    def prev_tip(self):
        self._current_tip = (self._current_tip - 1) % len(self._tips)
        self.update_tip()
        self.update_nav_buttons()

    def next_tip(self):
        self._current_tip = (self._current_tip + 1) % len(self._tips)
        self.update_tip()
        self.update_nav_buttons()

    def update_tip(self):
        tip = self._tips[self._current_tip]
        msg = tip.msg
        self.message.setText(msg)
        self.count.setText(f"Tip {self._current_tip + 1} of {len(self._tips)}")
        self.adjustSize()

        xrel, yrel = tip.pos
        geom = self.parent().geometry()
        p = QPoint(
            int(geom.left() + geom.width() * xrel),
            int(geom.top() + geom.height() * yrel),
        )
        self.move(p)

    def update_nav_buttons(self):
        self.prev_button.setEnabled(self._current_tip > 0)
        self.next_button.setEnabled(self._current_tip < len(self._tips) - 1)


# --------------------------------------------------------------------------------
# Headless labeled data resolved to existing config.yaml project dialog
# --------------------------------------------------------------------------------
def _inverted_parent_bg_hex(widget: QWidget) -> str:
    """Return inverse of the parent widget background color as #RRGGBB."""
    ref = widget.parentWidget() or widget
    bg = ref.palette().color(QPalette.ColorRole.Window)
    inv_r = 255 - bg.red()
    inv_g = 255 - bg.green()
    inv_b = 255 - bg.blue()
    return f"#{inv_r:02x}{inv_g:02x}{inv_b:02x}"


# --------------------------------------------------------------------------------------
# Conflict resolution dialog for overwriting existing keypoints when saving annotations.
# --------------------------------------------------------------------------------------
def _conflict_summary_text(report: OverwriteConflictReport) -> str:
    n_deletions = int(getattr(report, "n_deletions", 0) or 0)
    n_overwrites = int(getattr(report, "n_overwrites", 0) or 0)

    if n_deletions and n_overwrites:
        return (
            "Saving will modify existing annotations in the destination file.<br><br>"
            "<b>Deletion warning:</b> Some keypoints will be deleted."
        )

    if n_deletions:
        return "Saving will delete existing keypoints from the destination file.<br><br>"

    return "Saving will overwrite existing keypoints in the destination file."


def _conflict_affected_text(report: OverwriteConflictReport) -> str:
    n_deletions = int(getattr(report, "n_deletions", 0) or 0)
    n_overwrites = int(getattr(report, "n_overwrites", 0) or 0)

    parts: list[str] = []

    if n_overwrites:
        parts.append(f"{n_overwrites} keypoint overwrite(s)")

    if n_deletions:
        parts.append(f"<b>{n_deletions} keypoint deletion(s)</b>")

    if not parts:
        parts.append("No keypoint changes")

    return f"{' and '.join(parts)} across {report.n_frames} frame(s)/image(s)."


class OverwriteConflictsDialog(QDialog):
    """
    Warning dialog listing keypoints that will be modified or deleted.

    Design goals:
    - compact initial size
    - no horizontal scrolling
    - conflict list clearly separated from summary/context
    - details show which frame/image and which keypoints conflict
    """

    def __init__(
        self,
        parent,
        *,
        title: str,
        summary: str,
        layer_text: str,
        dest_text: str,
        affected_text: str,
        details: str,
        details_label_text: str = "Conflicts (frame/image → keypoints):",
        confirm_button_text: str = "Overwrite",
        dangerous_default_cancel: bool = False,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setSizeGripEnabled(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        summary_label = QLabel(summary)
        summary_label.setWordWrap(True)
        summary_label.setTextFormat(Qt.TextFormat.RichText)
        summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        summary_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(summary_label)

        layer_label = QLabel(f"<b>Layer:</b> {layer_text}")
        layer_label.setWordWrap(True)
        layer_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layer_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(layer_label)

        dest_label = QLabel(f"<b>Destination:</b> {dest_text}")
        dest_label.setWordWrap(True)
        dest_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        dest_label.setToolTip(dest_text)
        dest_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(dest_label)

        affected_label = QLabel(f"<b>Affected:</b> {affected_text}")
        affected_label.setWordWrap(True)
        affected_label.setTextFormat(Qt.TextFormat.RichText)
        affected_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        affected_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(affected_label)

        details_label = QLabel(details_label_text)
        details_label.setWordWrap(True)
        details_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(details_label)

        separator = QFrame(self)
        separator.setFrameShape(QFrame.Shape.NoFrame)
        separator.setFixedHeight(1)
        separator.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        separator.setStyleSheet(f"background-color: {_inverted_parent_bg_hex(self)}; border: none;")
        layout.addWidget(separator)

        text = QPlainTextEdit(self)
        text.setReadOnly(True)
        text.setPlainText(details)
        text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        text.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        text.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        text.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        text.setCenterOnScroll(False)
        self.text = text

        fm = text.fontMetrics()
        line_h = fm.lineSpacing()
        text.setMinimumHeight(line_h * 5 + 16)
        text.setMaximumHeight(line_h * 14 + 24)

        layout.addWidget(text)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)

        self.overwrite_btn = QPushButton(confirm_button_text)
        self.overwrite_btn.clicked.connect(self.accept)

        if dangerous_default_cancel:
            self.cancel_btn.setDefault(True)
            self.cancel_btn.setAutoDefault(True)
            self.overwrite_btn.setDefault(False)
            self.overwrite_btn.setAutoDefault(False)
        else:
            self.overwrite_btn.setDefault(True)
            self.overwrite_btn.setAutoDefault(True)

        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.overwrite_btn)
        layout.addLayout(btn_row)

        self.adjustSize()

    @staticmethod
    def confirm(
        parent,
        *,
        summary: str,
        layer_text: str,
        dest_text: str,
        affected_text: str,
        details: str,
        title: str = "Overwrite warning",
        details_label_text: str = "Conflicts (frame/image → keypoints):",
        confirm_button_text: str = "Overwrite",
        dangerous_default_cancel: bool = False,
    ) -> bool:
        dlg = OverwriteConflictsDialog(
            parent,
            title=title,
            summary=summary,
            layer_text=layer_text,
            dest_text=dest_text,
            affected_text=affected_text,
            details=details,
            details_label_text=details_label_text,
            confirm_button_text=confirm_button_text,
            dangerous_default_cancel=dangerous_default_cancel,
        )
        return dlg.exec() == QDialog.DialogCode.Accepted


def maybe_confirm_overwrite(
    parent,
    report: OverwriteConflictReport,
) -> bool:
    if not report.has_conflicts:
        return True

    if not get_overwrite_confirmation_enabled():
        return True

    n_deletions = int(getattr(report, "n_deletions", 0) or 0)
    has_deletions = n_deletions > 0

    title = "Confirm keypoint deletions" if has_deletions else "Overwrite warning"

    confirm_button_text = "Save keypoints" if has_deletions else "Save (overwrite) keypoints"

    details_label_text = (
        "<i>Conflicts (frame/image → modified or deleted keypoints):</i>"
        if has_deletions
        else "<i>Conflicts (frame/image → keypoints):</i>"
    )

    return OverwriteConflictsDialog.confirm(
        parent,
        title=title,
        summary=_conflict_summary_text(report),
        layer_text=html.escape(report.layer_name or "Unknown layer"),
        dest_text=html.escape(report.destination_path or "Unknown destination"),
        affected_text=_conflict_affected_text(report),
        details=report.details_text,
        details_label_text=details_label_text,
        confirm_button_text=confirm_button_text,
        dangerous_default_cancel=has_deletions,
    )
