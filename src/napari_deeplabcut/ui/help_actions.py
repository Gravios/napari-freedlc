"""The plugin's help: its buttons in Keypoint controls and its entries in napari's menus.

The buttons show the shortcuts, open the shortcut editor and start the tutorial. The
menus get Edit (undo, redo), File > Reload video frames, and in Help the tutorial, the
shortcuts and a debug report for bug reports.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from qtpy.QtGui import QAction
from qtpy.QtWidgets import QHBoxLayout, QPushButton, QWidget

from napari_deeplabcut.config.keybinds import install_global_points_keybindings
from napari_deeplabcut.napari_compat.window import main_window
from napari_deeplabcut.ui.debug_window import DebugTextWindow, make_issue_report_provider
from napari_deeplabcut.ui.dialogs import Shortcuts, Tutorial
from napari_deeplabcut.ui.edit_menu import install_edit_menu
from napari_deeplabcut.ui.errors import reports_errors
from napari_deeplabcut.ui.frame_reload import ACTION_TEXT as RELOAD_ACTION_TEXT
from napari_deeplabcut.ui.input_prefs_dialog import InputPreferencesDialog
from napari_deeplabcut.ui.video_picker import SWITCH_TEXT
from napari_deeplabcut.utils.debug import get_debug_recorder

logger = logging.getLogger(__name__)

#: the object name of File > Reload video frames, so it is added once per window
RELOAD_ACTION_NAME = "napari_freedlc_reload_frames"
SWITCH_ACTION_NAME = "napari_freedlc_switch_video"


class HelpActions:
    """The help buttons, the plugin's menu entries and the dialogs they open."""

    def __init__(self, viewer, *, parent: QWidget) -> None:
        self.viewer = viewer
        self._parent = parent
        self._debug_window: DebugTextWindow | None = None
        self.show_shortcuts_btn = QPushButton("View shortcuts")
        self.show_shortcuts_btn.clicked.connect(self.display_shortcuts)
        self.customize_shortcuts_btn = QPushButton("Customize shortcuts…")
        self.customize_shortcuts_btn.setToolTip("Rebind the plugin's keys, and save or share layouts")
        self.customize_shortcuts_btn.clicked.connect(self.display_input_preferences)
        self.tutorial_btn = QPushButton("Start tutorial")
        self.tutorial_btn.clicked.connect(self.start_tutorial)

    def buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()
        for button in (self.show_shortcuts_btn, self.customize_shortcuts_btn, self.tutorial_btn):
            row.addWidget(button)
        return row

    def start_tutorial(self) -> None:
        Tutorial(main_window(self.viewer)).show()

    def display_shortcuts(self) -> None:
        Shortcuts(main_window(self.viewer), viewer=self.viewer).show()

    def display_input_preferences(self) -> None:
        InputPreferencesDialog(main_window(self.viewer)).show()

    def show_debug_window(self) -> None:
        try:
            if self._debug_window is None:
                provider = make_issue_report_provider(viewer=self.viewer, recorder=get_debug_recorder(), log_limit=300)
                self._debug_window = DebugTextWindow(
                    title="napari-deeplabcut debug info",
                    text_provider=provider,
                    parent=self._parent,
                    initial_hint="Read-only diagnostics. Paste this into a bug report if needed.",
                )
                self._debug_window.finished.connect(lambda _result: setattr(self, "_debug_window", None))
            self._debug_window.show()
            self._debug_window.raise_()
            self._debug_window.activateWindow()
        except Exception:
            logger.debug("Failed to open debug window", exc_info=True)
            self.viewer.status = "Could not open debug window"

    def install_menus(
        self, *, reload_frames: Callable[[], bool], switch_video: Callable[[], None] | None = None
    ) -> None:
        """Add the plugin's entries to napari's menus (File > Switch video…, Reload video frames: once per window)."""
        install_edit_menu(self.viewer)  # Undo / Redo after File
        file_menu = self.viewer.window.file_menu
        if not any(action.objectName() == RELOAD_ACTION_NAME for action in file_menu.actions()):
            reload_action = QAction(RELOAD_ACTION_TEXT, file_menu)
            reload_action.setObjectName(RELOAD_ACTION_NAME)
            reload_action.setToolTip("Open the active workspace video again, with the frames extracted since")
            reload_action.triggered.connect(reports_errors(RELOAD_ACTION_TEXT, parent=self._parent)(reload_frames))
            file_menu.addSeparator()
            if switch_video is not None:
                switch_action = QAction(SWITCH_TEXT, file_menu)
                switch_action.setObjectName(SWITCH_ACTION_NAME)
                switch_action.setToolTip("Close the active workspace video and open another of its project's videos")
                switch_action.triggered.connect(reports_errors(SWITCH_TEXT, parent=self._parent)(switch_video))
                file_menu.addAction(switch_action)
            file_menu.addAction(reload_action)

        help_menu = self.viewer.window.help_menu
        help_menu.addSeparator()
        for text, slot, tip in (
            ("&Launch napari-dlc tutorial", self.start_tutorial, None),
            ("&Show napari-dlc shortcuts", self.display_shortcuts, None),
            ("&Generate napari-dlc log", self.show_debug_window, "Show a debug report with recent plugin logs"),
        ):
            action = QAction(text, self._parent)
            if tip:
                action.setToolTip(tip)
            action.triggered.connect(slot)
            help_menu.addAction(action)
        install_global_points_keybindings()
