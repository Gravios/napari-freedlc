"""Main widget and controls for napari-deeplabcut, including the tutorial and shortcuts windows.

What belongs here: the keypoint controls' UI (color and label modes, menus and help
actions, widget visibility) and its wiring to the rest of the plugin. Everything else
lives in its own module:

- layer setup, sessions and what to refresh: ``core/layer_lifecycle`` (the manager);
- saving: ``ui/ui_dialogs/save.py`` (PointsLayerSaveWorkflow);
- the mouse and keys: ``ui/mouse_scheme.py``, ``config/keybinds.py``, ``config/input_prefs.py``;
- napari internals: ``napari_compat``.

Qt wiring: child widgets and controllers of KeypointControls; owned timers
(``OwnedTimersMixin``) rather than ``QTimer.singleShot``; plain Qt connections for Qt
objects, and the event bus (with an owner) for everything else, so cleanup is explicit
only for non-Qt resources. New tests go in ``_tests/ui`` or ``_tests/e2e``.
"""

# src/napari_deeplabcut/_widgets.py
from __future__ import annotations

import logging
import weakref
from copy import deepcopy
from datetime import datetime
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from napari.layers import Image, Points
from qtpy.QtCore import QSettings, QSignalBlocker, Qt
from qtpy.QtGui import QAction
from qtpy.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from napari_deeplabcut.core.workspace_annotations import LABELS_FILE, PROPOSALS_FILE, pop_save_notes
from napari_deeplabcut.core.workspace_layers import workspace_annotation_of

from .config import settings
from .config.keybinds import (
    install_global_points_keybindings,
)
from .core import io, keypoints
from .core.config_sync import (
    load_point_size_from_config,
    resolve_config_path_from_layer,
    save_point_size_to_config,
)
from .core.edit_history import viewer_history
from .core.layer_lifecycle import (
    PlaceholderConfigAction,
    PointsLayerSetupRequest,
    get_or_create_layer_manager,
)
from .core.layer_versioning import mark_layer_presentation_changed
from .core.layers import (
    PointsInteractionEvent,
    PointsInteractionObserver,
    compute_label_progress,
    get_first_points_layer,
    get_points_layer_with_tables,
    get_uniform_point_size,
    infer_folder_display_name,
    set_uniform_point_size,
)
from .core.metadata import (
    read_points_meta,
)
from .core.trails import TrailsController
from .core.video_sessions import install_video_sessions
from .events import (
    DEFAULT_LAYER_KINDS,
    ActiveLayerChanged,
    FrameChanged,
    ImageLayerAdopted,
    KeypointLayerAdded,
    KeypointLayerRemoved,
    KeypointLayersMerged,
    LabelProgressChanged,
    LayerEdited,
    SessionConflict,
    TracksLayerRemoved,
    VideoContextChanged,
    VideoLayerAvailability,
    event_bus,
    unwrap,
)
from .napari_compat import (
    apply_points_layer_ui_tweaks,
    patch_color_manager_guess_continuous,
)
from .napari_compat.window import main_window, qt_viewer
from .ui.base_widget import ViewerSingletonWidget
from .ui.color_scheme_display import ColorSchemePanel
from .ui.cropping import (
    build_video_action_menu,
    handle_apply_crop_toggled,
    run_extract_current_frame,
    run_store_crop_coordinates,
    update_video_panel_context,
)
from .ui.debug_window import DebugTextWindow, make_issue_report_provider
from .ui.dialogs import Shortcuts, Tutorial
from .ui.edit_menu import install_edit_menu
from .ui.errors import reports_errors
from .ui.fdlc_panel import FdlcPanel
from .ui.frame_reload import ACTION_TEXT as RELOAD_ACTION_TEXT
from .ui.frame_reload import reload_video_frames
from .ui.input_prefs_dialog import InputPreferencesDialog
from .ui.labels_and_dropdown import (
    DropdownMenu,
    KeypointsDropdownMenu,
)
from .ui.layer_input import install_layer_input, install_viewer_input
from .ui.layer_stats import LayerStatusPanel
from .ui.plots.trajectory import TrajectoryMatplotlibCanvas
from .ui.skeleton_overlay import SkeletonOverlay
from .ui.ui_dialogs.save import PointsLayerSaveWorkflow
from .utils.debug import get_debug_recorder, install_debug_recorder, log_timing

logger = logging.getLogger(__name__)


#: the object name of File > Reload video frames (one per window)
RELOAD_ACTION_NAME = "napari_freedlc_reload_frames"


class KeypointControls(ViewerSingletonWidget):
    def __init__(self, napari_viewer):
        if not self._singleton_prepare_init(napari_viewer=napari_viewer):
            return

        super().__init__()
        self._singleton_finalize_init()
        self.viewer = self.canonical_viewer(napari_viewer)

        # Monkey-patch napari continuous variable type guess
        patch_color_manager_guess_continuous()
        self._is_saved = False

        # Layer lifecycle manager
        self.layer_manager = get_or_create_layer_manager(self.viewer)
        self.layer_manager.set_placeholder_config_decision_provider(self)
        self.bus = event_bus(self.viewer)
        ## Debug ##
        self._debug_recorder = install_debug_recorder()
        self._debug_window = None
        ###########
        status_bar = main_window(self.viewer).statusBar()
        self.last_saved_label = QLabel("")
        self.last_saved_label.hide()
        status_bar.addPermanentWidget(self.last_saved_label)

        self._color_mode = keypoints.ColorMode.default()
        self._label_mode = keypoints.LabelMode.default()

        # Intercept close event if data were not saved
        qt_win = main_window(self.viewer)
        orig_close_event = qt_win.closeEvent

        # Wrap event without overriding the original
        # for future-proofing
        def _close_event(event):
            self.on_close(event)
            points_inter = getattr(self, "_points_interactions", None)
            if points_inter is not None:
                points_inter.close()
            # if accepted, call original
            if event.isAccepted():
                orig_close_event(event)

        qt_win.closeEvent = _close_event

        # Storage for extra image metadata that are relevant to other layers.
        # These are updated anytime images are added to the Viewer
        # and passed on to the other layers upon creation.
        # Storage for layers requiring recoloring
        self._recolor_pending = set()

        # Add some more controls
        self._layout = QVBoxLayout(self)
        # one keypoint menu, bound to the active keypoint layer's store (made with the first layer)
        self._keypoint_menu: KeypointsDropdownMenu | None = None

        self._video_group = build_video_action_menu(
            on_extract_frame=self._extract_single_frame,
            on_store_crop=self._store_crop_coordinates,
        )
        self.video_widget = self.viewer.window.add_dock_widget(self._video_group, name="video", area="right")
        self.video_widget.setVisible(False)
        self._video_group.export_labels_cb.toggled.connect(lambda _checked: self._refresh_video_panel_context())
        self._video_group.apply_crop_cb.toggled.connect(self._on_apply_crop_toggled)
        self._subscribe_to_events()
        # QTimer.singleShot(0, self._refresh_video_panel_context)
        self._schedule_once("startup_video_panel_refresh", 0, self._refresh_video_panel_context)

        # form helper display
        self._keypoint_mapping_button = None
        self._load_superkeypoints_action = None
        help_buttons = self._form_help_buttons()
        self._layout.addLayout(help_buttons)
        # a FreeDLC workspace video: label the frame on screen with the project's model
        self.fdlc_panel = FdlcPanel(self.viewer, parent=self)
        self._layout.addWidget(self.fdlc_panel)

        grid = QGridLayout()

        self._confirm_overwrite_cb = QCheckBox("Warn on overwrite", parent=self)
        self._confirm_overwrite_cb.setToolTip(
            "When enabled, saving a layer that would overwrite existing keypoints will show a confirmation dialog."
        )
        self._confirm_overwrite_cb.setChecked(settings.get_overwrite_confirmation_enabled())
        self._confirm_overwrite_cb.stateChanged.connect(self._toggle_overwrite_confirmation)

        self._trail_cb = QCheckBox("Show trails", parent=self)
        self._trail_cb.setToolTip("Show the trails for each keypoint over time, in the main video viewer")
        self._trail_cb.setChecked(False)
        self._trail_cb.setEnabled(False)
        self._trail_cb.stateChanged.connect(self._on_show_trails_toggled)
        self._trails_controller = TrailsController(
            self.viewer,
            managed_points_layers_getter=self.layer_manager.managed_points_layers,
            color_mode_getter=lambda: self.color_mode,
            resolved_cycle_getter=self._resolved_cycle_for_layer,
        )

        self._mpl_docked = False

        self._traj_mpl_canvas = TrajectoryMatplotlibCanvas(
            self.viewer,
            layer_manager=self.layer_manager,
            get_color_mode=lambda: self.color_mode,
        )
        self._show_traj_plot_cb = QCheckBox("Show trajectories", parent=self)
        self._show_traj_plot_cb.setToolTip("Toggle to see trajectories in a t-y plot outside of the main video viewer")
        self._show_traj_plot_cb.stateChanged.connect(self._show_traj_canvas)
        self._show_traj_plot_cb.setChecked(False)
        self._show_traj_plot_cb.setEnabled(False)
        self._view_scheme_cb = QCheckBox("Show color scheme", parent=self)
        install_video_sessions(self.viewer)  # one owner per open workspace video (core/video_sessions.py)
        self._skeleton_overlay = SkeletonOverlay(self.viewer)
        self._skeleton_cb = QCheckBox("Show skeleton", parent=self)
        self._skeleton_cb.setToolTip(
            "Join the markers on the frame shown by the project's skeleton (its pairs of bodyparts), "
            "so swapped markers show as crossed lines"
        )
        self._skeleton_cb.toggled.connect(self._skeleton_overlay.set_shown)

        def _skeleton_deleted() -> None:  # the skeleton layer was deleted by hand
            with QSignalBlocker(self._skeleton_cb):
                self._skeleton_cb.setChecked(False)

        self._skeleton_overlay.on_hidden = _skeleton_deleted

        grid.addWidget(self._confirm_overwrite_cb, 0, 0)
        grid.addWidget(self._show_traj_plot_cb, 1, 0)
        grid.addWidget(self._trail_cb, 2, 0)
        grid.addWidget(self._view_scheme_cb, 3, 0)
        grid.addWidget(self._skeleton_cb, 4, 0)

        # UX / status panel (folder, progress, point size)
        self._layer_status_panel = LayerStatusPanel(self, viewer=self.viewer)
        self._layer_status_panel.point_size_changed.connect(self._on_active_points_size_changed)
        self._layer_status_panel.point_size_commit_requested.connect(self._commit_active_points_size_to_config)
        self._layout.addWidget(self._layer_status_panel)

        self._layout.addLayout(grid)

        # form buttons for selection of annotation mode
        self._radio_box, self._radio_group = self._form_mode_radio_buttons()
        self._radio_box.setEnabled(False)

        # form color scheme display + color mode selector
        self._color_grp, self._color_mode_selector = self._form_color_mode_selector()
        self._color_grp.setEnabled(False)

        # Color scheme display panel
        self._color_scheme_panel = ColorSchemePanel(
            viewer=self.viewer,
            get_color_mode=lambda: self.color_mode,
            get_header_model=self.layer_manager.get_header_model_from_metadata,
            parent=self,
        )
        self._color_scheme_display = self.viewer.window.add_dock_widget(
            self._color_scheme_panel,
            name="Color scheme reference",
            area="left",
        )
        self._view_scheme_cb.setChecked(True)
        self._view_scheme_cb.toggled.connect(self._show_color_scheme)
        self._show_color_scheme()
        # self._color_scheme_panel.display.added.connect(
        #     lambda w: w.part_label.clicked.connect(self._on_color_scheme_label_clicked),
        # )

        self._points_interactions = PointsInteractionObserver(
            self.viewer,
            self._on_points_interaction,
            debounce_ms=0,
            watch_content=False,
        )
        self._points_interactions.install()

        self._save_workflow = PointsLayerSaveWorkflow(
            parent=self,
            viewer=self.viewer,
            layer_manager=self.layer_manager,
            trails_controller=self._trails_controller,
            trail_checkbox_getter=lambda: self._trail_cb.isChecked(),
            resolve_config_path_for_layer=self._resolve_config_path_for_layer,
            current_project_path_getter=lambda: self.layer_manager.project_path,
            current_image_meta_getter=lambda: self.layer_manager.image_meta,
            logger=logger,
        )
        ### UI setup ends here

        # Modes init
        self.color_mode = self._color_mode
        self.label_mode = self._label_mode

        # Substitute default menu action with custom one
        for action in self.viewer.window.file_menu.actions()[::-1]:
            action_name = action.text().lower()
            if "save selected layer" in action_name:
                action.triggered.disconnect()
                action.triggered.connect(
                    reports_errors("Save selected layer", parent=self)(lambda: self._save_layers_dialog(selected=True))
                )
            elif "save all layers" in action_name:
                self.viewer.window.file_menu.removeAction(action)

        self._add_plugin_actions()

        # Hide some unused viewer buttons
        # NOTE (future) do we truly want to disable these ? Tracking util may need to create new points layers
        viewer_widget = qt_viewer(self.viewer)  # napari has no public API for its buttons
        viewer_widget.viewerButtons.rollDimsButton.hide()
        viewer_widget.viewerButtons.transposeDimsButton.hide()
        viewer_widget.layerButtons.newLabelsButton.setDisabled(True)

        # Slightly delay docking so it is shown underneath the KeypointsControls widget
        # NOTE we may want to switch to timers owned by the widget instead of fire-and-forget
        # QTimer.singleShot(10, self.silently_dock_canvas)
        self._schedule_once("startup_dock_canvas", 10, self.silently_dock_canvas)

        # If layers already exist (user loaded data before opening this widget),
        # adopt them so keypoint controls take ownership immediately.
        # QTimer.singleShot(0, self._adopt_existing_layers)
        self.layer_manager.schedule_initial_adoption()

        # Refresh layers stats widget
        # QTimer.singleShot(0, self._refresh_layer_status_panel)
        self._schedule_once("initial_layer_status_refresh", 0, self._refresh_layer_status_panel)

    @cached_property
    def settings(self):
        return QSettings()

    def _flush_recolor_pending(self) -> None:
        pending = tuple(self._recolor_pending)
        self._recolor_pending.clear()
        for layer in pending:
            try:
                if layer not in self.viewer.layers:
                    continue
                self._apply_points_coloring_from_metadata(layer)
            except RuntimeError:
                logger.debug("Skipping recolor for deleted/tearing-down layer", exc_info=True)
            except Exception:
                logger.debug("Failed deferred recolor", exc_info=True)

    def cycle_through_label_modes(self, *args):
        self.label_mode = next(keypoints.LabelMode)

    def cycle_through_color_modes(self, *args):
        if self._active_layer_is_multianimal() or self.color_mode != str(keypoints.ColorMode.BODYPART):
            self.color_mode = next(keypoints.ColorMode)

    @property
    def label_mode(self):
        return str(self._label_mode)

    @label_mode.setter
    def label_mode(self, mode: str | keypoints.LabelMode):
        self._label_mode = keypoints.LabelMode(mode)
        self.viewer.status = self.label_mode
        mode_ = str(mode).lower()
        if self._keypoint_menu is not None:
            self._keypoint_menu._locked = self._label_mode is keypoints.LabelMode.LOOP
        for btn in self._radio_group.buttons():
            if btn.text().lower() == mode_:
                btn.setChecked(True)
                break

    @property
    def color_mode(self):
        return str(self._color_mode)

    @color_mode.setter
    def color_mode(self, mode: str | keypoints.ColorMode):
        self._color_mode = keypoints.ColorMode(mode)

        for layer in list(self.layer_manager.managed_points_layers()):
            if isinstance(layer, Points) and layer.metadata:
                self._apply_points_coloring_from_metadata(layer)

        for btn in self._color_mode_selector.buttons():
            if btn.text().lower() == str(mode).lower():
                btn.setChecked(True)
                break

        traj_canvas = self._safe_get_traj_canvas()
        if traj_canvas is not None:
            try:
                traj_canvas.refresh_from_viewer_layers(allow_fallback=True)
            except Exception:
                logger.debug("Failed to refresh trajectory plot after color mode change", exc_info=True)

        self._update_color_scheme()
        self._trails_controller.on_points_visual_inputs_changed(checkbox_checked=self._trail_cb.isChecked())

    def _active_layer_is_multianimal(self) -> bool:
        """Returns: whether the active layer is a multi-animal points layer"""
        for layer in self.viewer.layers.selection:
            if self.layer_manager.is_multianimal(layer):
                return True

        return False

    def _on_session_conflict_detected(self, reason: str) -> None:
        # opened without blocking: this comes while napari is still inserting the layer
        box = QMessageBox(QMessageBox.Icon.Warning, "A labeled data folder is already loaded!", reason, parent=self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _show_debug_window(self) -> None:
        try:
            if self._debug_window is None:
                provider = make_issue_report_provider(
                    viewer=self.viewer,
                    recorder=get_debug_recorder(),
                    log_limit=300,
                )
                self._debug_window = DebugTextWindow(
                    title="napari-deeplabcut debug info",
                    text_provider=provider,
                    parent=self,
                    initial_hint="Read-only diagnostics. Paste this into a bug report if needed.",
                )
                self._debug_window.finished.connect(lambda _result: setattr(self, "_debug_window", None))

            self._debug_window.show()
            self._debug_window.raise_()
            self._debug_window.activateWindow()

        except Exception:
            logger.debug("Failed to open debug window", exc_info=True)
            self.viewer.status = "Could not open debug window"

    # ######################## #
    # Layer setup core methods #
    # ######################## #
    def resolve_placeholder_config_action(
        self,
        *,
        placeholder_layer: Points,
        managed_layers: tuple[Points, ...],
        added_keypoints: tuple[str, ...],
        message: str,
    ) -> PlaceholderConfigAction:
        """Ask the user how to handle insertion of a config placeholder layer."""

        # If there are no actually new keypoints, apply silently to current.
        if not added_keypoints:
            return PlaceholderConfigAction.APPLY_TO_CURRENT

        title = "New keypoints found in config"

        keypoints_text = ", ".join(added_keypoints)
        intro = f"The loaded config adds new keypoint{'s' if len(added_keypoints) > 1 else ''}: {keypoints_text}."

        body = (
            "\n\nChoose how to handle this:\n\n"
            "• Apply to current\n"
            "  Update the current keypoints layer with the config,\n"
            "  keep the current layer visible,\n"
            "  and remove the temporary placeholder layer.\n\n"
            "• Keep both\n"
            "  Keep the current layer unchanged\n"
            "  and keep the new layer as a separate layer.\n\n"
            "• Cancel\n"
            "  Discard the temporary placeholder layer and make no changes.\n"
        )

        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setWindowTitle(title)
        msg.setText(intro + body)

        apply_btn = msg.addButton("Apply to current", QMessageBox.ButtonRole.AcceptRole)
        keep_both_btn = msg.addButton("Keep both", QMessageBox.ButtonRole.ActionRole)
        msg.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)

        msg.setDefaultButton(apply_btn)
        msg.exec()

        clicked = msg.clickedButton()
        if clicked is apply_btn:
            return PlaceholderConfigAction.APPLY_TO_CURRENT
        if clicked is keep_both_btn:
            return PlaceholderConfigAction.KEEP_AS_SEPARATE_LAYER

        return PlaceholderConfigAction.CANCEL

    def _on_points_layers_merged_requested(self, layers: tuple[Points, ...]) -> None:
        """Refresh widget-owned UI after manager merged placeholder config into managed layers."""
        try:
            # Refresh the keypoint menu after header/bodypart changes.
            if self._keypoint_menu is not None:
                try:
                    self._keypoint_menu._map_individuals_to_bodyparts()
                    self._keypoint_menu._update_items()
                except Exception:
                    logger.debug("Failed to refresh the keypoint menu after config merge", exc_info=True)

            # Re-apply presentation metadata to affected layers.
            for layer in layers:
                try:
                    self._apply_points_coloring_from_metadata(layer)
                except Exception:
                    logger.debug(
                        "Failed to re-apply points coloring after merge for layer=%r",
                        getattr(layer, "name", layer),
                        exc_info=True,
                    )

            self._update_color_scheme()
            self._trails_controller.on_points_visual_inputs_changed(checkbox_checked=self._trail_cb.isChecked())
            self._refresh_layer_status_panel()

        except Exception:
            logger.debug("Failed to refresh widget state after merged points update", exc_info=True)

    @staticmethod
    def get_layer_controls(layer: Points) -> KeypointControls | None:
        return keypoints.controls_of(layer)

    @staticmethod
    def get_layer_store(layer: Points) -> keypoints.KeypointStore | None:
        return keypoints.store_of(layer)

    # ------------------------------------------------------------------ #
    # UI-only hooks used by LayerLifecycleManager                        #
    # ------------------------------------------------------------------ #

    def _set_points_controls_enabled(self, enabled: bool) -> None:
        self._radio_box.setEnabled(enabled)
        self._color_grp.setEnabled(enabled)
        self._trail_cb.setEnabled(enabled)
        self._show_traj_plot_cb.setEnabled(enabled)

    def _complete_points_layer_ui_setup(self, layer: Points, store: keypoints.KeypointStore) -> None:
        """UI-only completion after lifecycle manager finished points setup."""
        if layer.metadata.get("tables", ""):
            self._keypoint_mapping_button.show()

        selector = apply_points_layer_ui_tweaks(self.viewer, layer, dropdown_cls=DropdownMenu, plt_module=plt)
        if selector is not None:
            try:
                selector.currentTextChanged.connect(self._update_colormap)
            except Exception:
                pass

        self._apply_points_coloring_from_metadata(layer)
        self._trails_controller.on_points_layer_added_or_rewired(checkbox_checked=self._trail_cb.isChecked())

        self._ensure_keypoint_menu()
        self._sync_dropdown_visibility()

        self._set_points_controls_enabled(True)
        self._update_color_scheme()
        logger.debug(
            "Setup points layer=%r metadata_keys=%s",
            getattr(layer, "name", layer),
            sorted((layer.metadata or {}).keys()),
        )

    def _sync_current_active_layer_state(self) -> None:
        """
        Ensure sync after adding a layer.
        This prevents partial initialization states where the sync called on layer selection
        never fires since loading a layer is not considered a selection change, but the new layer is already active.
        """
        try:
            active = self.viewer.layers.selection.active
        except Exception:
            active = None

        if active is None:
            return

        try:
            self.on_active_layer_change(SimpleNamespace(value=active))
            logger.debug(
                "Synced active layer state after setup for layer=%r",
                getattr(active, "name", active),
            )
        except Exception:
            logger.debug(
                "Failed to sync current active layer state for layer=%r",
                getattr(active, "name", active),
                exc_info=True,
            )

    def _on_points_layer_setup_requested(self, req: PointsLayerSetupRequest) -> None:
        layer = req.layer
        store = req.store

        try:
            resources = self.layer_manager.attach_points_layer_runtime(
                layer=layer,
                store=store,
                controls=self,
                resolve_layer_by_id=self.layer_manager.resolve_live_layer,
                get_label_mode=lambda: self._label_mode,
                schedule_recolor=self._schedule_recolor,
                existing_resources=req.existing_resources,
                install_input=install_layer_input,
                install_viewer_input=install_viewer_input,
            )
            req.runtime_resources = resources

            keypoints.bind_controls(layer, self)

            if self.layer_manager.managed_points_count() == 1 and self.layer_manager.is_multianimal(layer):
                self._color_mode = keypoints.ColorMode.INDIVIDUAL
                for btn in self._color_mode_selector.buttons():
                    if btn.text().lower() == str(self._color_mode).lower():
                        btn.setChecked(True)
                        break

            self._maybe_initialize_layer_point_size_from_config(layer)
            self._complete_points_layer_ui_setup(layer, store)
            self._sync_current_active_layer_state()

        except Exception:
            logger.debug(
                "Failed to complete points layer setup for layer=%r",
                getattr(layer, "name", layer),
                exc_info=True,
            )

    def _on_video_widget_visibility_requested(self, visible: bool) -> None:
        try:
            self.video_widget.setVisible(bool(visible))
        except Exception:
            logger.debug("Failed to update video widget visibility", exc_info=True)

    def _on_points_layer_removed_requested(self, layer: Points, remaining_points_layers: int) -> None:
        self._on_points_layer_removed_ui(layer, remaining_points_layers=remaining_points_layers)

    def _on_tracks_layer_removed_requested(self, layer) -> None:
        try:
            was_trails = self._trails_controller.on_tracks_layer_removed(layer)
        except Exception:
            logger.debug("Failed to process tracks layer removal", exc_info=True)
            return

        if was_trails:
            with QSignalBlocker(self._trail_cb):
                self._trail_cb.setChecked(False)

    def _on_points_layer_removed_ui(self, layer: Points, *, remaining_points_layers: int) -> None:
        """UI-only cleanup after lifecycle manager removed a managed Points layer."""
        with log_timing(
            logger,
            f"_on_points_layer_removed_ui total layer={getattr(layer, 'name', layer)!r}",
            threshold_ms=0.01,
        ):
            with log_timing(
                logger,
                "color scheme update after points removal",
                threshold_ms=0.01,
            ):
                self._update_color_scheme()

            with log_timing(
                logger,
                f"trails_controller.on_points_layer_removed layer={getattr(layer, 'name', layer)!r}",
                threshold_ms=0.01,
            ):
                self._trails_controller.on_points_layer_removed(layer)

            menu = self._keypoint_menu
            if menu is not None and menu.store is not None and menu.store.maybe_layer() is unwrap(layer):
                menu.bind(None)  # until another keypoint layer is active
                menu.hide()
            self._sync_dropdown_visibility()

            if remaining_points_layers == 0:
                with log_timing(
                    logger,
                    "points menu teardown",
                    threshold_ms=0.01,
                ):
                    if self._keypoint_menu is not None:
                        self._drop_menu(self._keypoint_menu)
                        self._keypoint_menu = None

                self._set_points_controls_enabled(False)
                self.last_saved_label.hide()

    def _schedule_recolor(self, layer: Points) -> None:
        if not hasattr(self, "_recolor_pending"):
            self._recolor_pending = set()

        if layer in self._recolor_pending:
            return

        self._recolor_pending.add(layer)

        self._schedule_once(f"recolor_{layer.name}", 0, self._flush_recolor_pending)

    def _ensure_traj_canvas_docked(self) -> None:
        """
        Dock the Matplotlib canvas as a napari dock widget, exactly once,
        and only if the Qt window exists. Safe no-op in headless/proxy teardown.
        """
        if self._mpl_docked:
            return

        window = getattr(self.viewer, "window", None)
        if window is None:
            return

        if main_window(self.viewer) is None:
            return

        try:
            window.add_dock_widget(self._traj_mpl_canvas, name="Trajectory plot", area="right", tabify=False)
            self._traj_mpl_canvas.canvas.draw_idle()
            self._traj_mpl_canvas.hide()
            self._mpl_docked = True
        except Exception as e:
            logging.debug("Skipping docking canvas (not ready / teardown): %r", e)
            return

    def _safe_get_traj_canvas(self):
        canvas = getattr(self, "_traj_mpl_canvas", None)
        if canvas is None:
            return None

        try:
            # Any Qt call is enough to verify the underlying C++ object still exists
            canvas.isVisible()
        except RuntimeError:
            # Underlying Qt object was already deleted
            self._traj_mpl_canvas = None
            return None

        return canvas

    def silently_dock_canvas(self) -> None:
        """Dock the Matplotlib canvas without showing it."""
        self._ensure_traj_canvas_docked()
        if self._mpl_docked:
            self._traj_mpl_canvas.hide()

    def _show_traj_canvas(self, state):
        if Qt.CheckState(state) == Qt.CheckState.Checked:
            self._ensure_traj_canvas_docked()
            if self._mpl_docked:
                self._traj_mpl_canvas.refresh_from_viewer_layers(allow_fallback=True)
                self._traj_mpl_canvas._apply_napari_theme()
                self._traj_mpl_canvas.show_frame(self.viewer.dims.current_step[0], force=True)
                self._traj_mpl_canvas.sync_visible_lines_to_points_selection()
                self._traj_mpl_canvas.show()
        else:
            if self._mpl_docked:
                self._traj_mpl_canvas.hide()

    def _on_points_interaction(self, event: PointsInteractionEvent) -> None:
        """
        Keep the trajectory plot in sync with the active points-layer selection.

        This is intentionally selection-driven:
        - no selected points -> all trajectories
        - selected points    -> only selected labels' trajectories
        """
        traj_canvas = self._safe_get_traj_canvas()
        if traj_canvas is None or not traj_canvas.isVisible():
            return
        if {"selection", "active_layer", "layers"} & set(event.reasons):
            traj_canvas.sync_visible_lines_to_points_selection()

    def load_superkeypoints_diagram(self):
        """Show the SuperAnimal's keypoint diagram, with the project's bodyparts placed on it.

        Offered when the project's config.yaml has ``SuperAnimalConversionTables``
        (the reader puts the table in the layer's ``tables`` metadata).
        """
        points_layer = get_first_points_layer(self.viewer)
        if points_layer is None:
            return

        tables = deepcopy(points_layer.metadata.get("tables", {}))
        if not tables:
            return

        super_animal, table = tables.popitem()
        image = io.load_superkeypoints_diagram(super_animal)
        self.viewer.add_image(image, name=f"{super_animal} keypoint diagram", metadata={"super_animal": super_animal})
        superkpts_dict = io.load_superkeypoints(super_animal)
        xy = []
        labels = []
        for kpt_ref, kpt_super in table.items():
            xy.append([0.0, *superkpts_dict[kpt_super]])
            labels.append(kpt_ref)
        points_layer.data = np.array(xy)
        properties = deepcopy(points_layer.properties)
        properties["label"] = np.array(labels)
        points_layer.properties = properties
        self._apply_points_coloring_from_metadata(points_layer)
        self._keypoint_mapping_button.setText("Map keypoints")
        try:
            self._keypoint_mapping_button.clicked.disconnect(self._load_superkeypoints_action)
        except TypeError:
            pass
        self._keypoint_mapping_button.clicked.connect(lambda: self._map_keypoints(super_animal))

    def _map_keypoints(self, super_animal: str):
        """Match the bodyparts, as placed on the diagram, to the nearest SuperAnimal keypoints.

        The mapping is written to config.yaml's ``SuperAnimalConversionTables``.
        """
        # NOTE: This implementation makes several assumptions that may need review:
        # - Assumes points_layer.metadata contains "project" and "header" keys with the expected structure.
        # - Assumes _load_superkeypoints and _load_config succeed
        #   and return well-formed data; I/O errors are not handled.
        # - Silently ignores keypoints that have no nearest neighbor in the superkeypoint set (no user feedback).
        points_layer = get_points_layer_with_tables(self.viewer)
        if points_layer is None or not np.any(points_layer.data):
            return

        xy = points_layer.data[:, 1:3]
        superkpts_dict = io.load_superkeypoints(super_animal)
        xy_ref = np.asarray(list(superkpts_dict.values()), dtype=float)
        neighbors = keypoints.find_nearest_neighbors(xy, xy_ref)
        found = neighbors != -1
        if not np.any(found):
            return

        project_path = points_layer.metadata["project"]
        config_path = str(Path(project_path) / "config.yaml")
        if not Path(config_path).is_file():
            self.viewer.status = f"No config.yaml in {project_path}: the keypoint mapping cannot be saved"
            return
        cfg = io.load_config(config_path)
        conversion_tables = cfg.get("SuperAnimalConversionTables", {})
        hdr = self.layer_manager.get_header_model_from_metadata(points_layer.metadata or {})
        if hdr is None:
            return
        bdprts_map = map(str, hdr.bodyparts)
        conversion_tables[super_animal] = dict(
            zip(
                bdprts_map,  # Needed to fix an ugly yaml RepresenterError
                map(str, list(np.array(list(superkpts_dict))[neighbors[found]])),
                strict=False,
            )
        )
        cfg["SuperAnimalConversionTables"] = conversion_tables
        io.write_config(config_path, cfg)
        self.viewer.status = "Mapping to superkeypoint set successfully saved"

    def start_tutorial(self):
        Tutorial(main_window(self.viewer)).show()

    def display_shortcuts(self):
        Shortcuts(main_window(self.viewer), viewer=self.viewer).show()

    def display_input_preferences(self):
        InputPreferencesDialog(main_window(self.viewer)).show()

    def _move_image_layer_to_bottom(self, layer: Image):
        try:
            if layer not in self.viewer.layers:
                return
            ind = list(self.viewer.layers).index(layer)
            if ind != 0:
                self.viewer.layers.selection.clear()
                self.viewer.layers.selection.add(layer)
                self.viewer.layers.move(ind, 0)
                self.viewer.layers.select_next()
        except Exception:
            logger.debug("Failed to move image layer to bottom", exc_info=True)

    # ------------------------------------------------------------------
    # Metadata helpers (authoritative models + napari-friendly dict sync)
    # ------------------------------------------------------------------
    def _resolve_config_path_for_layer(self, layer: Points | None) -> Path | None:
        if layer is None:
            return None

        image_layer = self.layer_manager.active_dlc_image_layer()

        return resolve_config_path_from_layer(
            layer,
            fallback_project=self.layer_manager.project_path,
            fallback_root=self.layer_manager.image_root,
            image_layer=image_layer,
            prefer_project_root=True,
            max_levels=5,
        )

    def _show_color_scheme(self):
        show = self._view_scheme_cb.isChecked()
        self._color_scheme_display.setVisible(show)

    def _current_dlc_points_layer(self) -> Points | None:
        active = self.viewer.layers.selection.active
        if not isinstance(active, Points):
            return None

        try:
            res = read_points_meta(active, migrate_legacy=True, drop_controls=True, drop_header=False)
        except Exception:
            return None

        # if isinstance(res, ValidationError):
        if hasattr(res, "errors"):
            return None

        if getattr(res, "header", None) is None:
            return None

        return active

    def _refresh_layer_status_panel(self) -> None:
        active_layer = self.viewer.layers.selection.active
        active_dlc_points = self._current_dlc_points_layer()
        active_image = self.layer_manager.active_dlc_image_layer()
        fallback_n_frames = None
        try:
            if active_image is not None and active_image.data.ndim == 4:  # (T, H, W, C)
                fallback_n_frames = int(active_image.data.shape[0])
        except Exception:
            logger.debug("Refresh layer stats - Failed to determine frame count from active image layer", exc_info=True)

        folder_name = infer_folder_display_name(
            active_image if active_image is not None else active_layer,
            fallback_root=self.layer_manager.image_root,
        )
        project_path = self.layer_manager.project_path
        self._layer_status_panel.set_folder_name(folder_name, full_path=project_path)

        # No active layer or not a Points layer at all
        if active_layer is None or not isinstance(active_layer, Points):
            self._layer_status_panel.set_no_active_points_layer()
            return

        # Active layer is a Points layer, but not a valid DLC points layer
        if active_dlc_points is None:
            self._layer_status_panel.set_invalid_points_layer()
            return

        self._layer_status_panel.set_point_size_enabled(True)
        self._layer_status_panel.set_point_size(get_uniform_point_size(active_dlc_points))

        progress = compute_label_progress(
            active_dlc_points,
            fallback_paths=self.layer_manager.image_paths,
            fallback_n_frames=fallback_n_frames,
        )
        self._layer_status_panel.set_progress_summary(progress=progress)

    def _on_active_points_size_changed(self, size: int) -> None:
        layer = self._current_dlc_points_layer()
        if layer is None:
            return

        set_uniform_point_size(layer, size)
        mark_layer_presentation_changed(layer)

    def _commit_active_points_size_to_config(self, size: int) -> None:
        layer = self._current_dlc_points_layer()
        if layer is None:
            return

        annotation = workspace_annotation_of(layer, LABELS_FILE) or workspace_annotation_of(layer, PROPOSALS_FILE)
        if annotation is not None:  # a workspace project: FreeDLC owns project.toml
            self.fdlc_panel.set_dotsize(annotation.root, int(size))
            return

        config_path = self._resolve_config_path_for_layer(layer)
        if config_path is None:
            logger.debug(
                "No config.yaml could be resolved at commit time for active layer %r",
                getattr(layer, "name", layer),
            )
            return

        try:
            changed = save_point_size_to_config(config_path, int(size))
            if changed:
                self.viewer.status = f"Updated config dotsize to {int(size)}"
        except Exception:
            logger.debug("Failed to sync point size to config", exc_info=True)

    def _maybe_initialize_layer_point_size_from_config(self, layer: Points) -> None:
        config_path = self._resolve_config_path_for_layer(layer)
        if config_path is None:
            return

        config_size = load_point_size_from_config(config_path)
        if config_size is None:
            return

        current_size = get_uniform_point_size(layer)

        # Conservative initialization
        if current_size <= 8:
            try:
                set_uniform_point_size(layer, config_size)
                mark_layer_presentation_changed(layer)
            except Exception:
                logger.debug("Could not initialize layer point size from config", exc_info=True)

    def _mark_unsaved(self, event=None) -> None:
        """An edit to a managed layer: closing the viewer asks again until the next save."""
        self._is_saved = False

    #: delay before the status panel follows an edit; events closer together share one refresh
    STATUS_REFRESH_MS = 100

    def _subscribe_to_events(self) -> None:
        """What this widget reacts to, all on the viewer's bus and all owned by the widget.

        Handlers are looked up when called (lambdas), so tests can replace them.
        """
        bus, me = self.bus, self
        # what the lifecycle manager reports
        bus.subscribe(SessionConflict, lambda e: me._on_session_conflict_detected(e.reason), owner=me)
        bus.subscribe(VideoContextChanged, lambda e: me._refresh_video_panel_context(), owner=me)
        bus.subscribe(LabelProgressChanged, lambda e: me._refresh_layer_status_panel(), owner=me)
        bus.subscribe(VideoLayerAvailability, lambda e: me._on_video_widget_visibility_requested(e.available), owner=me)
        bus.subscribe(ImageLayerAdopted, me._on_image_layer_adopted, owner=me)
        bus.subscribe(KeypointLayerAdded, lambda e: me._on_points_layer_setup_requested(e.request), owner=me)
        bus.subscribe(KeypointLayersMerged, lambda e: me._on_points_layers_merged_requested(e.layers), owner=me)
        bus.subscribe(
            KeypointLayerRemoved, lambda e: me._on_points_layer_removed_requested(e.layer, e.remaining), owner=me
        )
        bus.subscribe(TracksLayerRemoved, lambda e: me._on_tracks_layer_removed_requested(e.layer), owner=me)
        # what the viewer reports
        bus.subscribe(ActiveLayerChanged, lambda e: me.on_active_layer_change(e), owner=me)
        bus.subscribe(ActiveLayerChanged, lambda e: me._refresh_video_panel_context(), owner=me)
        bus.subscribe(FrameChanged, lambda e: me._refresh_video_panel_context(), owner=me)
        # edits of keypoint layers (the manager has the adapter watch each one): moved, added,
        # deleted (data) or relabeled (properties) points need saving again. Other widgets have
        # other layers and kinds watched too (the legend, the selection), so check both.
        bus.subscribe(
            LayerEdited,
            lambda e: me._mark_unsaved(e),
            owner=me,
            where=lambda e: e.kind in ("data", "properties") and me.layer_manager.is_managed(e.layer),
        )
        # adding one point reports data, properties and size, and a drag reports data on every
        # step, while each refresh walks the whole layer: refresh once the edit settles, and
        # only for the layer shown
        bus.subscribe(
            LayerEdited,
            lambda e: me._refresh_layer_status_panel(),
            owner=me,
            where=lambda e: (
                e.finished and e.kind in DEFAULT_LAYER_KINDS and e.layer is unwrap(me.viewer.layers.selection.active)
            ),
            debounce_ms=self.STATUS_REFRESH_MS,
        )
        # trails on screen follow edits of their layer (moves, additions, deletions, undo)
        bus.subscribe(
            LayerEdited,
            lambda e: me._trails_controller.on_points_data_changed(e.layer, checkbox_checked=me._trail_cb.isChecked()),
            owner=me,
            where=lambda e: e.finished and e.kind in ("data", "properties") and me.layer_manager.is_managed(e.layer),
            debounce_ms=self.STATUS_REFRESH_MS,
        )

    def _on_image_layer_adopted(self, event: ImageLayerAdopted) -> None:
        """Keep the session's frames at the bottom, once napari has finished inserting them."""
        if event.index is not None:
            self._single_shot_owned(10, lambda ly=event.layer: self._move_image_layer_to_bottom(ly))

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------
    def _add_plugin_actions(self):
        install_edit_menu(self.viewer)  # Undo / Redo after File

        # File > Reload video frames (frames extracted while the video is open)
        file_menu = self.viewer.window.file_menu
        if not any(action.objectName() == RELOAD_ACTION_NAME for action in file_menu.actions()):
            reload_action = QAction(RELOAD_ACTION_TEXT, file_menu)
            reload_action.setObjectName(RELOAD_ACTION_NAME)
            reload_action.setToolTip("Open the active workspace video again, with the frames extracted since")
            reload_action.triggered.connect(reports_errors(RELOAD_ACTION_TEXT, parent=self)(self._reload_video_frames))
            file_menu.addSeparator()
            file_menu.addAction(reload_action)

        # Help menu
        self.viewer.window.help_menu.addSeparator()
        # Add action to show the walkthrough again
        launch_tutorial = QAction("&Launch napari-dlc tutorial", self)
        launch_tutorial.triggered.connect(self.start_tutorial)
        self.viewer.window.help_menu.addAction(launch_tutorial)

        # Add action to view keyboard shortcuts
        display_shortcuts_action = QAction("&Show napari-dlc shortcuts", self)
        display_shortcuts_action.triggered.connect(self.display_shortcuts)
        self.viewer.window.help_menu.addAction(display_shortcuts_action)
        # Install global keybinds hook
        install_global_points_keybindings()

        # Add debug action to generate a log report for troubleshooting
        show_debug_action = QAction("&Generate napari-dlc log", self)
        show_debug_action.setToolTip("Show a debug report with recent plugin logs")
        show_debug_action.triggered.connect(self._show_debug_window)
        self.viewer.window.help_menu.addAction(show_debug_action)

    def _has_unsaved_edits(self) -> bool:
        """Edits made since the last save (``_is_saved`` alone is False from the start, before any edit)."""
        history = viewer_history(self.viewer)
        return not self._is_saved and history is not None and history.can_undo

    def _reload_video_frames(self) -> bool:
        return reload_video_frames(self.viewer, has_unsaved_edits=self._has_unsaved_edits, parent=self)

    def _ensure_keypoint_menu(self) -> KeypointsDropdownMenu:
        """The keypoint menu, made on first use; it resets the keypoint on frame changes."""
        if self._keypoint_menu is None:
            menu = KeypointsDropdownMenu()
            # a layer opened while in loop mode keeps its keypoint across frames, like the others
            menu._locked = self._label_mode is keypoints.LabelMode.LOOP
            # owned by the menu: deleting the menu ends it
            self.bus.subscribe(FrameChanged, menu.smart_reset, owner=menu)
            self._layout.addWidget(menu)
            self._keypoint_menu = menu
        return self._keypoint_menu

    def _sync_dropdown_visibility(self) -> None:
        """Bind the keypoint menu to the active keypoint layer, or hide it when there is none."""
        menu = self._keypoint_menu
        if menu is None:
            return
        active = self.viewer.layers.selection.active
        store = self.get_layer_store(active) if isinstance(active, Points) and active in self.viewer.layers else None
        if store is not None and store.maybe_layer() is None:
            store = None  # the layer has gone
        first_time = store is not None and store not in self._stores_shown
        menu.bind(store)
        menu.setHidden(store is None)
        if first_time:
            # a layer shown for the first time starts on its first unlabeled keypoint
            self._stores_shown.add(store)
            menu.smart_reset()

    @cached_property
    def _stores_shown(self) -> weakref.WeakSet:
        return weakref.WeakSet()

    def _drop_menu(self, menu) -> None:
        """Delete ``menu``; its subscriptions end now, not when Qt gets to the deletion."""
        self.bus.cancel_owned(menu)
        menu.bind(None)
        try:
            self._layout.removeWidget(menu)
        except Exception:
            pass
        menu.deleteLater()

    def _form_mode_radio_buttons(self):
        group_box = QGroupBox("Labeling mode")
        layout = QHBoxLayout()
        group = QButtonGroup(self)
        for i, mode in enumerate(keypoints.LabelMode.__members__, start=1):
            btn = QRadioButton(mode.capitalize())
            btn.setToolTip(keypoints.TOOLTIPS[mode])
            group.addButton(btn, i)
            layout.addWidget(btn)
        group.button(1).setChecked(True)
        group_box.setLayout(layout)
        self._layout.addWidget(group_box)

        def _func():
            self.label_mode = group.checkedButton().text().lower()

        group.buttonClicked.connect(_func)
        return group_box, group

    def _form_color_mode_selector(self):
        group_box = QGroupBox("Keypoint coloring mode")
        layout = QHBoxLayout()
        group = QButtonGroup(self)
        for i, mode in enumerate(keypoints.ColorMode.__members__, start=1):
            btn = QRadioButton(mode.capitalize())
            group.addButton(btn, i)
            layout.addWidget(btn)
        group.button(1).setChecked(True)
        group_box.setLayout(layout)
        self._layout.addWidget(group_box)

        def _func():
            self.color_mode = group.checkedButton().text().lower()

        group.buttonClicked.connect(_func)
        return group_box, group

    def _form_help_buttons(self):
        layout = QVBoxLayout()
        help_buttons_layout = QHBoxLayout()
        self.show_shortcuts_btn = QPushButton("View shortcuts")
        self.show_shortcuts_btn.clicked.connect(self.display_shortcuts)
        help_buttons_layout.addWidget(self.show_shortcuts_btn)
        self.customize_shortcuts_btn = QPushButton("Customize shortcuts…")
        self.customize_shortcuts_btn.setToolTip("Rebind the plugin's keys, and save or share layouts")
        self.customize_shortcuts_btn.clicked.connect(self.display_input_preferences)
        help_buttons_layout.addWidget(self.customize_shortcuts_btn)
        self.tutorial_btn = QPushButton("Start tutorial")
        self.tutorial_btn.clicked.connect(self.start_tutorial)
        help_buttons_layout.addWidget(self.tutorial_btn)
        layout.addLayout(help_buttons_layout)
        self._keypoint_mapping_button = QPushButton("Load superkeypoints diagram")
        self._load_superkeypoints_action = self._keypoint_mapping_button.clicked.connect(
            self.load_superkeypoints_diagram
        )
        self._keypoint_mapping_button.hide()
        layout.addWidget(self._keypoint_mapping_button)
        return layout

    def _refresh_video_panel_context(self) -> None:
        update_video_panel_context(self.viewer, self._video_group)

    def _extract_single_frame(self, *args):
        ok, msg = run_extract_current_frame(
            self.viewer,
            self._video_group,
            validate_points_layer=self.layer_manager.validate_header,
        )
        self.viewer.status = msg
        self._refresh_video_panel_context()

    def _on_apply_crop_toggled(self, checked) -> None:
        handle_apply_crop_toggled(self.viewer, self._video_group, bool(checked))
        self._refresh_video_panel_context()

    def _store_crop_coordinates(self, *args):
        ok, msg, project_path = run_store_crop_coordinates(
            self.viewer,
            self._video_group,
            explicit_project_path=self.layer_manager.project_path,
            fallback_video_name=self.layer_manager.image_meta.name,
        )
        if project_path is not None:
            self.layer_manager.project_path = project_path
        self.viewer.status = msg
        self._refresh_video_panel_context()

    def _update_color_scheme(self):
        if hasattr(self, "_color_scheme_panel"):
            self._color_scheme_panel.schedule_update()

    def _apply_points_coloring_from_metadata(self, layer: Points) -> None:
        """Apply categorical coloring using centralized resolver policy."""
        resolver = self._color_scheme_panel._resolver
        cycles = resolver.get_face_color_cycles(layer)
        if not cycles:
            try:
                layer.face_color_mode = "direct"
            except Exception:
                pass
            return

        prop = resolver.get_active_color_property(layer)
        if prop not in cycles or not cycles[prop]:
            return

        props = getattr(layer, "properties", {}) or {}
        values = props.get(prop, None)

        # id mode on single-animal / blank ids -> fallback to label
        if prop == "id":
            try:
                vals = np.asarray(values, dtype=object).ravel() if values is not None else np.array([], dtype=object)
                if len(vals) == 0 or all(v in ("", None) or keypoints.is_nan_value(v) for v in vals):
                    prop = "label"
                    values = props.get("label", None)
            except Exception:
                prop = "label"
                values = props.get("label", None)

        if values is None or len(values) == 0 or keypoints.array_has_nan(values):
            try:
                layer.face_color_mode = "direct"
            except Exception:
                pass
            return

        try:
            layer.face_color = prop
            layer.face_color_cycle = cycles[prop]
            layer.face_color_mode = "cycle"
            layer.events.face_color()
        except Exception:
            try:
                layer.face_color_mode = "direct"
            except Exception:
                pass

    def _on_show_trails_toggled(self, state):
        self._trails_controller.toggle(Qt.CheckState(state) == Qt.CheckState.Checked)

    def _toggle_overwrite_confirmation(self, state) -> None:
        enabled = Qt.CheckState(state) == Qt.CheckState.Checked
        settings.set_overwrite_confirmation_enabled(enabled)
        self.viewer.status = "Overwrite confirmation enabled" if enabled else "Overwrite confirmation disabled"

    # Hack to save a KeyPoints layer without showing the Save dialog
    def _save_layers_dialog(self, selected=False):
        """Save layers (all or selected) using the dedicated save workflow."""
        outcome = self._save_workflow.save_layers(selected=selected)
        if not outcome.saved:
            return

        self._is_saved = True
        if outcome.status_message:
            self.viewer.status = outcome.status_message

        notes = pop_save_notes()  # changes made on disk meanwhile (FreeDLC), kept by the save's merge
        if notes:
            self.viewer.status = " ".join(notes)
            box = QMessageBox(QMessageBox.Icon.Information, "Labels saved", "\n".join(notes), parent=self)
            box.setInformativeText(
                "labels.parquet had changed since napari read it; those changes were kept, and only what you "
                "changed here was written over them."
            )
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            box.open()
        self.last_saved_label.setText(f"Last saved at {str(datetime.now().time()).split('.')[0]}")
        self.last_saved_label.show()

    def on_close(self, event):
        if self.layer_manager.has_managed_points() and not self._is_saved:
            choice = QMessageBox.warning(
                self,
                "Warning",
                "Data were not saved. Are you certain you want to leave?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if choice == QMessageBox.StandardButton.Yes:
                event.accept()
            else:
                event.ignore()
                return  # the viewer stays open: keep the config-merge question wired
        else:
            event.accept()
        cleared = self.layer_manager.clear_dead_entries(log=True)
        if cleared:
            logger.debug("Cleared %d dead entries from layer manager on close", len(cleared))
        report = self.layer_manager.audit_registry()
        if report.issues:
            logger.warning("Layer manager audit on close reported issues:\n%s", report.issues)

        if self.layer_manager is not None:
            self.layer_manager.set_placeholder_config_decision_provider(None)

    def on_active_layer_change(self, event) -> None:
        """Updates the GUI when the active layer changes
        * Hides all KeypointsDropdownMenu that aren't for the selected layer
        * Sets the visibility of the "Color mode" box to True if the selected layer
            is a multi-animal one, or False otherwise
        """
        layer = getattr(event, "value", None)

        with log_timing(logger, f"on_active_layer_change value={getattr(layer, 'name', None)!r}", threshold_ms=0.0):
            self._color_grp.setVisible(self.layer_manager.is_multianimal(layer))
            # self._update_color_scheme() # if needed
            self._sync_dropdown_visibility()

            self._refresh_video_panel_context()
            self._refresh_layer_status_panel()

    def _update_colormap(self, colormap_name: str):
        for layer in self.viewer.layers.selection:
            if not isinstance(layer, Points) or not layer.metadata:
                continue

            layer.metadata["config_colormap"] = colormap_name
            mark_layer_presentation_changed(layer)
            self._apply_points_coloring_from_metadata(layer)

            self._update_color_scheme()
            self._trails_controller.on_points_visual_inputs_changed(checkbox_checked=self._trail_cb.isChecked())

    def _resolved_cycle_for_layer(self, layer: Points) -> dict:
        """
        Return the resolved category->color mapping used by the points layer,
        so trails match the exact displayed colors.
        """
        resolver = self._color_scheme_panel._resolver
        cycles = resolver.get_face_color_cycles(layer) or {}

        prop = resolver.get_active_color_property(layer)
        props = getattr(layer, "properties", {}) or {}
        values = props.get(prop)

        if prop == "id":
            try:
                vals = np.asarray(values, dtype=object).ravel() if values is not None else np.array([], dtype=object)
                if len(vals) == 0 or all(v in ("", None) or keypoints.is_nan_value(v) for v in vals):
                    prop = "label"
            except Exception:
                prop = "label"

        cycle = cycles.get(prop, {}) or {}
        return {str(k): np.asarray(v, dtype=float) for k, v in cycle.items()}
