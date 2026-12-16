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
from datetime import datetime
from functools import cached_property
from types import SimpleNamespace

import matplotlib.pyplot as plt
from napari.layers import Image, Points
from qtpy.QtCore import QSettings, QSignalBlocker, Qt
from qtpy.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QRadioButton,
    QVBoxLayout,
)

from .config import settings
from .core import keypoints
from .core.edit_history import viewer_history
from .core.layer_lifecycle import (
    PointsLayerSetupRequest,
    get_or_create_layer_manager,
)
from .core.layer_record import keypoint_schema, metadata_keys, set_marker_style
from .core.layer_versioning import mark_layer_presentation_changed
from .core.trails import TrailsController
from .core.video_sessions import install_video_sessions
from .events import (
    ActiveLayerChanged,
    FrameChanged,
    ImageLayerAdopted,
    KeypointLayerAdded,
    KeypointLayerRemoved,
    KeypointLayersMerged,
    LayerEdited,
    SessionConflict,
    TracksLayerRemoved,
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
from .ui.config_merge_dialog import ConfigMergeDialog
from .ui.display_hint import show_display_hint_once
from .ui.errors import reports_errors
from .ui.fdlc_panel import FdlcPanel
from .ui.frame_reload import reload_video_frames
from .ui.help_actions import HelpActions
from .ui.labels_and_dropdown import (
    DropdownMenu,
    KeypointsDropdownMenu,
)
from .ui.layer_input import install_layer_input, install_viewer_input
from .ui.layer_status import STATUS_REFRESH_MS, LayerStatus
from .ui.points_coloring import PointsColoring
from .ui.side_panels import RIGHT, SidePanels
from .ui.skeleton_overlay import SkeletonOverlay, skeleton_checkbox
from .ui.status_info import StatusInfo, keypoint_name
from .ui.superkeypoints import SuperkeypointMapping
from .ui.trajectory_dock import TrajectoryDock
from .ui.ui_dialogs.save import PointsLayerSaveWorkflow
from .ui.video_picker import VideoPicker
from .utils.debug import install_debug_recorder, log_timing
from .utils.qt_timers import later

logger = logging.getLogger(__name__)


#: the object name of File > Reload video frames (one per window)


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
        self.config_merge_dialog = ConfigMergeDialog(parent=self)  # asks how to apply an opened config
        self.layer_manager.set_placeholder_config_decision_provider(self.config_merge_dialog)
        self.bus = event_bus(self.viewer)
        # project.toml: pick a video; Switch video…: one video per window
        self.video_picker = VideoPicker(
            self.viewer,
            bus=self.bus,
            parent=self,
            has_unsaved_edits=lambda: self._has_unsaved_edits(),
            save_labels=self._save_selected_for_switch,
            mark_saved=lambda: setattr(self, "_is_saved", True),
        )
        self._debug_recorder = install_debug_recorder()  # for Help > Generate napari-dlc log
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
            trajectory = getattr(self, "trajectory", None)
            if trajectory is not None:
                trajectory.close()
            # if accepted, call original
            if event.isAccepted():
                orig_close_event(event)

        qt_win.closeEvent = _close_event

        # colours markers from the colour scheme panel's resolver (made below)
        self.coloring = PointsColoring(
            self.viewer, resolver=lambda: self._color_scheme_panel._resolver, schedule_once=self._schedule_once
        )

        # Add some more controls
        self._layout = QVBoxLayout(self)
        # one keypoint menu, bound to the active keypoint layer's store (made with the first layer)
        self._keypoint_menu: KeypointsDropdownMenu | None = None

        self._subscribe_to_events()

        # help buttons and menu entries; the SuperAnimal keypoint mapping
        self.help = HelpActions(self.viewer, parent=self)
        self.superkeypoints = SuperkeypointMapping(self.viewer, recolor=lambda ly: self.coloring.apply(ly), parent=self)
        self._layout.addLayout(self.help.buttons())
        self._layout.addWidget(self.superkeypoints.button)
        # a FreeDLC workspace video: label the frame on screen with the project's model
        self.fdlc_panel = FdlcPanel(self.viewer, parent=self)
        self._layout.addWidget(self.video_picker.button)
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
            resolved_cycle_getter=self.coloring.resolved_cycle,
        )

        # the trajectory plot, its checkbox, and its following of the points selection
        self.trajectory = TrajectoryDock(
            self.viewer, layer_manager=self.layer_manager, get_color_mode=lambda: self.color_mode, parent=self
        )
        self._view_scheme_cb = QCheckBox("Show color scheme", parent=self)
        install_video_sessions(self.viewer)  # one owner per open workspace video (core/video_sessions.py)
        self._skeleton_overlay = SkeletonOverlay(self.viewer)
        self._skeleton_cb = skeleton_checkbox(self._skeleton_overlay, parent=self)

        grid.addWidget(self._confirm_overwrite_cb, 0, 0)
        grid.addWidget(self.trajectory.checkbox, 1, 0)
        grid.addWidget(self._trail_cb, 2, 0)
        grid.addWidget(self._view_scheme_cb, 3, 0)
        grid.addWidget(self._skeleton_cb, 4, 0)

        # UX / status panel (folder, progress, point size)
        self.layer_status = LayerStatus(
            self.viewer,
            manager=self.layer_manager,
            bus=self.bus,
            set_workspace_dotsize=lambda root, size: self.fdlc_panel.set_dotsize(root, size),
            parent=self,
        )
        self._layout.addWidget(self.layer_status.panel)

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
            get_header_model=keypoint_schema,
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

        self._save_workflow = PointsLayerSaveWorkflow(
            parent=self,
            viewer=self.viewer,
            layer_manager=self.layer_manager,
            trails_controller=self._trails_controller,
            trail_checkbox_getter=lambda: self._trail_cb.isChecked(),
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

        self.help.install_menus(reload_frames=self._reload_video_frames, switch_video=self.video_picker.switch)
        # status-bar buttons, View menu entries and Ctrl+B collapse the side panels
        self.side_panels = SidePanels(self.viewer, parent=self)
        self._add_strip_items(self.side_panels)
        # the status bar: the active layer, the keypoint to place and the frame (the panels may be collapsed)
        self.status_info = StatusInfo(
            self.viewer, store_of=self._store_if_managed, colour_of=self._keypoint_colour, parent=self
        )
        later(0, show_display_hint_once, owner=self)  # over SSH X forwarding: why the viewer lags

        # Hide some unused viewer buttons
        # NOTE (future) do we truly want to disable these ? Tracking util may need to create new points layers
        viewer_widget = qt_viewer(self.viewer)  # napari has no public API for its buttons
        viewer_widget.viewerButtons.rollDimsButton.hide()
        viewer_widget.viewerButtons.transposeDimsButton.hide()
        viewer_widget.layerButtons.newLabelsButton.setDisabled(True)

        # Slightly delay docking so it is shown underneath the KeypointsControls widget
        # NOTE we may want to switch to timers owned by the widget instead of fire-and-forget
        self._schedule_once("startup_dock_canvas", 10, self.trajectory.silently_dock)

        # If layers already exist (user loaded data before opening this widget),
        # adopt them so keypoint controls take ownership immediately.
        self.layer_manager.schedule_initial_adoption()

        # Refresh layers stats widget
        self._schedule_once("initial_layer_status_refresh", 0, self.layer_status.refresh)

    @cached_property
    def settings(self):
        return QSettings()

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
            if isinstance(layer, Points):
                self.coloring.apply(layer)

        for btn in self._color_mode_selector.buttons():
            if btn.text().lower() == str(mode).lower():
                btn.setChecked(True)
                break

        self.trajectory.refresh()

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

    # ######################## #
    # Layer setup core methods #
    # ######################## #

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
                    self.coloring.apply(layer)
                except Exception:
                    logger.debug(
                        "Failed to re-apply points coloring after merge for layer=%r",
                        getattr(layer, "name", layer),
                        exc_info=True,
                    )

            self._update_color_scheme()
            self._trails_controller.on_points_visual_inputs_changed(checkbox_checked=self._trail_cb.isChecked())
            self.layer_status.refresh()

        except Exception:
            logger.debug("Failed to refresh widget state after merged points update", exc_info=True)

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
        self.trajectory.checkbox.setEnabled(enabled)

    def _complete_points_layer_ui_setup(self, layer: Points, store: keypoints.KeypointStore) -> None:
        """UI-only completion after lifecycle manager finished points setup."""
        self.superkeypoints.offer_for(layer)

        selector = apply_points_layer_ui_tweaks(self.viewer, layer, dropdown_cls=DropdownMenu, plt_module=plt)
        if selector is not None:
            try:
                selector.currentTextChanged.connect(self._update_colormap)
            except (RuntimeError, TypeError):
                pass

        self.coloring.apply(layer)
        self._trails_controller.on_points_layer_added_or_rewired(checkbox_checked=self._trail_cb.isChecked())

        self._ensure_keypoint_menu()
        self._sync_dropdown_visibility()

        self._set_points_controls_enabled(True)
        self._update_color_scheme()
        logger.debug(
            "Setup points layer=%r metadata_keys=%s",
            getattr(layer, "name", layer),
            metadata_keys(layer),
        )

    def _sync_current_active_layer_state(self) -> None:
        """
        Ensure sync after adding a layer.
        This prevents partial initialization states where the sync called on layer selection
        never fires since loading a layer is not considered a selection change, but the new layer is already active.
        """
        try:
            active = self.viewer.layers.selection.active
        except (AttributeError, RuntimeError):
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
                schedule_recolor=self.coloring.schedule,
                existing_resources=req.existing_resources,
                install_input=install_layer_input,
                install_viewer_input=install_viewer_input,
            )
            req.runtime_resources = resources

            keypoints.bind_coloring(layer, self.coloring.apply)

            if self.layer_manager.managed_points_count() == 1 and self.layer_manager.is_multianimal(layer):
                self._color_mode = keypoints.ColorMode.INDIVIDUAL
                for btn in self._color_mode_selector.buttons():
                    if btn.text().lower() == str(self._color_mode).lower():
                        btn.setChecked(True)
                        break

            self.layer_status.init_size_from_config(layer)
            self._complete_points_layer_ui_setup(layer, store)
            self._sync_current_active_layer_state()

        except Exception:
            logger.debug(
                "Failed to complete points layer setup for layer=%r",
                getattr(layer, "name", layer),
                exc_info=True,
            )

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

    def _show_color_scheme(self):
        show = self._view_scheme_cb.isChecked()
        self._color_scheme_display.setVisible(show)

    def _mark_unsaved(self, event=None) -> None:
        """An edit to a managed layer: closing the viewer asks again until the next save."""
        self._is_saved = False

    #: delay before the status panel follows an edit; events closer together share one refresh

    def _subscribe_to_events(self) -> None:
        """What this widget reacts to, all on the viewer's bus and all owned by the widget.

        Handlers are looked up when called (lambdas), so tests can replace them.
        """
        bus, me = self.bus, self
        # what the lifecycle manager reports
        bus.subscribe(SessionConflict, lambda e: me._on_session_conflict_detected(e.reason), owner=me)
        bus.subscribe(ImageLayerAdopted, me._on_image_layer_adopted, owner=me)
        bus.subscribe(KeypointLayerAdded, lambda e: me._on_points_layer_setup_requested(e.request), owner=me)
        bus.subscribe(KeypointLayersMerged, lambda e: me._on_points_layers_merged_requested(e.layers), owner=me)
        bus.subscribe(
            KeypointLayerRemoved, lambda e: me._on_points_layer_removed_requested(e.layer, e.remaining), owner=me
        )
        bus.subscribe(TracksLayerRemoved, lambda e: me._on_tracks_layer_removed_requested(e.layer), owner=me)
        # what the viewer reports
        bus.subscribe(ActiveLayerChanged, lambda e: me.on_active_layer_change(e), owner=me)
        # edits of keypoint layers (the manager has the adapter watch each one): moved, added,
        # deleted (data) or relabeled (properties) points need saving again. Other widgets have
        # other layers and kinds watched too (the legend, the selection), so check both.
        bus.subscribe(
            LayerEdited,
            lambda e: me._mark_unsaved(e),
            owner=me,
            where=lambda e: e.kind in ("data", "properties") and me.layer_manager.is_managed(e.layer),
        )
        # trails on screen follow edits of their layer (moves, additions, deletions, undo)
        bus.subscribe(
            LayerEdited,
            lambda e: me._trails_controller.on_points_data_changed(e.layer, checkbox_checked=me._trail_cb.isChecked()),
            owner=me,
            where=lambda e: e.finished and e.kind in ("data", "properties") and me.layer_manager.is_managed(e.layer),
            debounce_ms=STATUS_REFRESH_MS,
        )

    def _on_image_layer_adopted(self, event: ImageLayerAdopted) -> None:
        """Keep the session's frames at the bottom, once napari has finished inserting them."""
        if event.index is not None:
            self._single_shot_owned(10, lambda ly=event.layer: self._move_image_layer_to_bottom(ly))

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _has_unsaved_edits(self) -> bool:
        """Edits made since the last save (``_is_saved`` alone is False from the start, before any edit)."""
        history = viewer_history(self.viewer)
        return not self._is_saved and history is not None and history.can_undo

    def _store_if_managed(self, layer):
        """The keypoint store of a managed keypoint layer, else None."""
        return self.get_layer_store(layer)

    def _keypoint_colour(self, layer, keypoint) -> str | None:
        """``keypoint``'s marker colour on ``layer`` as ``#rrggbb`` (by bodypart or individual, as coloured)."""
        cycle = self.coloring.resolved_cycle(layer)
        rgba = cycle.get(str(keypoint.label)) if str(keypoint.label) in cycle else cycle.get(str(keypoint.id))
        if rgba is None:
            return None
        r, g, b = (int(round(float(c) * 255)) for c in list(rgba)[:3])
        return f"#{r:02x}{g:02x}{b:02x}"

    def _add_strip_items(self, panels: SidePanels) -> None:
        """The right strip, when the side is collapsed: the buttons most used while labeling."""
        watched: weakref.WeakSet = weakref.WeakSet()

        def store_and_layer():
            layer = unwrap(self.viewer.layers.selection.active)
            if not isinstance(layer, Points) or layer not in self.viewer.layers:
                return None, None
            return self.get_layer_store(layer), layer

        def keypoint_state(action) -> None:
            store, layer = store_and_layer()
            if layer is not None and layer not in watched:  # follow the keypoint to place on this layer
                watched.add(layer)
                self.bus.subscribe_layer(layer, ("current_properties",), lambda e: panels.refresh_soon(), owner=panels)
            action.setVisible(store is not None)
            if store is not None:
                action.setToolTip(f"Keypoint to place: {keypoint_name(store.current_keypoint)}. Click for the next one")

        def keypoint_colour():
            store, layer = store_and_layer()
            return self._keypoint_colour(layer, store.current_keypoint) if store is not None else None

        def next_keypoint() -> None:
            store, _layer = store_and_layer()
            if store is not None:
                store.next_keypoint()

        side = RIGHT
        panels.add_action(
            side, "keypoint_next", "Next keypoint", next_keypoint, update=keypoint_state, accent=keypoint_colour
        )
        panels.add_separator(side)
        panels.add_button(side, "label_frame", self.fdlc_panel.button)
        panels.add_button(side, "label_all", self.fdlc_panel.all_button)
        panels.add_button(side, "stop", self.fdlc_panel.stop_button)
        panels.add_button(side, "switch_video", self.video_picker.button)
        panels.add_separator(side)
        panels.add_action(
            side,
            "save",
            "Save the selected layer (Ctrl+S)",
            lambda: self._save_layers_dialog(selected=True),
        )
        panels.add_history_items(side)
        panels.add_separator(side)
        panels.add_button(side, "trails", self._trail_cb)
        panels.add_button(side, "skeleton", self._skeleton_cb)
        panels.add_button(side, "keyboard", self.help.show_shortcuts_btn)

    def _save_selected_for_switch(self) -> bool:
        """Save the selected layer before a video switch; True when it was saved."""
        self._save_layers_dialog(selected=True)
        return self._is_saved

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
        except RuntimeError:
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

    def _update_color_scheme(self):
        if hasattr(self, "_color_scheme_panel"):
            self._color_scheme_panel.schedule_update()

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

        notes = outcome.notes  # changes made on disk meanwhile (FreeDLC), kept by the save's merge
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
        (The layer status refreshes itself: ui/layer_status.py.)
        """
        layer = getattr(event, "value", None)

        with log_timing(logger, f"on_active_layer_change value={getattr(layer, 'name', None)!r}", threshold_ms=0.0):
            self._color_grp.setVisible(self.layer_manager.is_multianimal(layer))
            self._sync_dropdown_visibility()

    def _update_colormap(self, colormap_name: str):
        for layer in self.viewer.layers.selection:
            if not isinstance(layer, Points) or keypoint_schema(layer) is None:
                continue

            set_marker_style(layer, config_colormap=colormap_name)
            mark_layer_presentation_changed(layer)
            self.coloring.apply(layer)

            self._update_color_scheme()
            self._trails_controller.on_points_visual_inputs_changed(checkbox_checked=self._trail_cb.isChecked())
