"""The trajectory plot's dock: the plot, its "Show trajectories" checkbox and its selection sync.

The plot (ui/plots/trajectory.py) is docked on the right once, hidden, as soon as napari's
window exists; the checkbox shows it. Hidden means its panel too, title bar and all, not
only the plot inside it. While shown, it follows the selection of the active
keypoint layer: no points selected shows every trajectory, a selection only theirs.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QCheckBox, QWidget

from napari_deeplabcut.core.layers import PointsInteractionEvent, PointsInteractionObserver
from napari_deeplabcut.napari_compat.window import main_window
from napari_deeplabcut.ui.plots.trajectory import TrajectoryMatplotlibCanvas

logger = logging.getLogger(__name__)


class TrajectoryDock:
    """Owns the trajectory plot and the checkbox that shows it."""

    def __init__(self, viewer, *, layer_manager, get_color_mode: Callable[[], str], parent: QWidget) -> None:
        self.viewer = viewer
        self.docked = False
        self.dock = None  # napari's panel holding the plot, once docked
        self.canvas: TrajectoryMatplotlibCanvas | None = TrajectoryMatplotlibCanvas(
            viewer, layer_manager=layer_manager, get_color_mode=get_color_mode
        )
        self.checkbox = QCheckBox("Show trajectories", parent=parent)
        self.checkbox.setToolTip("Toggle to see trajectories in a t-y plot outside of the main video viewer")
        self.checkbox.stateChanged.connect(self.set_shown)
        self.checkbox.setChecked(False)
        self.checkbox.setEnabled(False)
        self._interactions = PointsInteractionObserver(
            viewer, self._on_points_interaction, debounce_ms=0, watch_content=False
        )
        self._interactions.install()

    def close(self) -> None:
        self._interactions.close()

    def ensure_docked(self) -> None:
        """Dock the plot, once, when napari's Qt window exists (a no-op in headless teardown)."""
        if self.docked:
            return
        window = getattr(self.viewer, "window", None)
        if window is None or main_window(self.viewer) is None:
            return
        try:
            self.dock = window.add_dock_widget(self.canvas, name="Trajectory plot", area="right", tabify=False)
            self.canvas.canvas.draw_idle()
            self._show(False)
            self.docked = True
        except Exception as e:
            logger.debug("Skipping docking canvas (not ready / teardown): %r", e)

    def silently_dock(self) -> None:
        """Dock the plot without showing it."""
        self.ensure_docked()
        if self.docked:
            self._show(False)

    def _show(self, shown: bool) -> None:
        """Show or hide the plot with its panel (a panel left shown would keep its empty title bar)."""
        self.canvas.setVisible(shown)
        if self.dock is not None:
            try:
                self.dock.setVisible(shown)
            except RuntimeError:  # napari closed the panel
                self.dock = None

    def live_canvas(self) -> TrajectoryMatplotlibCanvas | None:
        """The plot, or None once Qt has deleted it."""
        if self.canvas is None:
            return None
        try:
            self.canvas.isVisible()  # any Qt call fails once the C++ object is gone
        except RuntimeError:
            self.canvas = None
            return None
        return self.canvas

    def set_shown(self, state) -> None:
        if Qt.CheckState(state) == Qt.CheckState.Checked:
            self.ensure_docked()
            if self.docked:
                self.canvas.refresh_from_viewer_layers(allow_fallback=True)
                self.canvas._apply_napari_theme()
                self.canvas.show_frame(self.viewer.dims.current_step[0], force=True)
                self.canvas.sync_visible_lines_to_points_selection()
                self._show(True)
        elif self.docked:
            self._show(False)

    def refresh(self) -> None:
        """Redraw from the viewer's layers (after a colour mode change, say)."""
        canvas = self.live_canvas()
        if canvas is None:
            return
        try:
            canvas.refresh_from_viewer_layers(allow_fallback=True)
        except Exception:
            logger.debug("Failed to refresh the trajectory plot", exc_info=True)

    def _on_points_interaction(self, event: PointsInteractionEvent) -> None:
        canvas = self.live_canvas()
        if canvas is None or not canvas.isVisible():
            return
        if {"selection", "active_layer", "layers"} & set(event.reasons):
            canvas.sync_visible_lines_to_points_selection()
