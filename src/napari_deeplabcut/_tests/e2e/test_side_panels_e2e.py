"""Collapsing the side panels (ui/side_panels.py)."""

from __future__ import annotations

from napari.utils.key_bindings import coerce_keybinding
from qtpy.QtWidgets import QApplication

from napari_deeplabcut.ui.side_panels import LEFT, RIGHT, side_panels_of


def _shown(panels, side):
    return [dock for dock in panels.docks(side) if not dock.isHidden()]


def test_each_side_collapses_and_comes_back_as_it_was(viewer, keypoint_controls, keypoint_controls_dock):
    panels = side_panels_of(viewer)
    assert panels is keypoint_controls.side_panels
    left_before = _shown(panels, LEFT)
    assert left_before and keypoint_controls_dock in _shown(panels, RIGHT)

    panels.toggle(LEFT)
    assert _shown(panels, LEFT) == [] and panels.collapsed(LEFT) and panels.actions[LEFT].isChecked()
    assert keypoint_controls_dock in _shown(panels, RIGHT)  # the other side stays
    QApplication.processEvents()
    assert panels.collapse_button(LEFT) is None  # its title bar is hidden with it

    panels.toggle(LEFT)
    assert _shown(panels, LEFT) == left_before and not panels.actions[LEFT].isChecked()

    panels.actions[RIGHT].trigger()  # View > Hide right panels
    assert keypoint_controls_dock.isHidden()
    strip = panels.strips[RIGHT]
    strip.actions()[0].trigger()  # the strip's top button brings it back
    assert not keypoint_controls_dock.isHidden()


def test_a_panel_closed_before_stays_closed(viewer, keypoint_controls):
    panels = side_panels_of(viewer)
    first, *others = _shown(panels, LEFT)
    first.hide()
    panels.toggle(LEFT)
    panels.toggle(LEFT)
    assert first.isHidden() and all(not dock.isHidden() for dock in others)


def test_ctrl_b_hides_both_sides_and_brings_them_back(viewer, keypoint_controls, keypoint_controls_dock):
    panels = side_panels_of(viewer)
    callback = viewer.keymap[coerce_keybinding("Ctrl+B")]
    callback(viewer)
    assert _shown(panels, LEFT) == [] and keypoint_controls_dock.isHidden()
    callback(viewer)
    assert _shown(panels, LEFT) and not keypoint_controls_dock.isHidden()


def _strip_action(panels, side, text_start):
    return next(a for a in panels.strips[side].actions() if (a.toolTip() or a.text()).startswith(text_start))


def test_a_collapsed_side_shows_a_strip_of_its_buttons(viewer, keypoint_controls, qtbot, tmp_path):
    from ..workspace_utils import FRAMES, labels_long, make_workspace

    viewer.open(str(make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: keypoint_controls.fdlc_panel.isVisibleTo(keypoint_controls), timeout=5_000)
    panels = side_panels_of(viewer)
    assert not panels.strips[RIGHT].isVisibleTo(panels.strips[RIGHT].parentWidget())

    panels.toggle_all()
    strip = panels.strips[RIGHT]
    assert strip.isVisibleTo(strip.parentWidget()) and panels.strips[LEFT].isVisibleTo(strip.parentWidget())
    label = next(a for a in strip.actions() if a.text() == keypoint_controls.fdlc_panel.button.text())
    assert label.isVisible() and label.isEnabled() == keypoint_controls.fdlc_panel.button.isEnabled()
    stop = next(a for a in strip.actions() if a.text() == "Stop")
    assert not stop.isVisible()  # as in the panel: only while FreeDLC runs

    trails = next(a for a in strip.actions() if a.text() == "Show trails")
    trails.trigger()
    assert keypoint_controls._trail_cb.isChecked() and trails.isChecked()

    store = keypoint_controls.get_layer_store(viewer.layers.selection.active)
    before = store.current_keypoint
    _strip_action(panels, RIGHT, "Keypoint to place").trigger()
    assert store.current_keypoint != before
    qtbot.waitUntil(lambda: store.current_keypoint.label in _strip_action(panels, RIGHT, "Keypoint").toolTip())

    labels = viewer.layers.selection.active
    eye = _strip_action(panels, LEFT, "Hide the active layer")
    eye.trigger()
    assert not labels.visible
    _strip_action(panels, LEFT, "Select the layer below").trigger()
    assert viewer.layers.selection.active is not labels

    panels.toggle_all()
    assert not strip.isVisibleTo(strip.parentWidget())


def test_the_panels_start_collapsed_unless_left_shown(make_napari_viewer_proxy, side_panels_collapsed, qtbot):
    side_panels_collapsed["value"] = True
    viewer = make_napari_viewer_proxy()
    _dock, controls = viewer.window.add_plugin_dock_widget("napari-deeplabcut", "Keypoint controls")
    panels = side_panels_of(viewer)
    qtbot.waitUntil(lambda: panels.collapsed(LEFT) and panels.collapsed(RIGHT), timeout=2_000)
    assert _shown(panels, LEFT) == [] and _dock.isHidden()

    panels.toggle_all()  # both shown: the next start shows them
    assert not side_panels_collapsed["value"] and not _dock.isHidden()
    panels.toggle(RIGHT)  # one collapsed: the next start collapses
    assert side_panels_collapsed["value"]


def test_each_sides_top_panel_has_a_collapse_button_at_its_outer_corner(
    viewer, keypoint_controls, keypoint_controls_dock, qtbot
):
    from napari_deeplabcut.napari_compat.window import dock_title_bar_layout

    panels = side_panels_of(viewer)
    qtbot.waitUntil(lambda: None not in (panels.collapse_button(LEFT), panels.collapse_button(RIGHT)), timeout=2_000)
    right = panels.collapse_button(RIGHT)
    title = dock_title_bar_layout(keypoint_controls_dock)
    assert title.indexOf(right) == title.count() - 1  # top right: after the panel's name
    left = panels.collapse_button(LEFT)
    left_title = left.parentWidget().layout()
    assert left_title.indexOf(left) == 0  # top left: before napari's buttons
    assert "Ctrl+B" in right.toolTip()

    right.click()
    assert keypoint_controls_dock.isHidden() and panels.collapsed(RIGHT)
    qtbot.waitUntil(lambda: panels.collapse_button(RIGHT) is None, timeout=2_000)
    panels.set_collapsed(RIGHT, False)  # back, with its button
    qtbot.waitUntil(lambda: panels.collapse_button(RIGHT) is not None, timeout=2_000)


def test_the_collapse_button_follows_the_top_panel(viewer, keypoint_controls, keypoint_controls_dock, qtbot):
    panels = side_panels_of(viewer)
    qtbot.waitUntil(lambda: panels.collapse_button(RIGHT) is not None, timeout=2_000)
    keypoint_controls_dock.setFloating(True)  # napari gives it a new title bar; the side has no panel left
    qtbot.waitUntil(lambda: panels.collapse_button(RIGHT) is None, timeout=2_000)
    keypoint_controls_dock.setFloating(False)
    qtbot.waitUntil(lambda: panels.collapse_button(RIGHT) is not None, timeout=2_000)
    assert panels.collapse_button(RIGHT).window() is keypoint_controls_dock.window()


def test_a_panel_docked_while_starting_collapses_with_its_side(make_napari_viewer_proxy, side_panels_collapsed, qtbot):
    from qtpy.QtWidgets import QLabel

    side_panels_collapsed["value"] = True
    viewer = make_napari_viewer_proxy()
    _dock, _controls = viewer.window.add_plugin_dock_widget("napari-deeplabcut", "Keypoint controls")
    panels = side_panels_of(viewer)
    qtbot.waitUntil(lambda: panels.collapsed(RIGHT), timeout=2_000)
    late = viewer.window.add_dock_widget(QLabel("late"), name="late", area="right")  # docked a moment later
    qtbot.waitUntil(late.isHidden, timeout=2_000)
    assert panels.collapsed(RIGHT)

    panels._absorbing = False  # later on, opening a panel there brings the side back
    other = viewer.window.add_dock_widget(QLabel("opened"), name="opened", area="right")
    qtbot.waitUntil(lambda: not panels.collapsed(RIGHT), timeout=2_000)
    assert not other.isHidden() and not late.isHidden() and not _dock.isHidden()


def test_the_trajectory_panel_is_hidden_whole_until_shown(viewer, keypoint_controls, qtbot):
    trajectory = keypoint_controls.trajectory
    qtbot.waitUntil(lambda: trajectory.dock is not None, timeout=2_000)
    assert trajectory.dock.isHidden()  # no empty title bar left on the side
    trajectory.checkbox.setEnabled(True)
    trajectory.checkbox.setChecked(True)
    assert not trajectory.dock.isHidden()
    trajectory.checkbox.setChecked(False)
    assert trajectory.dock.isHidden()
