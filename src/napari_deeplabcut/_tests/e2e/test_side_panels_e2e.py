"""Collapsing the side panels (ui/side_panels.py)."""

from __future__ import annotations

from napari.utils.key_bindings import coerce_keybinding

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
    assert panels.buttons[LEFT].text() == "▶ Layers"

    panels.toggle(LEFT)
    assert _shown(panels, LEFT) == left_before and not panels.actions[LEFT].isChecked()

    panels.actions[RIGHT].trigger()  # View > Hide right panels
    assert keypoint_controls_dock.isHidden()
    panels.buttons[RIGHT].click()  # the status-bar button brings it back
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
