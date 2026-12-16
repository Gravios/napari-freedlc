# src/napari_deeplabcut/napari_compat/points_layer.py
from __future__ import annotations

import logging
from types import MethodType

from napari_deeplabcut.napari_compat.window import layer_controls_of

logger = logging.getLogger(__name__)


def apply_points_layer_ui_tweaks(viewer, layer, *, dropdown_cls, plt_module) -> object | None:
    """
    Returns
    -------
    object | None
        The created colormap selector, or None if unavailable.
    """
    point_controls = layer_controls_of(viewer, layer)
    if point_controls is None:
        return None

    widgets_to_hide = [
        ("_face_color_control", "face_color_edit"),
        ("_face_color_control", "face_color_label"),
        ("_border_color_control", "border_color_edit"),
        ("_border_color_control", "border_color_edit_label"),
    ]

    for parent_attr, widget_attr in widgets_to_hide:
        try:
            parent = getattr(point_controls, parent_attr)
            widget = getattr(parent, widget_attr)
            widget.hide()
        except Exception:
            logger.debug(
                "Failed to hide widget %s.%s in point controls",
                parent_attr,
                widget_attr,
                exc_info=True,
            )

    # keypoint layers are labeled with the plugin's mouse scheme, which has no modes
    # (ui/mouse_scheme.py): the row of mode buttons goes, with napari's delete button
    # (the middle button and Backspace delete markers)
    for name in ("delete_button", "addition_button", "select_button", "panzoom_button", "transform_button"):
        button = getattr(point_controls, name, None)
        if button is not None and hasattr(button, "hide"):
            button.hide()
    button_grid = getattr(point_controls, "button_grid", None)
    try:
        if button_grid is not None:
            point_controls.layout().setRowVisible(button_grid, False)  # and the row's spacing
    except Exception:
        logger.debug("Failed to hide the mode button row in point controls", exc_info=True)

    try:
        cmap_source = plt_module.colormaps
        if callable(cmap_source):
            cmap_source = cmap_source()

        # Normalize explicitly to strings for safety/readability.
        cmap_names = [str(name) for name in cmap_source]

        colormap_selector = dropdown_cls(cmap_names, point_controls)
        if hasattr(colormap_selector, "update_to"):
            colormap_selector.update_to(layer.metadata.get("colormap_name", "viridis"))
        point_controls.layout().addRow("colormap", colormap_selector)
        return colormap_selector
    except Exception as e:
        logger.debug("Failed to add colormap selector: %r", e, exc_info=True)
        return None


def install_add_wrapper(layer, *, add_impl, schedule_recolor) -> None:
    """
    Wrap layer.add to schedule recolor after add.

    Parameters
    ----------
    add_impl
        Callable like keypoints._add bound to store.
    schedule_recolor
        Callable(layer) -> None.
    """
    try:

        def add_and_recolor(this, *args, **kwargs):
            res = add_impl(*args, **kwargs)
            try:
                schedule_recolor(this)
            except Exception:
                logger.debug("Could not schedule the recolouring of an added point", exc_info=True)
                pass
            return res

        layer.add = MethodType(add_and_recolor, layer)
    except Exception as e:
        logger.debug("Skipping add wrapper install: %r", e)
