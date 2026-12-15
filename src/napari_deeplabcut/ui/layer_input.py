"""The plugin's keyboard and mouse input on a keypoint layer and its viewer.

The lifecycle manager (core) attaches a keypoint layer's runtime but does not know
about input: Keypoint controls hand it these two installers, so core never imports
the ui or config layers that define the bindings and the mouse scheme.
"""

from __future__ import annotations

from typing import Any

from napari_deeplabcut.config.keybinds import install_points_layer_keybindings, install_viewer_keybindings
from napari_deeplabcut.ui.mouse_scheme import install_mouse_scheme

__all__ = ["install_layer_input", "install_viewer_input"]


def install_layer_input(layer, *, controls: Any, store: Any, viewer) -> None:
    """Key bindings and the mouse scheme on one keypoint layer."""
    install_points_layer_keybindings(layer, controls, store, viewer)
    install_mouse_scheme(layer, viewer=viewer, store=store)


def install_viewer_input(viewer) -> None:
    """The viewer-wide key bindings (once per viewer; the manager remembers)."""
    install_viewer_keybindings(viewer)
