"""Everything that touches napari internals, kept in one package so a napari release that moves
them breaks one place: the layer controls tweaks and the add wrapper (``points_layer``), the
window parts without public API (``window``), and the colour-guessing patch (``color``).
Last checked against napari 0.10.0.
"""

from __future__ import annotations

from .color import patch_color_manager_guess_continuous
from .points_layer import apply_points_layer_ui_tweaks, install_add_wrapper

__all__ = [
    "patch_color_manager_guess_continuous",
    "apply_points_layer_ui_tweaks",
    "install_add_wrapper",
]
