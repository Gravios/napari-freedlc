"""Coloring a keypoint layer's markers by bodypart or individual.

The colour scheme panel's resolver says which colour cycles a layer has and which
property (bodypart or individual) the colour mode picks; :class:`PointsColoring`
applies them to the layer. core/layers.recolor_by_bodypart reaches it through
``keypoints.coloring_of(layer)``, so core never calls into the widget.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
from napari.layers import Points

from napari_deeplabcut.core import keypoints
from napari_deeplabcut.core.layers import properties_of

logger = logging.getLogger(__name__)


class PointsColoring:
    """Applies the colour scheme to keypoint layers."""

    def __init__(self, viewer, resolver: Callable[[], object], schedule_once: Callable[..., None]) -> None:
        self.viewer = viewer
        self._resolver = resolver  # the colour scheme panel's resolver (made after this)
        self._schedule_once = schedule_once
        self._pending: set[Points] = set()

    def apply(self, layer: Points) -> None:
        """Color the layer's markers from its colour cycles, by bodypart or individual as the colour mode says."""
        resolver = self._resolver()
        cycles = resolver.get_face_color_cycles(layer)
        if not cycles:
            try:
                layer.face_color_mode = "direct"
            except Exception:
                logger.debug("Could not switch the layer to direct colours", exc_info=True)
                pass
            return

        prop = resolver.get_active_color_property(layer)
        if prop not in cycles or not cycles[prop]:
            return

        props = properties_of(layer)
        values = props.get(prop, None)

        # id mode on single-animal / blank ids -> fallback to label
        if prop == "id":
            try:
                vals = np.asarray(values, dtype=object).ravel() if values is not None else np.array([], dtype=object)
                if len(vals) == 0 or all(v in ("", None) or keypoints.is_nan_value(v) for v in vals):
                    prop = "label"
                    values = props.get("label", None)
            except (TypeError, ValueError):
                prop = "label"
                values = props.get("label", None)

        if values is None or len(values) == 0 or keypoints.array_has_nan(values):
            try:
                layer.face_color_mode = "direct"
            except Exception:
                logger.debug("Could not switch the layer to direct colours", exc_info=True)
                pass
            return

        try:
            layer.face_color = prop
            layer.face_color_cycle = cycles[prop]
            layer.face_color_mode = "cycle"
            layer.events.face_color()
        except Exception:
            logger.debug("Could not colour the layer by its property; colouring directly", exc_info=True)
            try:
                layer.face_color_mode = "direct"
            except Exception:
                logger.debug("Could not switch the layer to direct colours", exc_info=True)
                pass

    def resolved_cycle(self, layer: Points) -> dict:
        """
        Return the resolved category->color mapping used by the points layer,
        so trails match the exact displayed colors.
        """
        resolver = self._resolver()
        cycles = resolver.get_face_color_cycles(layer) or {}

        prop = resolver.get_active_color_property(layer)
        props = properties_of(layer)
        values = props.get(prop)

        if prop == "id":
            try:
                vals = np.asarray(values, dtype=object).ravel() if values is not None else np.array([], dtype=object)
                if len(vals) == 0 or all(v in ("", None) or keypoints.is_nan_value(v) for v in vals):
                    prop = "label"
            except (TypeError, ValueError):
                prop = "label"

        cycle = cycles.get(prop, {}) or {}
        return {str(k): np.asarray(v, dtype=float) for k, v in cycle.items()}

    def schedule(self, layer: Points) -> None:
        """Recolor the layer on the next event-loop turn (once, however often asked before then)."""
        if layer in self._pending:
            return

        self._pending.add(layer)

        self._schedule_once(f"recolor_{layer.name}", 0, self._flush)

    def _flush(self) -> None:
        pending = tuple(self._pending)
        self._pending.clear()
        for layer in pending:
            try:
                if layer not in self.viewer.layers:
                    continue
                self.apply(layer)
            except RuntimeError:
                logger.debug("Skipping recolor for deleted/tearing-down layer", exc_info=True)
            except Exception:
                logger.debug("Failed deferred recolor", exc_info=True)
