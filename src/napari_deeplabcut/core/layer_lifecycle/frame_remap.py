"""Fitting a layer's frame numbers to the session's frames (core/remap.py does the matching)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from napari.layers import Points, Tracks

from ...core.edit_history import not_an_edit
from ...core.layer_record import frame_paths, set_frame_paths
from ...core.layer_versioning import mark_layer_presentation_changed
from ...core.metadata import apply_image_context
from ...core.models import ImageMetadata
from ...core.project_paths import PathMatchPolicy
from ...core.remap import remap_layer_data_by_paths

logger = logging.getLogger(__name__)


def fit_layer_to_frames(layer: Any, image_meta: ImageMetadata) -> None:
    """Renumber a non-image layer's frame axis to the session's frames (image_meta.paths).

    The layer's own frame paths say which image each of its frame numbers stands for; its
    data is remapped to the session's numbering by matching those paths, and it takes the
    session's image context (root, shape, name). A layer with no frame paths keeps its numbering.
    """
    try:
        new_paths = image_meta.paths
        if not new_paths:
            return

        old_paths = frame_paths(layer)

        try:
            apply_image_context(layer, image_meta)
        except Exception:
            logger.debug(
                "Failed to sync non-path image metadata for layer=%r",
                getattr(layer, "name", str(layer)),
                exc_info=True,
            )

        if not old_paths:
            logger.debug(
                "Skipping remap for layer=%r: no existing layer metadata paths.",
                getattr(layer, "name", str(layer)),
            )
            return

        time_col = 1 if isinstance(layer, Tracks) else 0

        if logger.isEnabledFor(logging.DEBUG):
            arr_before = np.asarray(layer.data)
            logger.debug(
                "Remap start layer=%r old_paths_len=%s new_paths_len=%s data_shape=%s frame_min=%s frame_max=%s",
                getattr(layer, "name", str(layer)),
                len(old_paths),
                len(new_paths or []),
                getattr(arr_before, "shape", None),
                int(np.nanmin(arr_before[:, time_col])) if arr_before.size else None,
                int(np.nanmax(arr_before[:, time_col])) if arr_before.size else None,
            )

        res = remap_layer_data_by_paths(
            data=layer.data,
            old_paths=old_paths,
            new_paths=new_paths,
            time_col=time_col,
            policy=PathMatchPolicy.ORDERED_DEPTHS,
        )

        logger.debug(
            "Remap result layer=%r changed=%s mapped_count=%s depth=%s message=%s warnings=%s",
            getattr(layer, "name", str(layer)),
            res.changed,
            res.mapped_count,
            res.depth_used,
            res.message,
            res.warnings,
        )

        if res.applied and res.data is not None:
            with not_an_edit(layer):  # fitting the layer to the frames, not the user's edit
                layer.data = res.data

        if res.accept_paths_update:
            set_frame_paths(layer, list(new_paths))
            if isinstance(layer, Points):
                mark_layer_presentation_changed(layer)

        if res.depth_used is None:
            logger.debug("Remap skipped for %s: %s", getattr(layer, "name", str(layer)), res.message)
        else:
            logger.debug(
                "Remap %s for %s (depth=%s, mapped=%s): %s",
                "applied" if res.changed else "accepted-noop",
                getattr(layer, "name", str(layer)),
                res.depth_used,
                res.mapped_count,
                res.message,
            )

    except Exception:
        logger.exception("Failed to remap frame indices for layer %s", getattr(layer, "name", str(layer)))
