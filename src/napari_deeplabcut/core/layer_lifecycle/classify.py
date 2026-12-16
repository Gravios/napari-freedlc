"""What kind of keypoint layer a layer is, for the lifecycle manager.

Each answer comes from the layer's record (core/layer_record.py) or its metadata model;
none needs the manager's state, so they are plain functions. The manager keeps them as
static methods too, for its callers.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from napari.layers import Points
from pydantic import ValidationError

from ...core.layer_record import LayerRole, record_of
from ...core.metadata import read_points_meta
from .display_settings import PointsDisplaySource

logger = logging.getLogger(__name__)


def is_multianimal(layer) -> bool:
    """A keypoint layer with named individuals."""
    return isinstance(layer, Points) and record_of(layer).multi_animal


def is_config_placeholder_points_layer(layer: Any) -> bool:
    """A keypoint schema with no markers yet: what opening a config.yaml or project.toml gives."""
    if layer is None or not isinstance(layer, Points):
        return False
    if record_of(layer).role is not LayerRole.SCHEMA:
        return False
    try:
        data = np.asarray(layer.data) if layer.data is not None else np.empty((0, 3))
    except (TypeError, ValueError):
        data = np.empty((0, 3))
    return data.size == 0


def is_machine_label_layer(layer: Any) -> bool:
    """A workspace video's proposals layer: the model's markers."""
    return isinstance(layer, Points) and record_of(layer).role is LayerRole.PROPOSALS


def is_tracking_result_layer(layer: Any) -> bool:
    """Markers a tracker made."""
    return isinstance(layer, Points) and record_of(layer).role is LayerRole.TRACKING_RESULT


def points_display_role(layer: Any) -> PointsDisplaySource | None:
    """How a Points layer is drawn when its role asks for it (tracking results, proposals)."""
    if is_tracking_result_layer(layer):
        return PointsDisplaySource.TRACKING_RESULT
    if is_machine_label_layer(layer):
        return PointsDisplaySource.MACHINE_LABELS
    return None


def has_keypoint_header(layer: Points) -> bool:
    """The layer's metadata is valid and holds a keypoint schema."""
    res = read_points_meta(layer, migrate_legacy=True, drop_controls=True, drop_header=False)
    if isinstance(res, ValidationError) or getattr(res, "header", None) is None:
        logger.debug("Points layer %r has no valid keypoint schema: %s", getattr(layer, "name", layer), res)
        return False
    return True
