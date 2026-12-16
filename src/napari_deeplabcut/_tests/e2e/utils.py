"""Helpers for the end-to-end tests: tiny images and configs, and the colour policy of a layer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from napari.layers import Points

from napari_deeplabcut.config.settings import (
    DEFAULT_MULTI_ANIMAL_INDIVIDUAL_CMAP,
    DEFAULT_SINGLE_ANIMAL_CMAP,
)
from napari_deeplabcut.core.keypoints import build_color_cycles
from napari_deeplabcut.core.models import KeypointSchema
from napari_deeplabcut.ui.color_scheme_display import _to_hex


def _write_minimal_png(path: Path, *, shape=(64, 64, 3)) -> None:
    """Write a tiny RGB image to satisfy the folder reader."""
    from skimage.io import imsave

    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros(shape, dtype=np.uint8)
    img[8:24, 8:24, 0] = 255
    imsave(str(path), img, check_contrast=False)


def _write_minimal_config(tmp_path: Path, *, colormap: str = "viridis") -> Path:
    """A DeepLabCut config.yaml with two bodyparts, opened as a keypoint schema."""
    import yaml

    project = tmp_path / "project"
    project.mkdir(parents=True, exist_ok=True)
    cfg = {
        "scorer": "John",
        "bodyparts": ["bodypart1", "bodypart2"],
        "dotsize": 8,
        "pcutoff": 0.6,
        "colormap": colormap,
    }
    config_path = project / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return config_path


def _set_or_add_bodypart_xy(points_layer: Points, store, bodypart: str, *, x: float, y: float, frame: int = 0):
    """
    Cross-version helper:
    - If the bodypart already exists as a row (possibly NaN placeholder), update it.
    - Otherwise, add a new point for that bodypart via the store/Points.add.
    """
    labels = np.asarray(points_layer.properties.get("label", []), dtype=object)
    mask = labels == bodypart

    if mask.any():
        data = np.array(points_layer.data, copy=True)  # (frame, y, x)
        data[mask, 1] = y
        data[mask, 2] = x
        points_layer.data = data
        return

    from napari_deeplabcut.core import keypoints

    store.current_keypoint = keypoints.Keypoint(bodypart, "")
    points_layer.add(np.array([float(frame), float(y), float(x)], dtype=float))


def _header_model_from_layer(layer) -> KeypointSchema:
    hdr = layer.metadata.get("header")
    if hdr is None:
        raise AssertionError("Expected header in layer metadata")
    return hdr if isinstance(hdr, KeypointSchema) else KeypointSchema.coerce(hdr)


def _is_multianimal_header(header: KeypointSchema) -> bool:
    inds = list(getattr(header, "individuals", []) or [])
    return bool(inds and str(inds[0]) != "")


def _config_colormap_from_layer(layer) -> str:
    md = layer.metadata or {}
    cmap = md.get("config_colormap")
    if isinstance(cmap, str) and cmap:
        return cmap
    return DEFAULT_SINGLE_ANIMAL_CMAP


def _cycles_from_policy(layer) -> dict[str, dict[str, np.ndarray]]:
    """
    Compute expected cycles from the new centralized color policy.

    Source of truth:
    - layer header
    - metadata['config_colormap']
    - multi-animal id coloring uses DEFAULT_MULTI_ANIMAL_INDIVIDUAL_CMAP
    """
    header = _header_model_from_layer(layer)
    config_cmap = _config_colormap_from_layer(layer)

    config_cycles = build_color_cycles(header, config_cmap) or {}

    if _is_multianimal_header(header):
        individual_cycles = build_color_cycles(header, DEFAULT_MULTI_ANIMAL_INDIVIDUAL_CMAP) or {}
    else:
        individual_cycles = config_cycles

    return {
        "label": config_cycles.get("label", {}),
        "id": individual_cycles.get("id", {}),
    }


def _scheme_from_policy(layer, prop: str, names: list[str]) -> dict[str, str]:
    cycles = _cycles_from_policy(layer)
    mapping = cycles.get(prop, {})
    return {name: _to_hex(mapping[name]) for name in names if name in mapping}
