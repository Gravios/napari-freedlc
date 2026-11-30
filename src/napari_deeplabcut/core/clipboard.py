"""Copy and paste keypoints (Ctrl+C, Ctrl+V on a keypoint layer).

Copying takes the selected markers -- positions, features (bodypart, individual,
likelihood, ...) and per-point styles -- into one clipboard for the session. Pasting
puts them on the frame on screen, in the active keypoint layer (the one copied from
or another), at the same image positions:

- a keypoint the frame already has is not pasted again (no duplicates);
- the pasted markers are selected, and the paste is one step of the edit history.

Only public napari API is used: the layer's ``data``, ``features`` and per-point
arrays, and the viewer's current step.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from napari.layers import Points

logger = logging.getLogger(__name__)

__all__ = ["Clipboard", "clipboard", "copy_selected", "paste"]

#: per-point arrays copied with the markers
_STYLES = ("size", "symbol", "border_width", "shown")


@dataclass(frozen=True)
class Clipboard:
    data: np.ndarray  # (n, ndim) positions, as copied
    features: pd.DataFrame
    styles: dict  # name -> (n,) array

    def __len__(self) -> int:
        return len(self.data)


_held: list[Clipboard] = []


def clipboard() -> Clipboard | None:
    """What was copied last, or None."""
    return _held[-1] if _held else None


def copy_selected(layer: Points) -> int:
    """Copy the selected markers of ``layer``; return how many."""
    rows = sorted(int(i) for i in layer.selected_data)
    if not rows:
        return 0
    data = np.asarray(layer.data)[rows].copy()
    features = layer.features.iloc[rows].reset_index(drop=True).copy()
    styles = {}
    for name in _STYLES:
        values = np.asarray(getattr(layer, name))
        if values.ndim >= 1 and len(values) == len(layer.data):
            styles[name] = values[rows].copy()
    _held[:] = [Clipboard(data, features, styles)]
    return len(rows)


def _keys(features: pd.DataFrame) -> list[tuple[str, str]]:
    labels = features["label"] if "label" in features else pd.Series([""] * len(features))
    ids = features["id"] if "id" in features else pd.Series([""] * len(features))
    return [(str(label), "" if pd.isna(i) else str(i)) for label, i in zip(labels, ids, strict=False)]


def paste(layer: Points, viewer) -> int:
    """Paste the clipboard into ``layer`` on the frame on screen; return how many markers came."""
    held = clipboard()
    if held is None or not len(held):
        return 0
    step = np.asarray(viewer.dims.current_step, dtype=float)
    displayed = list(viewer.dims.displayed)
    data = np.asarray(layer.data)
    on_screen = np.ones(len(data), dtype=bool)
    for axis in range(min(data.shape[1] if data.ndim == 2 else 0, len(step))):
        if axis not in displayed:
            on_screen &= data[:, axis] == step[axis]
    present = set(_keys(layer.features.iloc[np.flatnonzero(on_screen)])) if len(data) else set()
    take = [key not in present for key in _keys(held.features)]
    if not any(take):
        return 0
    rows = held.data[np.asarray(take)].copy()
    ndim = layer.ndim
    if rows.shape[1] != ndim:
        logger.debug("Clipboard has %d dims, layer %d: not pasted", rows.shape[1], ndim)
        return 0
    for axis in range(ndim):
        if axis not in displayed and axis < len(step):
            rows[:, axis] = step[axis]  # onto the frame on screen

    before = len(data)
    styles = {}
    for name, values in held.styles.items():
        current = np.asarray(getattr(layer, name))
        if len(current) == before:
            styles[name] = np.concatenate([current, values[np.asarray(take)]])
    features = pd.concat(
        [layer.features, held.features.iloc[np.flatnonzero(take)].reindex(columns=layer.features.columns)],
        ignore_index=True,
    )  # read before the data is set: napari resizes the features then
    layer.data = np.vstack([data, rows]) if before else rows
    layer.features = features
    for name, values in styles.items():
        setattr(layer, name, values)
    layer.refresh_colors(update_color_mapping=False)
    layer.selected_data = set(range(before, before + len(rows)))
    return len(rows)
