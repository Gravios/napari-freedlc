# src/napari_deeplabcut/core/layers.py
from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from napari.layers import Image, Points, Shapes, Tracks
from qtpy.QtCore import QTimer

from napari_deeplabcut.core.keypoints import build_color_cycles
from napari_deeplabcut.core.models import AnnotationKind, DLCHeaderModel
from napari_deeplabcut.events import (
    ActiveLayerChanged,
    LayerEdited,
    LayerInserted,
    LayerRemoved,
    LayersReordered,
    event_bus,
    unwrap,
)

T = TypeVar("T")

logger = logging.getLogger(__name__)


# Helper to populate keypoint layer properties
def populate_keypoint_layer_properties(
    header: DLCHeaderModel,
    *,
    labels: Sequence[str] | None = None,
    ids: Sequence[str] | None = None,
    likelihood: Sequence[float] | None = None,
    paths: list[str] | None = None,
    size: int | None = 8,
    pcutoff: float | None = 0.6,
    colormap: str | None = "viridis",
    bodypart_colors: dict | None = None,
    bodypart_sizes: dict | None = None,
    skeleton: Sequence[Sequence[str]] | None = None,
) -> dict:
    """
    Populate metadata and display properties for a keypoint Points layer.

    Notes
    -----
    - Single-animal DLC: "individuals" level is effectively absent; we represent
      that as ids[0] == "" (falsy) => color/text by label.
    - Multi-animal DLC: ids[0] is a non-empty individual identifier => color/text by id.
    - Must accept empty labels/ids/likelihood and must not assume ≥ 1 entry.
    - ``bodypart_colors``/``bodypart_sizes`` (from the config) set a marker's color
      and size; they are kept in the metadata so recoloring and resizing honour them.
    - ``skeleton`` (the config's pairs of bodyparts) is kept in the metadata for the
      skeleton overlay (``ui/skeleton_overlay.py``).
    """

    if labels is None:
        labels = header.bodyparts
    if ids is None:
        ids = header.individuals
    if likelihood is None:
        likelihood_arr = np.ones(len(labels), dtype=float)
    else:
        likelihood_arr = np.asarray(likelihood, dtype=float)

    # 1) Normalize inputs to plain lists (Series-safe)
    #    This prevents pandas Series truthiness errors.
    labels_list = list(labels) if labels is not None else []
    ids_list = list(ids) if ids is not None else []

    # 2) Likelihood: always numeric ndarray for vector ops
    if likelihood is None:
        likelihood_arr = np.ones(len(labels_list), dtype=float)
    else:
        likelihood_arr = np.asarray(list(likelihood), dtype=float)

    # 3) Determine single vs multi animal:
    #    - empty ids => treat as single-animal (label-based)
    #    - ids[0] == "" => also single-animal (label-based)
    first_id = ids_list[0] if len(ids_list) > 0 else ""
    use_id = bool(first_id)

    face_color_cycle_maps = build_color_cycles(header, colormap, overrides=bodypart_colors)
    face_color_prop = "id" if use_id else "label"

    return {
        "name": "keypoints",
        "text": "{id}–{label}" if use_id else "label",
        "properties": {
            "label": list(labels),
            "id": list(ids),
            "likelihood": likelihood_arr,
            "valid": likelihood_arr > pcutoff,
        },
        "face_color_cycle": face_color_cycle_maps[face_color_prop],
        "face_color": face_color_prop,
        "face_colormap": colormap,
        "border_color": "valid",
        "border_color_cycle": ["black", "red"],
        "border_width": 0,
        "border_width_is_relative": False,
        "size": size,
        "metadata": {
            "header": header,
            "face_color_cycles": face_color_cycle_maps,
            "colormap_name": colormap,
            "paths": paths or [],
            "bodypart_colors": dict(bodypart_colors or {}),
            "bodypart_sizes": {str(k): float(v) for k, v in (bodypart_sizes or {}).items()},
            "skeleton": skeleton_edges(skeleton),
        },
    }


def skeleton_edges(skeleton) -> list[list[str]]:
    """A config's ``skeleton`` as pairs of bodypart names; entries that are not pairs are left out."""
    edges = []
    for edge in skeleton or []:
        if isinstance(edge, (list, tuple)) and len(edge) == 2:
            edges.append([str(edge[0]), str(edge[1])])
    return edges


def is_machine_layer(layer) -> bool:
    md = getattr(layer, "metadata", {}) or {}
    io = md.get("io") or {}
    k = io.get("kind")
    # allow enum or string
    if k is AnnotationKind.MACHINE:
        return True
    is_machine = str(k).lower() == "machine"
    if is_machine:
        logger.info(
            "A literal 'machine' str was used for io.kind; please use AnnotationKind.MACHINE for better validation."
        )
    return is_machine


# -----------------------------------------------
#  Layer-finding utilities
# -----------------------------------------------
def iter_layers(viewer_or_layers: Any) -> Iterable[Any]:
    """Yield layers from a napari Viewer or an iterable of layers."""
    layers = getattr(viewer_or_layers, "layers", viewer_or_layers)
    return layers


def find_first_layer(
    viewer_or_layers: Any,
    layer_type: type[T],
    predicate: Callable[[T], bool] | None = None,
) -> T | None:
    """Return the first layer of type ``layer_type`` that matches ``predicate``.

    Parameters
    ----------
    viewer_or_layers:
        A napari Viewer, LayerList, or any iterable of layers.
    layer_type:
        The desired layer type (e.g., napari.layers.Points).
    predicate:
        Optional function to further filter matching layers.

    Notes
    -----
    This intentionally mirrors the common pattern used throughout the plugin:
    "iterate viewer.layers in order and pick the first match".
    """
    pred = predicate or (lambda _ly: True)
    for ly in iter_layers(viewer_or_layers):
        if isinstance(ly, layer_type) and pred(ly):
            return ly
    return None


def find_last_layer(
    viewer_or_layers: Any,
    layer_type: type[T],
    predicate: Callable[[T], bool] | None = None,
) -> T | None:
    """Return the last layer of type ``layer_type`` that matches ``predicate``."""
    pred = predicate or (lambda _ly: True)
    last: T | None = None
    for ly in iter_layers(viewer_or_layers):
        if isinstance(ly, layer_type) and pred(ly):
            last = ly
    return last


# --------------------
# Convenience wrappers
# --------------------


def get_first_points_layer(viewer_or_layers: Any) -> Any | None:
    return find_first_layer(viewer_or_layers, Points)


def get_first_image_layer(viewer_or_layers: Any) -> Any | None:
    return find_first_layer(viewer_or_layers, Image)


def get_first_video_image_layer(viewer_or_layers: Any) -> Any | None:
    """First Image layer that looks like a video (>=3D data)."""

    def _is_video(img: Any) -> bool:
        try:
            return hasattr(img, "data") and getattr(img.data, "ndim", 0) >= 3
        except Exception:
            return False

    return find_first_layer(viewer_or_layers, Image, _is_video)


def get_points_layer_with_tables(viewer_or_layers: Any) -> Any | None:
    """First Points layer whose metadata has a non-empty 'tables' entry."""

    def _has_tables(pts: Any) -> bool:
        try:
            md = getattr(pts, "metadata", None) or {}
            return bool(md.get("tables"))
        except Exception:
            return False

    return find_first_layer(viewer_or_layers, Points, _has_tables)


def get_first_shapes_layer(viewer_or_layers: Any) -> Any | None:
    return find_first_layer(viewer_or_layers, Shapes)


def get_first_tracks_layer(viewer_or_layers: Any) -> Any | None:
    return find_first_layer(viewer_or_layers, Tracks)


@dataclass(frozen=True)
class LabelProgress:
    labeled_points: int
    total_points: int
    labeled_percent: float
    remaining_percent: float
    frame_count: int
    bodypart_count: int
    individual_count: int
    completed_frames: int
    completed_percent: float
    incomplete_frames: tuple[int, ...]
    incomplete_frames_by_individual: dict[str, int]
    missing_points_by_individual: dict[str, int]


def _get_header_model_from_metadata(md: dict) -> DLCHeaderModel | None:
    if not isinstance(md, dict):
        return None

    hdr = md.get("header")
    if hdr is None:
        return None

    if isinstance(hdr, DLCHeaderModel):
        return hdr

    if isinstance(hdr, dict):
        try:
            return DLCHeaderModel.model_validate(hdr)
        except Exception:
            return None

    try:
        return DLCHeaderModel(columns=hdr)
    except Exception:
        return None


def get_uniform_point_size(layer: Points, *, default: int = 6) -> int:
    """The layer's marker size: the median size of points whose bodypart has no size of its own.

    Bodyparts sized individually (``bodypart_sizes`` in the metadata) are left out, so a
    layer whose snout markers are 12 and the rest 6 reports 6. With every point sized
    individually, or no points, the metadata's ``dotsize`` is used, else ``default``.
    """
    size = getattr(layer, "size", default)
    md = getattr(layer, "metadata", None) or {}
    own = md.get("bodypart_sizes") or {}
    try:
        arr = np.asarray(size, dtype=float).ravel()
        if own and arr.size:
            labels = np.asarray((getattr(layer, "properties", {}) or {}).get("label", []), dtype=object)
            if len(labels) == arr.size:
                arr = arr[~np.isin(labels.astype(str), [str(k) for k in own])]
            if arr.size == 0:
                dotsize = md.get("dotsize")
                return int(round(float(dotsize))) if dotsize is not None else default
        if arr.size == 0:
            return default
        return int(round(float(np.nanmedian(arr))))
    except Exception:
        try:
            return int(round(float(size)))
        except Exception:
            return default


def set_uniform_point_size(layer: Points, size: int) -> None:
    """Size every point ``size``, except bodyparts the config sizes individually."""
    md = getattr(layer, "metadata", None)
    if isinstance(md, dict):
        md["dotsize"] = float(size)
    if not apply_bodypart_sizes(layer):
        # Scalar assignment keeps it lightweight and applies uniformly.
        layer.size = float(size)


def keypoint_keys(features) -> list[tuple[str, str]]:
    """``(bodypart, individual)`` of each row of a keypoint layer's features (individual "" when none)."""
    import pandas as pd

    labels = features["label"] if "label" in features else pd.Series([""] * len(features))
    ids = features["id"] if "id" in features else pd.Series([""] * len(features))
    return [(str(label), "" if pd.isna(i) else str(i)) for label, i in zip(labels, ids, strict=False)]


def set_markers(layer: Points, data, features, styles: dict | None = None) -> None:
    """Make ``layer``'s markers ``data`` (full positions, frame first) with ``features``.

    Every change of a keypoint layer's markers goes through here (Label frame with
    fdlc, paste, removing a frame and undoing it, reloading proposals, undo and redo),
    in the order napari needs: the selection cleared (its indices would mean other
    markers), the data, then the features (napari resizes them to the data, from the
    end), then the per-point ``styles`` (``size``, ``symbol``, ... one value per row;
    napari also resizes those from the end, so markers that keep their place in the
    middle need them given), then the colors from the color cycles -- also for a layer
    that was opened empty, which napari leaves without them -- and the presentation.
    Done in one event-loop turn on a keypoint layer, it is one step of the edit history.
    """
    import pandas as pd

    ndim = int(getattr(layer, "ndim", 3) or 3)
    data = np.asarray(data, dtype=float).reshape(-1, ndim)
    features = pd.DataFrame(features).reset_index(drop=True)
    if len(features) != len(data):
        raise ValueError(f"{len(data)} markers but {len(features)} rows of features")
    if len(layer.features.columns):
        features = features.reindex(columns=layer.features.columns)
    layer.selected_data = set()
    layer.data = data
    set_features(layer, features)
    for name, values in (styles or {}).items():
        values = np.asarray(values)
        if values.ndim >= 1 and len(values) == len(data):
            setattr(layer, name, values)
    if len(data) and str(layer.face_color_mode) != "cycle":
        recolor_by_bodypart(layer)
    layer.refresh_colors(update_color_mapping=False)


def new_marker_styles(layer: Points, n: int) -> dict[str, np.ndarray]:
    """The per-point styles napari gives ``n`` added markers: the layer's current ones."""
    return {
        "size": np.full(n, float(layer.current_size)),
        "symbol": np.array([layer.current_symbol] * n, dtype=object),
        "border_width": np.full(n, float(layer.current_border_width)),
        "shown": np.ones(n, dtype=bool),
    }


def _joined_styles(layer: Points, keep: np.ndarray, added: int, styles: dict | None) -> dict[str, np.ndarray]:
    """The kept markers' own styles, then the added markers' (``styles``, else napari's current)."""
    kept = per_point_styles(layer)
    fresh = new_marker_styles(layer, added)
    fresh.update({name: np.asarray(values) for name, values in (styles or {}).items()})
    joined = {}
    for name, values in kept.items():
        new = fresh.get(name)
        if new is not None and len(new) == added:
            joined[name] = np.concatenate([values[keep], new.astype(values.dtype, copy=False)])
    return joined


def append_markers(layer: Points, rows: np.ndarray, features, styles: dict | None = None) -> range:
    """Add markers to ``layer`` (positions ``rows``, their ``features``); return their indices.

    ``styles`` maps a per-point array (``size``, ``symbol``, ...) to the new markers'
    values; without it they get the layer's current style, as napari gives them.
    """
    return keep_and_add_markers(layer, None, rows, features, styles)


def keep_and_add_markers(layer: Points, keep, rows, features, styles: dict | None = None) -> range:
    """Keep ``layer``'s markers where ``keep`` (all when None) and add ``rows``; return the added indices.

    The kept markers keep their features and per-point styles, row by row. One
    :func:`set_markers`, so one step of the edit history.
    """
    import pandas as pd

    data = np.asarray(layer.data, dtype=float)
    keep = np.ones(len(data), dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    ndim = int(getattr(layer, "ndim", 3) or 3)
    rows = np.asarray(rows, dtype=float).reshape(-1, data.shape[1] if data.ndim == 2 and len(data) else ndim)
    added = pd.DataFrame(features).reset_index(drop=True) if len(rows) else pd.DataFrame(columns=layer.features.columns)
    columns = layer.features.columns if len(layer.features.columns) else added.columns
    joined = pd.concat(
        [layer.features[keep].reset_index(drop=True).reindex(columns=columns), added.reindex(columns=columns)],
        ignore_index=True,
    )
    kept = int(keep.sum())
    styles = _joined_styles(layer, keep, len(rows), styles)
    set_markers(layer, np.vstack([data[keep], rows]) if kept else rows, joined, styles)
    return range(kept, kept + len(rows))


def remove_markers(layer: Points, keep) -> None:
    """Keep only ``layer``'s markers where ``keep``, with their features and per-point styles."""
    keep = np.asarray(keep, dtype=bool)
    if keep.all():
        return
    keep_and_add_markers(layer, keep, np.zeros((0, np.asarray(layer.data).shape[1] if len(layer.data) else 3)), None)


def recolor_by_bodypart(layer: Points) -> None:
    """Color ``layer``'s points from its bodypart (or individual) color cycles again.

    A keypoint layer opened with no points is left in napari's ``direct`` color mode,
    since there are no values to cycle through. Points napari adds by a click take the
    current color; points added by setting the data -- a model's markers, a paste --
    would stay transparent. With points to color, this puts the layer back on its
    cycles, as the Keypoint controls' color mode says when the layer has them.
    """
    from napari_deeplabcut.core.keypoints import controls_of

    controls = controls_of(layer)
    if controls is not None and hasattr(controls, "_apply_points_coloring_from_metadata"):
        controls._apply_points_coloring_from_metadata(layer)
        if str(layer.face_color_mode) == "cycle":
            return
    cycles = (layer.metadata or {}).get("face_color_cycles") or {}
    features = layer.features
    prop = "label"
    if "id" in cycles and "id" in features and any(str(v) not in ("", "nan", "None") for v in features["id"]):
        prop = "id"
    if not cycles.get(prop) or prop not in features or features[prop].isna().any():
        return
    layer.face_color = prop
    layer.face_color_cycle = cycles[prop]
    layer.face_color_mode = "cycle"


#: per-point arrays carried by row when markers are taken out (napari resizes them from the end)
#: per-point arrays napari resizes from the end when a layer's data changes length
PER_POINT_STYLES = ("size", "symbol", "border_width", "shown")


def per_point_styles(layer: Points) -> dict[str, np.ndarray]:
    """Copies of ``layer``'s per-point arrays (:data:`PER_POINT_STYLES`) that hold one value per point."""
    n = len(layer.data)
    out = {}
    for name in PER_POINT_STYLES:
        values = np.asarray(getattr(layer, name, None))
        if values.ndim >= 1 and len(values) == n:
            out[name] = values.copy()
    return out


def set_per_point_styles(layer: Points, styles: dict[str, np.ndarray]) -> None:
    """Set the per-point arrays in ``styles`` that fit ``layer``'s points."""
    for name, values in styles.items():
        if len(values) == len(layer.data):
            setattr(layer, name, values)


def set_features(layer: Points, features) -> None:
    """Set ``layer``'s features after its data, as napari wants, without napari's empty-table error.

    Setting a points layer's features to an empty table makes napari take NaN as the
    current value of the color property, and a layer colored by a color cycle then
    fails on it (``KeyError: nan``, raised as the features are set). With no points
    left the data setter has already emptied the features, keeping the current values,
    so an empty table is left unset.
    """
    if len(features) or len(layer.features):
        layer.features = features


def replace_frame_markers(layer: Points, frame: int, rows: np.ndarray, features) -> range:
    """Replace every marker of ``layer`` on ``frame`` with new ones; return the new markers' indices.

    ``rows`` are full positions (frame first). The other markers keep their per-point
    styles, carried by row. One :func:`set_markers`: one step of the edit history.
    """
    data = np.asarray(layer.data)
    keep = data[:, 0].astype(int) != int(frame) if len(data) else np.zeros(0, dtype=bool)
    return keep_and_add_markers(layer, keep, rows, features)


def apply_bodypart_sizes(layer: Points, indices=None) -> bool:
    """Size points by their bodypart's configured size; return False if none is configured.

    Points of bodyparts without a size of their own get the layer's ``dotsize``
    (metadata), else their current size. ``indices`` limits it to those points.
    """
    md = getattr(layer, "metadata", None) or {}
    sizes = md.get("bodypart_sizes") or {}
    if not sizes:
        return False
    labels = np.asarray((getattr(layer, "properties", {}) or {}).get("label", []), dtype=object)
    current = np.array(layer.size, dtype=float, ndmin=1)
    if len(labels) != len(current) or len(current) == 0:
        return False
    default = md.get("dotsize")
    rows = range(len(current)) if indices is None else [int(i) % len(current) for i in indices]
    for i in rows:
        size = sizes.get(str(labels[i]), default)
        if size is not None:
            current[i] = float(size)
    layer.size = current
    return True


_sizes_kept: weakref.WeakSet = weakref.WeakSet()
_styles_shared: weakref.WeakSet = weakref.WeakSet()


def keep_bodypart_sizes(layer: Points) -> None:
    """Give points added later their bodypart's configured size (napari adds at ``current_size``)."""
    if layer in _sizes_kept:
        return
    _sizes_kept.add(layer)

    def _on_data(event, _layer=layer):
        if str(getattr(event, "action", "")) != "added":
            return
        apply_bodypart_sizes(_layer, getattr(event, "data_indices", None))

    layer.events.data.connect(_on_data)


def share_current_style(layer: Points) -> None:
    """Make the layer controls' point size and symbol apply to every marker of a keypoint layer.

    napari applies them to the selected points only (and to points added later); a
    keypoint layer's markers are sized and shaped together. Markers sized 0 stay hidden.
    Selecting markers also sets the current size and symbol, to the selected markers'
    own, with napari's property updates blocked; that is not a choice, and leaves the
    markers as they are (bodypart sizes, rings of unsure markers).
    """
    if layer in _styles_shared:
        return
    _styles_shared.add(layer)

    def _chosen(_layer) -> bool:
        return bool(len(_layer.data)) and getattr(_layer, "_update_properties", True)

    def _on_size(event=None, _layer=layer):
        if _chosen(_layer):
            _layer.size = (np.asarray(_layer.size) > 0) * float(_layer.current_size)

    def _on_symbol(event=None, _layer=layer):
        if _chosen(_layer):
            _layer.symbol = _layer.current_symbol

    layer.events.current_size.connect(_on_size)
    layer.events.current_symbol.connect(_on_symbol)


def infer_frame_count(
    layer: Points, *, preferred_paths: list[str] | None = None, fallback_n_frames: int | None = None
) -> int:
    md = getattr(layer, "metadata", {}) or {}

    paths = preferred_paths or md.get("paths") or []
    if paths:
        return len(paths)
    if fallback_n_frames is not None:
        return fallback_n_frames

    data = np.asarray(getattr(layer, "data", []))
    if data.size == 0:
        return 0

    try:
        # Points layers use frame/time in first column
        return int(np.nanmax(data[:, 0])) + 1
    except Exception:
        return 0


def infer_bodypart_count(layer: Points) -> int:
    hdr = _get_header_model_from_metadata(getattr(layer, "metadata", {}) or {})
    if hdr is None:
        return 0

    try:
        return len([bp for bp in hdr.bodyparts if str(bp) != ""])
    except Exception:
        return 0


def infer_individual_count(layer: Points) -> int:
    """
    Returns the number of valid DLC individuals.

    Single-animal convention:
    - if no individuals are defined
    - or individuals are empty / blank
    => returns 1
    """
    hdr = _get_header_model_from_metadata(getattr(layer, "metadata", {}) or {})
    if hdr is None:
        return 1

    try:
        inds = [str(ind) for ind in hdr.individuals if str(ind) != ""]
        return max(1, len(inds))
    except Exception:
        return 1


def _normalized_slot_id(value) -> str:
    if value in ("", None):
        return ""
    try:
        if np.isnan(value):
            return ""
    except Exception:
        pass
    text = str(value)
    return "" if text.lower() == "nan" else text


def infer_observed_bodypart_names(layer: Points) -> list[str]:
    """
    Ordered unique bodypart labels actually present in the active napari layer.
    """
    props = getattr(layer, "properties", {}) or {}
    labels = np.asarray(props.get("label", []), dtype=object).ravel()

    out: list[str] = []
    seen: set[str] = set()
    for v in dict.fromkeys(labels.tolist()):  # distinct values in first-seen order
        if v in ("", None):
            continue
        text = str(v)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def infer_observed_individual_names(layer: Points) -> list[str]:
    """
    Ordered unique individual ids actually present in the active napari layer.

    Single-animal convention:
    - no ids / blank ids -> ['']
    """
    props = getattr(layer, "properties", {}) or {}
    ids_raw = props.get("id", None)
    if ids_raw is None:
        return [""]

    ids = np.asarray(ids_raw, dtype=object).ravel()

    out: list[str] = []
    seen: set[str] = set()
    for v in dict.fromkeys(ids.tolist()):  # distinct values in first-seen order
        text = _normalized_slot_id(v)
        if text == "":
            continue
        if text in seen:
            continue
        seen.add(text)
        out.append(text)

    return out if out else [""]


def _iter_labeled_slots(layer: Points):
    """
    Yield unique annotatable slots currently represented in the active napari layer.

    Each slot is keyed by:
    - frame index
    - individual id ('' for single-animal / blank ids)
    - bodypart label
    """
    data = np.asarray(getattr(layer, "data", []))
    if data.ndim < 2 or data.shape[1] == 0:
        return

    props = getattr(layer, "properties", {}) or {}
    labels = np.asarray(props.get("label", []), dtype=object).ravel()
    ids_raw = props.get("id", None)

    if ids_raw is None:
        ids = np.array([""] * len(labels), dtype=object)
    else:
        ids = np.asarray(ids_raw, dtype=object).ravel()

    n = min(len(data), len(labels), len(ids))
    for i in range(n):
        try:
            frame = int(data[i, 0])
        except Exception:
            continue

        label_val = labels[i]
        if label_val in ("", None):
            continue
        label = str(label_val)
        if not label:
            continue

        id_text = _normalized_slot_id(ids[i])
        yield (frame, id_text, label)


def _labeled_slot_arrays(layer: Points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The unique slots of :func:`_iter_labeled_slots` as arrays ``(frames, ids, labels)``.

    The same slots, computed without a Python loop over points: labels and ids are
    factorised, and the per-value rules (blank labels skipped, ids normalised) are
    applied to the distinct values only. A NaN label counts as no label.
    """
    import pandas as pd

    empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=object), np.empty(0, dtype=object))
    data = np.asarray(getattr(layer, "data", []))
    if data.ndim < 2 or data.shape[1] == 0:
        return empty
    props = getattr(layer, "properties", {}) or {}
    labels = np.asarray(props.get("label", []), dtype=object).ravel()
    ids_raw = props.get("id", None)
    ids = np.full(len(labels), "", dtype=object) if ids_raw is None else np.asarray(ids_raw, dtype=object).ravel()
    n = min(len(data), len(labels), len(ids))
    if n == 0:
        return empty

    try:
        frames_f = np.asarray(data[:n, 0], dtype=float)
    except (TypeError, ValueError):
        frames_f = np.array([_as_float_or_nan(v) for v in data[:n, 0]])
    keep = np.isfinite(frames_f)

    label_codes, label_values = pd.factorize(pd.Series(labels[:n], dtype=object))
    label_texts = [None if v in ("", None) or str(v) == "" else str(v) for v in label_values]
    label_names, label_index = _text_codes(label_texts)  # code of each distinct value's text, -1 if none
    point_label = np.append(label_index, -1)[label_codes]  # factorize code -1 (None/NaN) -> no label
    keep &= point_label >= 0

    id_codes, id_values = pd.factorize(pd.Series(ids[:n], dtype=object))
    id_names, id_index = _text_codes([_normalized_slot_id(v) for v in id_values])
    blank_id = id_names.index("") if "" in id_names else len(id_names)
    if blank_id == len(id_names):
        id_names.append("")
    point_id = np.append(id_index, blank_id)[id_codes]

    frames = np.trunc(frames_f[keep]).astype(np.int64)  # int(): truncates toward zero
    point_id, point_label = point_id[keep], point_label[keep]
    # unique (frame, id, label), deduplicated on integer codes
    n_ids, n_names = len(id_names), max(len(label_names), 1)
    offset = frames.min() if frames.size else 0
    key = np.sort(((frames - offset) * n_ids + point_id) * n_names + point_label)
    key = key[np.r_[True, key[1:] != key[:-1]]] if key.size else key  # np.unique hashes, ~40x slower
    point_label = key % n_names
    point_id = (key // n_names) % n_ids
    frames = key // (n_names * n_ids) + offset
    return (
        frames,
        np.asarray(id_names, dtype=object)[point_id],
        np.asarray(label_names, dtype=object)[point_label] if label_names else np.empty(0, dtype=object),
    )


def _text_codes(texts: list) -> tuple[list[str], np.ndarray]:
    """Distinct non-None ``texts`` in order, and for each entry its index among them (-1 for None)."""
    names: dict[str, int] = {}
    index = np.full(len(texts), -1, dtype=np.int64)
    for i, text in enumerate(texts):
        if text is not None:
            index[i] = names.setdefault(text, len(names))
    return list(names), index


def _as_float_or_nan(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def compute_label_progress(
    layer: Points, *, fallback_paths: list[str] | None = None, fallback_n_frames: int | None = None
) -> LabelProgress:
    """
    Compute progress for the active napari layer.

    Semantics:
    - Main percentage remains theoretical:
        labeled_points / (frame_count * bodypart_count * individual_count)
    - Richer frame-completion details are computed from the observed slot universe
      currently represented in napari:
        observed_ids × observed_labels
    """
    frame_count = infer_frame_count(layer, preferred_paths=fallback_paths, fallback_n_frames=fallback_n_frames)
    bodypart_count = infer_bodypart_count(layer)
    individual_count = infer_individual_count(layer)

    total_points = frame_count * bodypart_count * individual_count

    # Keep the top-line point percentage as before.
    data = np.asarray(getattr(layer, "data", []))
    labeled_points = int(data.shape[0]) if data.ndim >= 2 else 0

    if total_points > 0:
        labeled_points = min(labeled_points, total_points)
        labeled_percent = 100.0 * labeled_points / total_points
    else:
        labeled_percent = 0.0

    remaining_percent = max(0.0, 100.0 - labeled_percent)

    # Richer completion details based on what is actually represented in napari.
    observed_labels = infer_observed_bodypart_names(layer)
    observed_ids = infer_observed_individual_names(layer)
    expected_ids = observed_ids if observed_ids else [""]
    expected_per_frame = len(expected_ids) * len(observed_labels)

    completed_frames = 0
    incomplete_frames: list[int] = []
    incomplete_frames_by_individual: dict[str, int] = {id_text: 0 for id_text in expected_ids}
    missing_points_by_individual: dict[str, int] = {id_text: 0 for id_text in expected_ids}

    if frame_count > 0 and expected_per_frame > 0:
        # Vectorised over points: this runs on every edit, and a layer of predictions for a
        # whole video holds frames x bodyparts x individuals points.
        frames, id_texts, _labels = _labeled_slot_arrays(layer)
        in_range = (frames >= 0) & (frames < frame_count)
        frames, id_texts, _labels = frames[in_range], id_texts[in_range], _labels[in_range]

        # A frame is complete if it has the expected number of unique (id, label) slots.
        present_per_frame = np.bincount(frames, minlength=frame_count)
        incomplete = np.flatnonzero(present_per_frame < expected_per_frame)
        completed_frames = int(frame_count - incomplete.size)
        incomplete_frames = incomplete.tolist()

        # Missing details for count-incomplete frames, per expected individual.
        n_labels = len(observed_labels)
        for id_text in expected_ids:
            present = np.bincount(frames[id_texts == id_text], minlength=frame_count)[incomplete]
            missing = n_labels - present
            incomplete_frames_by_individual[id_text] = int(np.count_nonzero(missing > 0))
            missing_points_by_individual[id_text] = int(missing[missing > 0].sum())

        completed_percent = 100.0 * completed_frames / frame_count
    else:
        completed_percent = 0.0

    return LabelProgress(
        labeled_points=labeled_points,
        total_points=total_points,
        labeled_percent=labeled_percent,
        remaining_percent=remaining_percent,
        frame_count=frame_count,
        bodypart_count=bodypart_count,
        individual_count=individual_count,
        completed_frames=completed_frames,
        completed_percent=completed_percent,
        incomplete_frames=tuple(incomplete_frames),
        incomplete_frames_by_individual=incomplete_frames_by_individual,
        missing_points_by_individual=missing_points_by_individual,
    )


def infer_folder_display_name(
    active_layer,
    *,
    fallback_root: str | None = None,
) -> str:
    """
    Best-effort label for the current image/video folder context.
    """
    if active_layer is None:
        return "—"

    md = getattr(active_layer, "metadata", {}) or {}

    paths = md.get("paths") or []
    if paths:
        try:
            return Path(paths[0]).expanduser().parent.name or "—"
        except Exception:
            pass

    root = md.get("root") or fallback_root
    if root:
        try:
            return Path(root).expanduser().name or "—"
        except Exception:
            pass

    try:
        src = getattr(getattr(active_layer, "source", None), "path", None)
        if src:
            p = Path(str(src))
            if p.is_file():
                # video source: show parent folder name
                return p.parent.name or p.stem or "—"
            return p.name or "—"
    except Exception:
        pass

    return "—"


# -----------------------------------------------
#  Points interaction observer
# -----------------------------------------------


@dataclass(frozen=True)
class PointsInteractionEvent:
    """
    Structured points-layer interaction event.

    Parameters
    ----------
    viewer:
        The napari viewer.
    layer:
        The active Points layer at the time the event flushes, or None.
    reasons:
        A normalized set of reasons that triggered the event. Typical values
        include {"install"}, {"selection"}, {"active_layer"}, {"layers"},
        and {"content"}, depending on which observer hooks fired.
    """

    viewer: Any
    layer: Points | None
    reasons: frozenset[str]


def capture_points_state(
    layer: Points,
    *,
    include_data: bool = False,
    include_properties: bool = False,
) -> dict[str, Any]:
    """
    Best-effort snapshot helper for future history/undo systems.

    This is intentionally separate from the observer so callers can choose
    whether they want lightweight interaction events or heavier snapshots.
    """
    data = getattr(layer, "data", None)
    try:
        n_points = 0 if data is None else len(data)
    except Exception:
        n_points = 0

    state: dict[str, Any] = {
        "name": getattr(layer, "name", None),
        "selected_data": tuple(sorted(int(i) for i in getattr(layer, "selected_data", set()) or set())),
        "n_points": n_points,
    }

    if include_data:
        try:
            state["data"] = getattr(layer, "data", None).copy()
        except Exception:
            state["data"] = None

    if include_properties:
        try:
            props = getattr(layer, "properties", {}) or {}
            state["properties"] = {k: v.copy() if hasattr(v, "copy") else v for k, v in dict(props).items()}
        except Exception:
            state["properties"] = None

    return state


class PointsInteractionObserver:
    """
    Observe the active napari Points layer and emit coalesced interaction events.

    It follows the viewer's event bus: the active layer, layers inserted, removed or
    reordered, and the selected points of the active Points layer (with
    ``watch_content``, also its data, properties, current properties and mode), which
    the bus's adapter watches on its behalf. Bursts of these are coalesced into one
    callback with a QTimer; the callback's ``reasons`` say what happened.
    """

    #: the layer changes reported as "content" when ``watch_content`` is set
    CONTENT_KINDS = ("data", "properties", "current_properties", "mode")

    def __init__(
        self,
        viewer: Any,
        callback: Callable[[PointsInteractionEvent], None],
        *,
        debounce_ms: int = 0,
        watch_content: bool = False,
    ) -> None:
        self.viewer = viewer
        self.callback = callback
        self.debounce_ms = max(0, int(debounce_ms))
        self.watch_content = watch_content

        self._active_layer: Points | None = None
        self._subscriptions: list[Any] = []
        self._pending_reasons: set[str] = set()

        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._flush)

    # ------------------------------------------------------------------
    # Public lifecycle
    # ------------------------------------------------------------------

    def install(self) -> None:
        """
        Start following the viewer.
        """
        if self._subscriptions:
            return
        bus = event_bus(self.viewer)
        self._subscriptions = [
            bus.subscribe(ActiveLayerChanged, self._on_active_layer_changed, owner=self),
            *(
                bus.subscribe(event_type, self._on_layers_changed, owner=self)
                for event_type in (LayerInserted, LayerRemoved, LayersReordered)
            ),
            bus.subscribe(LayerEdited, self._on_layer_edited, owner=self),
        ]
        self._rebind_active_points_layer()
        self._schedule("install")

    def close(self) -> None:
        """
        Stop following the viewer and stop the timer.
        """
        self._timer.stop()
        for subscription in self._subscriptions:
            subscription.cancel()
        self._subscriptions = []
        self._active_layer = None
        self._pending_reasons.clear()

    # ------------------------------------------------------------------
    # Following the active layer
    # ------------------------------------------------------------------

    def _rebind_active_points_layer(self) -> None:
        active = getattr(self.viewer.layers.selection, "active", None)
        if not isinstance(active, Points):
            self._active_layer = None
            return

        self._active_layer = active
        kinds = ("selection", *self.CONTENT_KINDS) if self.watch_content else ("selection",)
        adapter = event_bus(self.viewer).adapter
        if adapter is not None:
            adapter.watch_layer(active, kinds=kinds)

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_active_layer_changed(self, event=None) -> None:
        self._rebind_active_points_layer()
        self._schedule("active_layer")

    def _on_layers_changed(self, event=None) -> None:
        # The active layer may or may not have changed, but rebinding is cheap and safe.
        self._rebind_active_points_layer()
        self._schedule("layers")

    def _on_layer_edited(self, event: LayerEdited) -> None:
        if self._active_layer is None or event.layer is not unwrap(self._active_layer):
            return  # only the active layer's changes matter
        if event.kind == "selection":
            self._schedule("selection")
        elif self.watch_content and event.kind in self.CONTENT_KINDS:
            self._schedule("content")

    # ------------------------------------------------------------------
    # Coalescing
    # ------------------------------------------------------------------

    def _schedule(self, reason: str) -> None:
        self._pending_reasons.add(reason)
        if not self._timer.isActive():
            self._timer.start(self.debounce_ms)

    def _flush(self) -> None:
        reasons = frozenset(self._pending_reasons)
        self._pending_reasons.clear()

        event = PointsInteractionEvent(
            viewer=self.viewer,
            layer=self._active_layer,
            reasons=reasons,
        )
        self.callback(event)
