# src/napari_deeplabcut/core/keypoints.py
import logging
import weakref
from collections import namedtuple
from collections.abc import Callable, Sequence
from enum import Enum, EnumMeta, auto
from itertools import cycle
from typing import Protocol

import numpy as np
from matplotlib import colormaps as mpl_colormaps
from napari.layers import Points
from napari.utils import colormaps
from napari.utils.colormaps.standardize_color import transform_color
from pydantic import ValidationError
from scipy.spatial import cKDTree

from napari_deeplabcut.core.metadata import read_points_meta
from napari_deeplabcut.core.models import DLCHeaderModel

logger = logging.getLogger(__name__)


#: each keypoint layer's store and controls (kept beside the layer, not on it)
_stores: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_controls: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _real(layer):
    from napari_deeplabcut.events import unwrap

    return unwrap(layer)


def bind_store(layer, store) -> None:
    """Make ``store`` the :class:`KeypointStore` of ``layer``."""
    _stores[_real(layer)] = store


def store_of(layer):
    """The :class:`KeypointStore` of a keypoint layer, or None."""
    try:
        return _stores.get(_real(layer))
    except TypeError:  # not weak-referenceable
        return None


def bind_controls(layer, controls) -> None:
    """Make ``controls`` (the Keypoint controls widget) the one ``layer`` belongs to."""
    _controls[_real(layer)] = controls


def controls_of(layer):
    """The Keypoint controls widget a keypoint layer belongs to, or None."""
    try:
        return _controls.get(_real(layer))
    except TypeError:
        return None


class LayerUnavailableError(RuntimeError):
    """Raised when a KeypointStore can no longer resolve its backing layer."""


class HeaderLike(Protocol):
    @property
    def bodyparts(self) -> list[str]: ...
    @property
    def individuals(self) -> list[str]: ...


def is_nan_value(x) -> bool:
    """Whether ``x`` is a NaN (anything that is not a number is not)."""
    try:
        return bool(np.isnan(x))
    except Exception:
        return False


def array_has_nan(arr) -> bool:
    """Whether any element of ``arr`` is a NaN."""
    try:
        a = np.asarray(arr)
        return any(is_nan_value(v) for v in a.ravel())
    except Exception:
        return False


class CycleEnumMeta(EnumMeta):
    def __new__(metacls, cls, bases, classdict, **kwargs):
        enum_ = super().__new__(metacls, cls, bases, classdict, **kwargs)
        enum_._cycle = cycle(enum_._member_map_[name] for name in enum_._member_names_)
        return enum_

    def __iter__(cls):
        return cls._cycle

    def __next__(cls):
        return next(cls.__iter__())

    def __getitem__(self, item):
        if isinstance(item, str):
            item = item.upper()
        return super().__getitem__(item)


class CycleEnum(Enum, metaclass=CycleEnumMeta):
    def _generate_next_value_(name, start, count, last_values):
        return name.lower()

    def __str__(self):
        return self.value


class ColorMode(CycleEnum):
    """Modes in which keypoints can be colored

    BODYPART: the keypoints are grouped by bodypart (all bodyparts have the same color)
    INDIVIDUAL: the keypoints are grouped by individual (all keypoints for the same
        individual have the same color)
    """

    BODYPART = auto()
    INDIVIDUAL = auto()

    @classmethod
    def default(cls):
        return cls.BODYPART


class LabelMode(CycleEnum):
    """
    Labeling modes.
    SEQUENTIAL: points are placed in sequence, then frame after frame;
        clicking to add an already annotated point has no effect.
    QUICK: similar to SEQUENTIAL, but trying to add an already
        annotated point actually moves it to the cursor location.
    LOOP: the currently selected point is placed frame after frame,
        before wrapping at the end to frame 1, etc.
    """

    SEQUENTIAL = auto()
    QUICK = auto()
    LOOP = auto()

    @classmethod
    def default(cls):
        return cls.SEQUENTIAL


# Description tooltips for the labeling modes radio buttons.
TOOLTIPS = {
    "SEQUENTIAL": "Points are placed in sequence, then frame after frame;\n"
    "clicking to add an already annotated point has no effect.",
    "QUICK": "Similar to SEQUENTIAL, but trying to add an already\n"
    "annotated point actually moves it to the cursor location.",
    "LOOP": "The currently selected point is placed frame after frame,\nbefore wrapping at the end to frame 1, etc.",
}


Keypoint = namedtuple("Keypoint", ["label", "id"])


class KeypointStore:
    def __init__(
        self,
        viewer,
        layer: Points,
        *,
        resolve_layer_by_id: Callable[[int], Points] | None = None,
    ):
        self.viewer = viewer
        self._keypoints = []
        self._header: DLCHeaderModel | None = None

        self._layer_id: int | None = None
        self._resolve_layer_by_id = resolve_layer_by_id

        # Fallback if no resolver is provided
        self._layer_ref: weakref.ReferenceType[Points] | None = None
        self._strong_layer_ref: Points | None = None  # Used to keep the layer alive if no resolver is provided

        self.layer = layer  # Use the setter to initialize keypoints and header

    def _set_current_keypoint_properties(
        self,
        *,
        label: str | None = None,
        id_: str | None = None,
    ) -> None:
        """Set defaults for the next point without editing selected points."""
        layer = self.layer
        before = self.current_keypoint

        requested = Keypoint(
            label=before.label if label is None else label,
            id=before.id if id_ is None else id_,
        )

        current_properties = {name: np.asarray(values).copy() for name, values in layer.current_properties.items()}

        if label is not None:
            current_properties["label"] = np.asarray(
                [label],
                dtype=object,
            )

        if id_ is not None:
            current_properties["id"] = np.asarray(
                [id_],
                dtype=object,
            )

        # Keep the current selection, but prevent Napari from applying the new
        # defaults to selected points.
        with layer.block_update_properties():
            layer.current_properties = current_properties

        actual = self.current_keypoint
        if actual != requested:
            logger.warning(
                "Keypoint switch mismatch layer=%r frame=%d requested=%r actual=%r",
                getattr(layer, "name", None),
                self.current_step,
                requested,
                actual,
            )

    def set_label_mode_getter(self, getter: Callable[[], LabelMode]):
        self._get_label_mode = getter

    @property
    def layer_id(self) -> int | None:
        return self._layer_id

    def attach_layer_resolver(self, resolve_layer_by_id: Callable[[int], Points | None]) -> None:
        """Attach a narrow lifecycle-owned resolver.

        The resolver should accept a layer_id and return the currently live layer,
        or None if the layer is no longer available.
        """
        self._resolve_layer_by_id = resolve_layer_by_id

    def maybe_layer(self) -> Points | None:
        """Resolve the current layer if still available, else return None."""
        if self._layer_id is None:
            return None

        # Lifecycle resolver is authoritative when present.
        if self._resolve_layer_by_id is not None:
            try:
                return self._resolve_layer_by_id(self._layer_id)
            except Exception:
                logger.debug("Layer resolver failed for layer_id=%r", self._layer_id, exc_info=True)
                return None

        # Fallback for tests / legacy contexts.
        if self._layer_ref is not None:
            return self._layer_ref()
        return self._strong_layer_ref

    def require_layer(self) -> Points:
        layer = self.maybe_layer()
        if layer is None:
            raise LayerUnavailableError(f"Layer is no longer available for KeypointStore layer_id={self._layer_id}")
        return layer

    @property
    def layer(self) -> Points:
        return self.require_layer()

    @layer.setter
    def layer(self, layer: Points):
        self._layer_id = id(layer)

        try:
            self._layer_ref = weakref.ref(layer)
            self._strong_layer_ref = None
        except TypeError:
            # Fallback if a given object cannot be weak-referenced.
            self._layer_ref = None
            self._strong_layer_ref = layer

        # Avoid repeated validated metadata reads when rebinding the same live layer.
        # NOTE: metadata/header may have changed even when layer is the same,
        # therefore this is unsafe. Properly skipping would require checking header signatures
        # if same_layer:
        #     logger.debug(
        #         "Skipping KeypointStore header refresh for same layer_id=%r name=%r",
        #         self._layer_id,
        #         getattr(layer, "name", layer),
        #     )
        #     return

        self._refresh_header_from_layer(layer)

    def _refresh_header_from_layer(self, layer: Points) -> None:
        res = read_points_meta(layer, migrate_legacy=True, drop_controls=True, drop_header=False)
        if isinstance(res, ValidationError) or res.header is None:
            self._header = None
            self._keypoints = []
            return

        self._header = res.header
        pairs = self._header.form_individual_bodypart_pairs()
        self._keypoints = [Keypoint(label, id_) for id_, label in pairs]

    @property
    def labels(self) -> list[str]:
        return self._header.bodyparts if self._header is not None else []

    @property
    def ids(self) -> list[str]:
        return self._header.individuals if self._header is not None else []

    @property
    def current_step(self):
        return self.viewer.dims.current_step[0]

    @property
    def n_steps(self):
        return self.viewer.dims.nsteps[0]

    @property
    def annotated_keypoints(self) -> list[Keypoint]:
        layer = self.layer
        mask = self.current_mask
        labels = layer.properties["label"][mask]
        ids = layer.properties["id"][mask]
        return [Keypoint(label, id_) for label, id_ in zip(labels, ids, strict=False)]

    @property
    def current_mask(self) -> Sequence[bool]:
        layer = self.layer
        return np.asarray(layer.data[:, 0] == self.current_step)

    @property
    def current_keypoint(self) -> Keypoint:
        props = getattr(self.layer, "current_properties", {}) or {}
        try:
            label = props.get("label", [""])[0]
        except Exception:
            label = ""
        try:
            id_ = props.get("id", [""])[0]
        except Exception:
            id_ = ""
        return Keypoint(label=label, id=id_)

    @current_keypoint.setter
    def current_keypoint(self, keypoint: Keypoint) -> None:
        self._set_current_keypoint_properties(label=keypoint.label, id_=keypoint.id)

    def _next_keypoint_after(self, keypoint: Keypoint) -> Keypoint | None:
        try:
            index = self._keypoints.index(keypoint)
        except ValueError:
            logger.warning(
                "Cannot advance from keypoint outside configured sequence: %r",
                keypoint,
            )
            return None

        next_index = index + 1
        if next_index >= len(self._keypoints):
            return None

        return self._keypoints[next_index]

    def next_keypoint(self, *args):
        next_kp = self._next_keypoint_after(self.current_keypoint)
        if next_kp is not None:
            self.current_keypoint = next_kp

    def prev_keypoint(self, *args):
        try:
            ind = self._keypoints.index(self.current_keypoint) - 1
        except ValueError:
            logger.warning("Cannot step back from keypoint outside configured sequence: %r", self.current_keypoint)
            return
        if ind >= 0:
            self.current_keypoint = self._keypoints[ind]

    @property
    def current_label(self) -> str:
        return self.layer.current_properties["label"][0]

    @current_label.setter
    def current_label(self, label: str) -> None:
        self._set_current_keypoint_properties(label=label)

    @property
    def current_id(self) -> str:
        return self.layer.current_properties["id"][0]

    @current_id.setter
    def current_id(self, id_: str) -> None:
        self._set_current_keypoint_properties(id_=id_)

    def _advance_step(self, event):
        ind = (self.current_step + 1) % self.n_steps
        self.viewer.dims.set_current_step(0, ind)

    def incomplete_frames(self) -> list[int]:
        """The frames missing at least one of the layer's keypoints (bodypart and individual)."""
        from napari_deeplabcut.core.layers import keypoint_keys

        layer = self.layer
        expected = {(str(k.label), "" if k.id is None else str(k.id)) for k in self._keypoints}
        placed: dict[int, set] = {}
        data = np.asarray(layer.data)
        if len(data):
            for frame, key in zip(data[:, 0].astype(int), keypoint_keys(layer.features), strict=True):
                placed.setdefault(int(frame), set()).add(key)
        if not expected:  # no keypoint list: a frame with no marker at all
            return [f for f in range(self.n_steps) if f not in placed]
        return [f for f in range(self.n_steps) if not expected <= placed.get(f, set())]

    def _jump_to_incomplete_frame(self, *, backward: bool) -> None:
        """Go to the next (previous) frame missing a keypoint, after (before) the one shown, wrapping."""
        frames = self.incomplete_frames()
        if not frames:
            self.viewer.status = "Every frame has all its keypoints"
            return
        here = self.current_step
        if backward:
            target = max((f for f in frames if f < here), default=frames[-1])
        else:
            target = min((f for f in frames if f > here), default=frames[0])
        self.viewer.dims.set_current_step(0, target)

    def _next_incomplete_frame(self, event=None) -> None:
        self._jump_to_incomplete_frame(backward=False)

    def _previous_incomplete_frame(self, event=None) -> None:
        self._jump_to_incomplete_frame(backward=True)

    def _clear_stale_selection_if_off_frame(self) -> None:
        layer = self.layer
        if not len(layer.selected_data):
            return

        try:
            sel = np.fromiter(layer.selected_data, dtype=int)
        except Exception:
            layer.selected_data = set()
            return

        if sel.size == 0:
            layer.selected_data = set()
            return

        try:
            selected_steps = np.asarray(layer.data[sel, 0])
        except Exception:
            layer.selected_data = set()
            return

        # If none of the selected points belong to the current frame, clear selection.
        if not np.any(selected_steps == self.current_step):
            layer.selected_data = set()

    def add(self, coord):
        coord = np.atleast_2d(coord)

        # Clear stale cross-frame selection before any logic
        self._clear_stale_selection_if_off_frame()

        get_mode = getattr(self, "_get_label_mode", None)
        label_mode = get_mode() if callable(get_mode) else None

        layer = self.layer
        requested = self.current_keypoint
        annotated_before = self.annotated_keypoints
        already_annotated = requested in annotated_before

        changed = False

        if not already_annotated:
            # 1) append data
            layer.data = np.append(layer.data, coord, axis=0)

            # 2) append/align properties to match number of points
            kp = requested
            n_new = coord.shape[0]
            n_total = len(layer.data)
            n_old = n_total - n_new

            props = layer.properties.copy()

            def _as_array(key, dtype):
                arr = props.get(key, None)
                if arr is None:
                    return np.array([], dtype=dtype)
                return np.asarray(arr, dtype=dtype)

            label_arr = _as_array("label", object)[:n_old]
            id_arr = _as_array("id", object)[:n_old]
            lik_arr = _as_array("likelihood", float)[:n_old]

            if label_arr.size < n_old:
                label_arr = np.concatenate([label_arr, np.array([kp.label] * (n_old - label_arr.size), dtype=object)])
            if id_arr.size < n_old:
                id_arr = np.concatenate([id_arr, np.array([kp.id] * (n_old - id_arr.size), dtype=object)])
            if lik_arr.size < n_old:
                lik_arr = np.concatenate([lik_arr, np.ones(n_old - lik_arr.size, dtype=float)])

            props["label"] = np.concatenate([label_arr, np.array([kp.label] * n_new, dtype=object)])
            props["id"] = np.concatenate([id_arr, np.array([kp.id] * n_new, dtype=object)])
            props["likelihood"] = np.concatenate([lik_arr, np.ones(n_new, dtype=float)])

            layer.properties = props
            # new points take their bodypart's configured size (local import: layers imports this module)
            from napari_deeplabcut.core.layers import apply_bodypart_sizes

            apply_bodypart_sizes(layer, range(n_old, n_total))
            changed = True

        elif label_mode is LabelMode.QUICK:
            ind = annotated_before.index(requested)
            data = layer.data
            data[np.flatnonzero(self.current_mask)[ind]] = coord.squeeze()
            layer.data = data
            changed = True

        self.layer.selected_data = set()

        if label_mode is LabelMode.LOOP:
            if changed:
                self.layer.events.query_next_frame()
        elif changed:
            next_kp = self._next_keypoint_after(requested)
            if next_kp is not None:
                self.current_keypoint = next_kp


def find_nearest_neighbors(xy_true, xy_pred, k=5):
    """For each true point, the index of its nearest unclaimed predicted point (-1 when none is left).

    Used to map a project's bodyparts onto a SuperAnimal's keypoints: the closest pairs
    are matched first, and each predicted point is matched at most once.
    """
    n_preds = xy_pred.shape[0]
    tree = cKDTree(xy_pred)
    dist, inds = tree.query(xy_true, k=k)
    idx = np.argsort(dist[:, 0])
    neighbors = np.full(len(xy_true), -1, dtype=int)
    picked = set()
    for i, ind in enumerate(inds[idx]):
        for j in ind:
            if j not in picked:
                picked.add(j)
                neighbors[idx[i]] = j
                break
        if len(picked) == n_preds:
            break
    return neighbors


# ----------------------------
# Colormap functions
# ----------------------------
def _rgba_array(colors) -> np.ndarray:
    """Normalize a color list/array to float RGBA shape (N, 4)."""
    arr = np.asarray(colors, dtype=float)

    if arr.size == 0:
        return np.empty((0, 4), dtype=float)

    if arr.ndim == 1:
        if arr.shape[0] == 3:
            arr = np.r_[arr, 1.0][None, :]
        elif arr.shape[0] == 4:
            arr = arr[None, :]
        else:
            raise ValueError(f"Unexpected color shape: {arr.shape!r}")
    elif arr.ndim == 2 and arr.shape[1] == 3:
        arr = np.c_[arr, np.ones(len(arr), dtype=float)]
    elif arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Unexpected colors array shape: {arr.shape!r}")

    return np.asarray(arr, dtype=float)


def _repeat_or_trim(colors: np.ndarray, n_colors: int) -> np.ndarray:
    """Return exactly n_colors rows by trimming or cycling a palette."""
    if n_colors <= 0:
        return np.empty((0, 4), dtype=float)

    colors = _rgba_array(colors)
    if len(colors) == 0:
        return np.empty((0, 4), dtype=float)

    if len(colors) >= n_colors:
        return colors[:n_colors]

    reps = int(np.ceil(n_colors / len(colors)))
    out = np.tile(colors, (reps, 1))[:n_colors]

    logger.debug(
        "Requested %d colors from a listed palette of length %d; cycling palette.",
        n_colors,
        len(colors),
    )
    return out


#: A matplotlib colormap listing at most this many colors is a palette (tab10, tab20,
#: Set3, ...) whose colors are used as listed. A longer list is a gradient stored as a
#: lookup table -- viridis lists 256 -- and is sampled across its range instead:
#: taking its first entries would give nearly identical colors.
PALETTE_MAX = 32


def _try_matplotlib_listed_colors(colormap: str | None) -> np.ndarray | None:
    """
    Return listed RGBA colors from a matplotlib colormap when it is a palette.

    This is the preferred path for qualitative palettes like Set3, tab10, tab20,
    Dark2, etc., because they should be treated as discrete palettes, not sampled
    continuously. Gradients (more than :data:`PALETTE_MAX` listed colors) return None.
    """
    if not colormap:
        return None

    try:
        mpl_cmap = mpl_colormaps.get_cmap(colormap)
    except Exception:
        return None

    listed = getattr(mpl_cmap, "colors", None)
    if listed is None or len(listed) > PALETTE_MAX:
        return None

    try:
        return _rgba_array(listed)
    except Exception:
        logger.debug("Failed to normalize matplotlib listed colors for %r", colormap, exc_info=True)
        return None


def _sample_continuous_colormap(cmap, n_colors: int) -> np.ndarray:
    """
    Sample a continuous colormap at bin centers.

    Using centers instead of endpoints avoids repeated-looking adjacent colors and
    behaves better for categorical assignment.
    """
    if n_colors <= 0:
        return np.empty((0, 4), dtype=float)

    values = (np.arange(n_colors, dtype=float) + 0.5) / n_colors
    return _rgba_array(cmap.map(values))


def build_color_cycle(n_colors: int, colormap: str | None = "viridis") -> np.ndarray:
    """
    Build a robust RGBA color cycle.

    Policy
    ------
    1) If `colormap` is a listed matplotlib palette (e.g. Set3, tab10, tab20,
       Dark2...), use its listed colors directly.
    2) Otherwise, resolve via napari and sample at bin centers.
    """
    if n_colors <= 0:
        return np.empty((0, 4), dtype=float)

    # Prefer discrete/listed matplotlib palettes directly.
    listed = _try_matplotlib_listed_colors(colormap)
    if listed is not None and len(listed) > 0:
        return _repeat_or_trim(listed, n_colors)

    # Fall back to napari colormap resolution.
    cmap = colormaps.ensure_colormap(colormap)

    # If napari resolved something that itself behaves like a listed palette,
    # prefer those colors directly as well.
    try:
        cmap_colors = getattr(cmap, "colors", None)
        if cmap_colors is not None:
            cmap_colors = _rgba_array(cmap_colors)
            interp = str(getattr(cmap, "interpolation", "")).lower()
            if len(cmap_colors) > 0 and interp == "zero":
                return _repeat_or_trim(cmap_colors, n_colors)
    except Exception:
        logger.debug("Failed to inspect napari colormap %r for listed colors", colormap, exc_info=True)

    return _sample_continuous_colormap(cmap, n_colors)


def build_color_cycles(header: HeaderLike, colormap: str | None = "viridis", overrides=None):
    """
    Build categorical label/id color mappings from a DLC-style header.

    Notes
    -----
    - bodyparts always preserve header order
    - individuals preserve header order, excluding blank single-animal placeholders
    - ``overrides`` (bodypart -> color: a name, hex code or RGB(A)) replaces the
      colormap's color for those bodyparts; unknown names and unreadable colors
      are ignored
    """
    bodyparts = [str(x) for x in header.bodyparts]
    individuals = [str(x) for x in header.individuals if str(x) != ""]

    label_colors = build_color_cycle(len(bodyparts), colormap)
    id_colors = build_color_cycle(len(individuals), colormap)

    labels = dict(zip(bodyparts, label_colors, strict=False))
    for name, color in (overrides or {}).items():
        if name in labels:
            try:
                labels[name] = transform_color(color)[0]
            except (ValueError, TypeError):
                logger.warning("Ignoring unreadable color %r for bodypart %r", color, name)

    return {
        "label": labels,
        "id": dict(zip(individuals, id_colors, strict=False)),
    }
