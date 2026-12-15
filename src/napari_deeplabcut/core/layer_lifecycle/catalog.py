"""Which layers the viewer holds, for the trajectory plot and for tracking merges.

Read-only questions about the viewer's layers that need the registry (is it managed?)
but change nothing: the lifecycle manager holds a :class:`LayerCatalog` and answers
these questions through it.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
from napari.layers import Points

from ...core.layer_record import tracking_info
from .classify import has_keypoint_header, is_config_placeholder_points_layer, is_tracking_result_layer
from .registry import RuntimeRegistry

if TYPE_CHECKING:
    import napari

    from ..keypoints import KeypointStore


class LayerCatalog:
    """The viewer's layers, as the trajectory plot and tracking merges see them."""

    def __init__(self, viewer: napari.Viewer, registry: RuntimeRegistry[Any]) -> None:
        self.viewer = viewer
        self.registry = registry

    def is_managed(self, layer: Any) -> bool:
        return self.registry.is_managed(layer)

    def iter_managed_points(self) -> Iterator[tuple[Points, KeypointStore]]:
        """Live managed Points layers and their stores."""
        for layer, runtime in self.registry.iter_live_items():
            if isinstance(layer, Points):
                yield layer, runtime.store

    # ------------------------------------------------------------------ the trajectory plot
    def is_plottable_traj_layer(self, layer: Any) -> bool:
        """
        Return True if a Points layer should be offered to the trajectory plot.

        Included
        --------
        - managed DLC points layers
        - tracking-result points layers

        Excluded
        --------
        - config placeholder layers
        - generic/unmanaged non-tracking Points layers
        - empty Points layers
        """
        if layer is None or not isinstance(layer, Points):
            return False

        if is_config_placeholder_points_layer(layer):
            return False

        try:
            data = np.asarray(layer.data) if layer.data is not None else np.empty((0, 3))
        except (TypeError, ValueError):
            return False

        if data.ndim != 2 or len(data) == 0:
            return False

        if is_tracking_result_layer(layer):
            return True

        return self.is_managed(layer) and has_keypoint_header(layer)

    def iter_plottable_traj_layers(self) -> Iterator[Points]:
        """
        Iterate Points layers that are eligible for the trajectory plot.

        Viewer order is preserved.
        """
        for layer in self.viewer.layers:
            if isinstance(layer, Points) and self.is_plottable_traj_layer(layer):
                yield layer

    def active_plottable_traj_layer(self) -> Points | None:
        """
        Return the currently active plottable trajectory layer, without fallback.

        Use this for selection-driven or removal-driven refreshes. During deletion,
        napari may temporarily set active=None while the removed layer is still in
        viewer.layers. Falling back to the first managed layer in that state can
        resurrect a layer that is actively being removed.
        """
        active = getattr(self.viewer.layers.selection, "active", None)

        if self.is_plottable_traj_layer(active) and active in self.viewer.layers:
            return active

        return None

    def suggest_plottable_traj_layer(self) -> Points | None:
        """
        Suggest the best Points layer to display in the trajectory plot.

        Priority
        --------
        1. currently active plottable layer
        2. first managed non-tracking DLC points layer
        3. first tracking-result layer
        4. first remaining plottable layer in viewer order
        """
        active = getattr(self.viewer.layers.selection, "active", None)
        if self.is_plottable_traj_layer(active):
            return active

        for layer, _store in self.iter_managed_points():
            if self.is_plottable_traj_layer(layer) and not is_tracking_result_layer(layer):
                return layer

        for layer in self.iter_tracking_result_layers():
            if self.is_plottable_traj_layer(layer):
                return layer

        for layer in self.iter_plottable_traj_layers():
            return layer

        return None

    # ------------------------------------------------------------------ tracking results
    def tracking_result_metadata(self, layer: Any) -> dict | None:
        """Return tracking-result metadata payload for a Points layer, if present."""
        if layer is None or not isinstance(layer, Points):
            return None

        return tracking_info(layer)

    def tracking_result_source_layer_name(self, layer: Any) -> str | None:
        """Return the recorded source DLC layer name for a tracking-result layer, if known."""
        payload = self.tracking_result_metadata(layer)
        if not payload:
            return None

        name = payload.get("source_layer_name", None)
        if name is None:
            return None

        text = str(name).strip()
        return text or None

    def is_mergeable_dlc_points_layer(self, layer: Any, *, require_managed: bool = False) -> bool:
        """
        Return True if a Points layer is a valid target for tracking merges.

        Rules
        -----
        - must be a Points layer
        - must not be a temporary config placeholder
        - regular DLC points layers must have a valid DLC header
        - tracking-result layers are allowed as non-managed targets
        - if require_managed=True, only managed regular DLC points layers qualify
        """
        if layer is None or not isinstance(layer, Points):
            return False

        if is_config_placeholder_points_layer(layer):
            return False

        try:
            data = np.asarray(layer.data) if layer.data is not None else np.empty((0, 3))
        except (TypeError, ValueError):
            return False

        if data.ndim != 2 or len(data) == 0:
            return False

        # Tracking-result targets are allowed, but they are never "managed DLC"
        # for the managed-only pass.
        if is_tracking_result_layer(layer):
            return not require_managed

        if not has_keypoint_header(layer):
            return False

        if require_managed and not self.is_managed(layer):
            return False

        return True

    def iter_tracking_result_layers(self) -> Iterator[Points]:
        """Iterate live tracking-result Points layers in current viewer order."""
        for layer in self.viewer.layers:
            if isinstance(layer, Points) and is_tracking_result_layer(layer):
                yield layer

    def iter_mergeable_dlc_points_layers(
        self,
        *,
        prefer_managed: bool = True,
        managed_only: bool = False,
    ) -> Iterator[Points]:
        """
        Iterate Points layers that are valid targets for tracking merges.

        Notes
        -----
        This method keeps its historical name for compatibility, but may yield:
        - regular DLC points layers
        - tracking-result points layers

        Ordering
        --------
        - if prefer_managed=True, managed regular DLC points layers are yielded first
        - then remaining mergeable Points layers in viewer order
        """

        seen: set[int] = set()

        if prefer_managed or managed_only:
            for layer, _store in self.iter_managed_points():
                if self.is_mergeable_dlc_points_layer(layer, require_managed=True):
                    layer_id = id(layer)
                    if layer_id not in seen:
                        seen.add(layer_id)
                        yield layer

        if managed_only:
            return

        for layer in self.viewer.layers:
            if not isinstance(layer, Points):
                continue
            if id(layer) in seen:
                continue
            if self.is_mergeable_dlc_points_layer(layer, require_managed=False):
                seen.add(id(layer))
                yield layer

    def suggest_merge_target(self, source_layer: Points | None) -> Points | None:
        """
        Suggest the best default DLC merge target for a tracking-result layer.

        Priority
        --------
        1. mergeable managed layer whose name matches tracking source_layer_name
        2. any mergeable live layer whose name matches tracking source_layer_name
        3. currently active mergeable DLC points layer
        4. first mergeable managed DLC points layer
        5. first mergeable live DLC points layer
        """
        if source_layer is None or not isinstance(source_layer, Points):
            return None

        preferred_name = self.tracking_result_source_layer_name(source_layer)

        if preferred_name:
            for layer in self.iter_mergeable_dlc_points_layers(prefer_managed=True, managed_only=True):
                if layer is not source_layer and getattr(layer, "name", None) == preferred_name:
                    return layer

            for layer in self.iter_mergeable_dlc_points_layers(prefer_managed=False, managed_only=False):
                if layer is not source_layer and getattr(layer, "name", None) == preferred_name:
                    return layer

        active = getattr(self.viewer.layers.selection, "active", None)
        if active is not source_layer and self.is_mergeable_dlc_points_layer(active, require_managed=False):
            return active

        for layer in self.iter_mergeable_dlc_points_layers(prefer_managed=True, managed_only=True):
            if layer is not source_layer:
                return layer

        for layer in self.iter_mergeable_dlc_points_layers(prefer_managed=False, managed_only=False):
            if layer is not source_layer:
                return layer

        return None
