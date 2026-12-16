# src/napari_deeplabcut/core/layer_lifecycle/manager.py
from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from napari.layers import Image, Layer, Points, Tracks
from qtpy.QtCore import QObject

from ...core.layer_changes import deferred_while_busy
from ...core.models import ImageMetadata
from ...events import (
    ExistingLayersAdopted,
    KeypointLayerRemoved,
    LabelProgressChanged,
    LayerInserted,
    LayerInsertHandled,
    LayerRemoved,
    LayerRemoveHandled,
    TracksLayerRemoved,
    VideoContextChanged,
    event_bus,
)
from ...napari_compat.window import keep_keys_on_canvas
from ...utils.debug import log_timing
from ...utils.qt_timers import OwnedTimersMixin
from .catalog import LayerCatalog
from .classify import (
    has_keypoint_header,
    is_config_placeholder_points_layer,
    is_machine_label_layer,
    is_multianimal,
    is_tracking_result_layer,
    points_display_role,
)
from .display_settings import apply_points_display_role
from .frame_remap import fit_layer_to_frames
from .merge import (
    PlaceholderConfigDecisionProvider,
)
from .points_runtime import (
    PointsInsertResult,
    attach_points_layer_runtime,
    inserted_layer,
    setup_points_layer,
)
from .registry import (
    ClearedRegistryEntry,
    ManagedPointsRuntime,
    PointsRuntimeResources,
    RegistryAuditReport,
    RuntimeRegistry,
)
from .session_image import SessionImage

if TYPE_CHECKING:
    import napari

    from ..keypoints import KeypointStore

logger = logging.getLogger(__name__)


class LayerLifecycleManager(QObject, OwnedTimersMixin):
    """Follows the viewer's layers as they come and go, and keeps the plugin's state about them.

    It decides which image layer is the session's (session_image.py), which Points layers
    are managed keypoint layers (registered with their stores in ``registry``, wired by
    points_runtime.py), merges a config placeholder into them (merge.py), and fits every
    layer's frame numbers to the session's frames (frame_remap.py). Questions about layers
    go to classify.py and catalog.py; the manager keeps those answers as methods for its
    callers. What happened goes out on the viewer's bus: KeypointLayerAdded /
    KeypointLayersMerged / KeypointLayerRemoved, TracksLayerRemoved, ImageLayerAdopted,
    VideoContextChanged, LabelProgressChanged,
    ExistingLayersAdopted, LayerInsertHandled / LayerRemoveHandled, SessionConflict.
    """

    def __init__(self, viewer: napari.Viewer, *, parent: QObject | None = None) -> None:
        super().__init__(parent=parent)

        self.viewer = viewer
        self.bus = event_bus(viewer)
        self._layer_subscriptions: list[Any] = []
        self.registry: RuntimeRegistry[Any] = RuntimeRegistry()
        self.catalog = LayerCatalog(viewer, self.registry)
        self._placeholder_config_decision_provider: PlaceholderConfigDecisionProvider | None = None

        self.session = SessionImage(self)  # the session's image layer and its context

        self._attached = False
        self.viewer_keybinds_installed = False

        self._init_owned_timers()

    # What a layer is (classify.py) and which layers there are (catalog.py)
    is_multianimal = staticmethod(is_multianimal)
    is_config_placeholder_points_layer = staticmethod(is_config_placeholder_points_layer)
    is_machine_label_layer = staticmethod(is_machine_label_layer)
    is_tracking_result_layer = staticmethod(is_tracking_result_layer)
    points_display_role = staticmethod(points_display_role)
    validate_header = staticmethod(has_keypoint_header)

    def is_plottable_traj_layer(self, layer: Any) -> bool:
        return self.catalog.is_plottable_traj_layer(layer)

    def active_plottable_traj_layer(self) -> Points | None:
        return self.catalog.active_plottable_traj_layer()

    def suggest_plottable_traj_layer(self) -> Points | None:
        return self.catalog.suggest_plottable_traj_layer()

    def tracking_result_source_layer_name(self, layer: Any) -> str | None:
        return self.catalog.tracking_result_source_layer_name(layer)

    def is_mergeable_dlc_points_layer(self, layer: Any, *, require_managed: bool = False) -> bool:
        return self.catalog.is_mergeable_dlc_points_layer(layer, require_managed=require_managed)

    def iter_tracking_result_layers(self) -> Iterator[Points]:
        return self.catalog.iter_tracking_result_layers()

    def iter_mergeable_dlc_points_layers(self, *, prefer_managed: bool = True, managed_only: bool = False):
        return self.catalog.iter_mergeable_dlc_points_layers(prefer_managed=prefer_managed, managed_only=managed_only)

    def suggest_merge_target(self, source_layer: Points | None) -> Points | None:
        return self.catalog.suggest_merge_target(source_layer)

    # ------------------------------------------------------------------ #
    # Centralized access API                                             #
    # ------------------------------------------------------------------ #

    def resolve_live_layer(self, layer_or_id: Any) -> Layer | None:
        layer = self.registry.resolve_live_layer(layer_or_id)
        return layer if isinstance(layer, Layer) else None

    def get_live_runtime(self, layer_or_id: Any) -> ManagedPointsRuntime[Any] | None:
        return self.registry.get_live_runtime(layer_or_id)

    def get_store(self, layer_or_id: Any) -> KeypointStore | None:
        store = self.registry.get_store(layer_or_id)
        return store  # typed via TYPE_CHECKING

    def require_store(self, layer_or_id: Any) -> KeypointStore:
        store = self.registry.require_store(layer_or_id)
        return store  # typed via TYPE_CHECKING

    def iter_managed_points(self) -> Iterator[tuple[Points, KeypointStore]]:
        """Live managed Points layers and their stores."""
        return self.catalog.iter_managed_points()

    def managed_points_layers(self) -> tuple[Points, ...]:
        return tuple(layer for layer, _ in self.iter_managed_points())

    def managed_points_count(self) -> int:
        return sum(1 for _ in self.iter_managed_points())

    def has_managed_points(self) -> bool:
        return any(True for _ in self.iter_managed_points())

    def clear_dead_entries(self, *, log: bool = True) -> tuple[ClearedRegistryEntry[Any], ...]:
        return self.registry.clear_dead_entries(log=log)

    def audit_registry(self) -> RegistryAuditReport:
        return self.registry.audit()

    def set_placeholder_config_decision_provider(
        self,
        provider: PlaceholderConfigDecisionProvider | None,
    ) -> None:
        self._placeholder_config_decision_provider = provider

    @property
    def placeholder_config_decision_provider(self) -> PlaceholderConfigDecisionProvider | None:
        """Who decides how an opened config is applied (merge.py asks it); None: the default rule."""
        return self._placeholder_config_decision_provider

    def defer(self, msec: int, callback) -> None:
        """Run ``callback`` later, on a timer the manager owns (cancelled with it)."""
        self._single_shot_owned(msec, callback)

    def remove_layer(self, layer: Layer) -> None:
        """Take ``layer`` out of the viewer, once napari has finished changing the layer list."""
        self._remove_layer_if_present(layer)

    # ------------------------------------------------------------------ #
    # lifecycle-owned image/project context                              #
    # ------------------------------------------------------------------ #

    @property
    def image_meta(self) -> ImageMetadata:
        return self.session.meta

    @property
    def project_path(self) -> str | None:
        return self.session.project_path

    @project_path.setter
    def project_path(self, value: str | None) -> None:
        self.session.project_path = value

    @property
    def image_root(self) -> str | None:
        return self.session.meta.root

    @property
    def image_paths(self) -> list[str] | None:
        return self.session.meta.paths

    @property
    def image_name(self) -> str | None:
        return self.session.meta.name

    def image_frames_changed(self, layer: Image) -> None:
        self.session.frames_changed(layer)

    def active_dlc_image_layer(self) -> Image | None:
        return self.session.layer()

    # ------------------------------------------------------------------ #
    # Lifecycle wiring                                                   #
    # ------------------------------------------------------------------ #

    def attach(self) -> None:
        """Attach to viewer layer events."""
        if self._attached:
            return

        # through the bus: the adapter is the one place listening to napari
        self._layer_subscriptions = [
            self.bus.subscribe(LayerInserted, self.on_insert, owner=self),
            self.bus.subscribe(LayerRemoved, self.on_remove, owner=self),
        ]
        # a click on a control (layer controls, our panels) must not take the shortcuts away
        keep_keys_on_canvas(self.viewer)
        self._attached = True

    def detach(self) -> None:
        """Detach from viewer layer events."""
        if not self._attached:
            return

        for subscription in self._layer_subscriptions:
            subscription.cancel()
        self._layer_subscriptions = []
        self._attached = False

    def schedule_initial_adoption(self) -> None:
        """Schedule adoption of existing layers after the event loop starts."""
        self._schedule_once("initial_adopt", 0, self.adopt_existing_layers)

    # ------------------------------------------------------------------ #
    # Layer setup managers                                               #
    # ------------------------------------------------------------------ #

    def apply_points_display_settings(
        self,
        layer: Points,
        *,
        source: Points | None = None,
    ) -> Points:
        """Apply centralized role-based display settings for known Points layers."""
        role = self.points_display_role(layer)
        if role is None:
            return layer

        return apply_points_display_role(layer, role, source=source)

    def _remove_layer_if_present(self, layer: Layer) -> None:
        if deferred_while_busy(self.viewer, lambda ly=layer: self._remove_layer_if_present(ly), what="layer removal"):
            return  # napari is changing the layer list: taken out once it is done
        try:
            if layer in self.viewer.layers:
                with log_timing(
                    logger,
                    f"viewer.layers.remove layer={getattr(layer, 'name', layer)!r}",
                    threshold_ms=0.01,
                ):
                    self.viewer.layers.remove(layer)
        except Exception:
            logger.debug("Failed to remove layer=%r", getattr(layer, "name", layer), exc_info=True)

    def _setup_points_layer(self, layer: Points, *, allow_merge: bool = True) -> PointsInsertResult:
        """Set up an inserted or adopted Points layer (points_runtime.setup_points_layer)."""
        return setup_points_layer(self, layer, allow_merge=allow_merge)

    def _schedule_post_remove_refresh(self) -> None:
        """Coalesce repeated UI refreshes during layer removal bursts."""
        self._schedule_once("post_remove_refresh", 0, self._flush_post_remove_refresh)

    def _flush_post_remove_refresh(self) -> None:
        with log_timing(logger, "_flush_post_remove_refresh total", threshold_ms=0.01):
            self.bus.publish(VideoContextChanged())
            self.bus.publish(LabelProgressChanged())

    def _handle_removed_layer(self, layer: Any) -> None:
        """A layer left the viewer: unregister it, or end the session image, and say so on the bus."""
        with log_timing(logger, f"_handle_removed_layer layer={getattr(layer, 'name', layer)!r}", threshold_ms=0.01):
            if isinstance(layer, Points):
                # only managed layers count: tracking results, a placeholder or the user's own
                # Points layers do not keep the keypoint controls alive
                if self.unregister_managed_layer(layer) is not None:
                    self.bus.publish(KeypointLayerRemoved(layer=layer, remaining=self.managed_points_count()))
            elif isinstance(layer, Image):
                self.session.removed(layer)
            elif isinstance(layer, Tracks):
                self.bus.publish(TracksLayerRemoved(layer=layer))
            self._schedule_post_remove_refresh()

    def _remap_frame_indices(self, layer: Any) -> None:
        fit_layer_to_frames(layer, self.session.meta)

    def attach_points_layer_runtime(self, **kwargs: Any) -> PointsRuntimeResources:
        """Attach a managed Points layer's runtime behaviour (points_runtime.py)."""
        return attach_points_layer_runtime(self, **kwargs)

    # ------------------------------------------------------------------ #
    # Registry facade                                                    #
    # ------------------------------------------------------------------ #

    def is_managed(self, layer: Any) -> bool:
        """Whether this exact currently live layer is registered."""
        return self.registry.is_managed(layer)

    def register_managed_layer(self, layer: Layer, store: KeypointStore, **resources: Any) -> None:
        if isinstance(layer, Points):
            self.register_managed_points_layer(layer, store, **resources)
        else:
            raise ValueError(f"Unsupported layer type for management: {type(layer).__name__}")

    def register_managed_points_layer(self, layer: Points, store: KeypointStore, **resources: Any) -> None:
        """Register a managed Points layer if not already registered."""
        if self.registry.is_managed(layer):
            return

        self.registry.register(
            layer,
            ManagedPointsRuntime(
                layer_id=id(layer),
                store=store,
                resources=dict(resources),
            ),
        )
        self.bus.adapter.watch_layer(layer)  # LayerEdited for its data, properties and size

    def unregister_managed_layer(self, layer_or_id: Any) -> Any | None:
        """Unregister a managed layer by layer object or layer id."""
        runtime = self.registry.unregister(layer_or_id)
        return None if runtime is None else runtime.store

    # ------------------------------------------------------------------ #
    # Event entry points                                                 #
    # ------------------------------------------------------------------ #

    def adopt_existing_layers(self) -> None:
        logger.debug("Lifecycle manager adopting existing layers count=%d", len(self.viewer.layers))

        layers_snapshot = list(self.viewer.layers)
        for idx, layer in enumerate(layers_snapshot):
            self._adopt_layer(layer, idx)

        self.bus.publish(ExistingLayersAdopted())

    def on_insert(self, event: Any) -> None:
        layer = self._resolve_inserted_layer(event)
        if layer is None:
            logger.debug("Lifecycle manager could not resolve inserted layer for event=%r", event)
            return

        logger.debug(
            "Lifecycle manager processing insert layer=%r type=%s index=%s",
            getattr(layer, "name", layer),
            type(layer).__name__,
            getattr(event, "index", None),
        )

        should_remap = False
        emit_insert_processed = True

        if isinstance(layer, Image):
            should_remap = self.session.accept(
                layer,
                getattr(event, "index", None),
            )

        elif isinstance(layer, Points):
            outcome = self._setup_points_layer(layer, allow_merge=True)
            should_remap = outcome is PointsInsertResult.ADDED
            emit_insert_processed = outcome is PointsInsertResult.ADDED

            if outcome is PointsInsertResult.CONFIG_PLACEHOLDER_MERGED:
                if should_remap:
                    self._remap_all_but_images()
                self.bus.publish(VideoContextChanged())
                self.bus.publish(LabelProgressChanged())
                return

        if should_remap:
            self._remap_all_but_images()

        self.bus.publish(VideoContextChanged())
        self.bus.publish(LabelProgressChanged())

        if emit_insert_processed:
            self.bus.publish(LayerInsertHandled(layer=layer))

    def _remap_all_but_images(self) -> None:
        for layer_ in self.viewer.layers:
            if not isinstance(layer_, Image):
                self._remap_frame_indices(layer_)

    def on_remove(self, event: Any) -> None:
        layer = getattr(event, "value", None)
        if layer is None:
            logger.debug("Lifecycle manager received remove event without value: %r", event)
            return

        logger.debug(
            "Lifecycle manager processing remove layer=%r type=%s",
            getattr(layer, "name", layer),
            type(layer).__name__,
        )

        with log_timing(
            logger,
            f"on_remove total layer={getattr(layer, 'name', layer)!r}",
            threshold_ms=0.01,
        ):
            self._handle_removed_layer(layer)
            self.bus.publish(LayerRemoveHandled(layer=layer))

    def _adopt_layer(self, layer: Any, index: int) -> None:
        logger.debug(
            "Lifecycle manager adopt layer=%r type=%s index=%s",
            getattr(layer, "name", layer),
            type(layer).__name__,
            index,
        )

        if isinstance(layer, Image):
            self.session.accept(layer, index)
        elif isinstance(layer, Points):
            if not self.registry.is_managed(layer):
                self._setup_points_layer(layer, allow_merge=False)

        if not isinstance(layer, Image):
            self._remap_frame_indices(layer)

    def _resolve_inserted_layer(self, event: Any) -> Any | None:
        return inserted_layer(self.viewer, event)
