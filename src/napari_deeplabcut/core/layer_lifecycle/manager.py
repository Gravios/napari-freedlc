# src/napari_deeplabcut/core/layer_lifecycle/manager.py
from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from enum import Enum
from types import MethodType
from typing import TYPE_CHECKING, Any

import numpy as np
from napari.layers import Image, Layer, Points, Tracks
from napari.utils.events import Event
from napari.utils.history import update_save_history
from qtpy.QtCore import QObject

from napari_deeplabcut.core.video_sessions import role_of

from ...core import keypoints
from ...core.edit_history import install_edit_history, not_an_edit
from ...core.io import is_video
from ...core.layer_changes import deferred_while_busy
from ...core.layer_versioning import mark_layer_presentation_changed
from ...core.layers import apply_bodypart_sizes, keep_bodypart_sizes, share_current_style
from ...core.metadata import (
    MergePolicy,
    infer_image_root,
    migrate_points_layer_metadata,
    read_points_meta,
    sync_points_from_image,
    write_points_meta,
)
from ...core.models import AnnotationKind, DLCHeaderModel, ImageMetadata, PointsMetadata
from ...core.project_paths import (
    PathMatchPolicy,
    dlc_layer_meta,
    infer_dlc_project_from_video_path,
    resolve_project_path_from_image_layer,
)
from ...core.remap import remap_layer_data_by_paths
from ...events import (
    ExistingLayersAdopted,
    ImageLayerAdopted,
    KeypointLayerAdded,
    KeypointLayerRemoved,
    KeypointLayersMerged,
    LabelProgressChanged,
    LayerInserted,
    LayerInsertHandled,
    LayerRemoved,
    LayerRemoveHandled,
    SessionConflict,
    TracksLayerRemoved,
    VideoContextChanged,
    VideoLayerAvailability,
    event_bus,
)
from ...napari_compat import install_add_wrapper
from ...napari_compat.window import keep_keys_on_canvas
from ...tracking.core.data import TRACKING_LAYER_METADATA_KEY, is_tracking_result_points_layer
from ...utils.debug import log_timing
from ...utils.qt_timers import OwnedTimersMixin
from .display_settings import PointsDisplaySource, apply_points_display_role
from .merge import PlaceholderConfigAction, PlaceholderConfigDecisionProvider
from .registry import (
    ClearedRegistryEntry,
    ManagedPointsRuntime,
    PointsLayerSetupRequest,
    PointsRuntimeResources,
    RegistryAuditReport,
    RuntimeRegistry,
)

if TYPE_CHECKING:
    import napari

    from ..keypoints import KeypointStore

logger = logging.getLogger(__name__)

LAYER_REMOVAL_DELAY_MS = 300


class PointsInsertResult(str, Enum):
    ADDED = "added"
    CONFIG_PLACEHOLDER_MERGED = "config_placeholder_merged"
    SKIPPED = "skipped"


class LayerLifecycleManager(QObject, OwnedTimersMixin):
    """Lifecycle wrapper around existing widget behavior.

    Goals
    -----
    - centralize viewer layer event entry points
    - own the runtime registry for managed Points layers
    - centralize layer liveness / store resolution
    - keep current behavior by delegating back into widget-owned hooks

    Non-goals (for now)
    -------------------
    - full reconciliation engine
    - moving all logic out of the widget
    - changing merge/remap policies
    """

    # The manager publishes what happened on the viewer's event bus (events.types):
    # KeypointLayerAdded / KeypointLayersMerged / KeypointLayerRemoved, TracksLayerRemoved,
    # ImageLayerAdopted, VideoLayerAvailability, VideoContextChanged, LabelProgressChanged,
    # ExistingLayersAdopted, LayerInsertHandled / LayerRemoveHandled, SessionConflict.

    def __init__(self, viewer: napari.Viewer, *, parent: QObject | None = None) -> None:
        super().__init__(parent=parent)

        self.viewer = viewer
        self.bus = event_bus(viewer)
        self._layer_subscriptions: list[Any] = []
        self.registry: RuntimeRegistry[Any] = RuntimeRegistry()
        self._placeholder_config_decision_provider: PlaceholderConfigDecisionProvider | None = None

        # Lifecycle-owned viewer/image context
        self._active_dlc_image_layer_id: int | None = None
        self._image_meta = ImageMetadata()
        self._project_path: str | None = None

        self._attached = False
        self.viewer_keybinds_installed = False

        self._init_owned_timers()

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
        """Iterate only live managed Points layers and their stores."""
        for layer, runtime in self.registry.iter_live_items():
            if isinstance(layer, Points):
                yield layer, runtime.store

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

    # ------------------------------------------------------------------ #
    # lifecycle-owned image/project context                              #
    # ------------------------------------------------------------------ #

    @property
    def image_meta(self) -> ImageMetadata:
        return self._image_meta

    @property
    def project_path(self) -> str | None:
        return self._project_path

    @project_path.setter
    def project_path(self, value: str | None) -> None:
        self._project_path = value

    @property
    def image_root(self) -> str | None:
        return self._image_meta.root

    @property
    def image_paths(self) -> list[str] | None:
        return self._image_meta.paths

    @property
    def image_name(self) -> str | None:
        return self._image_meta.name

    def image_frames_changed(self, layer: Image) -> None:
        """The session image layer lost or regained a frame: refresh the cached paths and shape."""
        if self._active_dlc_image_layer_id != id(layer):
            return
        paths = (layer.metadata or {}).get("paths")
        try:
            shape = tuple(layer.level_shapes[0])
        except Exception:
            shape = self._image_meta.shape
        self._image_meta = self._image_meta.model_copy(update={"paths": list(paths) if paths else None, "shape": shape})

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

    def _dlc_meta_for_layer(self, layer: Layer) -> dict | None:
        md = layer.metadata or {}
        if not isinstance(md, dict):
            return None
        payload = md.get("dlc", None)
        return payload if isinstance(payload, dict) else None

    def is_dlc_session_image_layer(self, layer: Image) -> bool:
        payload = self._dlc_meta_for_layer(layer)
        if not payload:
            return False

        role = payload.get("session_role", None)
        ctx = payload.get("project_context", None)

        return role in {"image", "video"} and isinstance(ctx, dict) and bool(ctx)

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

        if self.is_config_placeholder_points_layer(layer):
            return False

        try:
            data = np.asarray(layer.data) if layer.data is not None else np.empty((0, 3))
        except Exception:
            return False

        if data.ndim != 2 or len(data) == 0:
            return False

        if LayerLifecycleManager.is_tracking_result_layer(layer):
            return True

        return self.is_managed(layer) and self.validate_header(layer)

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
            if self.is_plottable_traj_layer(layer) and not LayerLifecycleManager.is_tracking_result_layer(layer):
                return layer

        for layer in self.iter_tracking_result_layers():
            if self.is_plottable_traj_layer(layer):
                return layer

        for layer in self.iter_plottable_traj_layers():
            return layer

        return None

    def active_dlc_image_layer(self) -> Image | None:
        if self._active_dlc_image_layer_id is None:
            return None

        for layer in self.viewer.layers:
            if id(layer) == self._active_dlc_image_layer_id and isinstance(layer, Image):
                return layer

        return None

    def can_accept_dlc_session_image(self, layer: Image) -> tuple[bool, str | None]:
        active = self.active_dlc_image_layer()
        if active is None:
            return True, None
        if active is layer:
            return True, None
        return (
            False,
            "A DLC project/video is already open.\n"
            "The plugin will attempt to load annotations from the new project, "
            "but will not load the video.\n\n"
            "If you meant to load extra annotations for the current video, "
            "please only load the corresponding h5 files.\n"
            "If you meant to switch to a different project/video, "
            "please save and clear the current layers before loading the new labeled data folder.",
        )

    def _reject_conflicting_dlc_image_layer(self, layer: Image, reason: str) -> None:
        """Reject a conflicting DLC session image safely.

        Do not remove synchronously inside the insert callback:
        napari may still be finalizing list insertion / selection.
        """

        mine, open_ = role_of(layer), role_of(self.active_dlc_image_layer())
        if mine is not None and open_ is not None and mine[0] == open_[0]:
            # the same workspace video opened again: the video sessions take its layers out and say so
            logger.debug("Same video opened again; its image layer %r is taken out", layer.name)
        else:
            self.viewer.status = reason
            self.bus.publish(SessionConflict(reason=reason))

        def _remove_later(ly=layer):
            try:
                if ly in self.viewer.layers:
                    self.viewer.layers.remove(ly)
            except Exception:
                logger.debug(
                    "Failed to remove conflicting DLC image layer %r",
                    getattr(ly, "name", ly),
                    exc_info=True,
                )

        self._single_shot_owned(0, _remove_later)

    # ------------------------------------------------------------------ #
    # Layer setup managers                                               #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _layer_source_path(layer) -> str | None:
        """Best-effort access to napari layer source path (may not exist)."""
        try:
            src = getattr(layer, "source", None)
            p = getattr(src, "path", None) if src is not None else None
            return str(p) if p else None
        except Exception:
            return None

    @staticmethod
    def get_header_model_from_metadata(md: dict) -> DLCHeaderModel | None:
        """Return DLCHeaderModel from metadata payload, if possible."""
        if not isinstance(md, dict):
            return None

        hdr = md.get("header", None)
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

    @staticmethod
    def is_multianimal(layer) -> bool:
        """Return True if this layer looks like a multi-animal Points layer."""
        if layer is None or not isinstance(layer, Points):
            return False

        md = layer.metadata or {}
        hdr = LayerLifecycleManager.get_header_model_from_metadata(md)
        if hdr is None:
            return False

        try:
            inds = hdr.individuals
            # return bool(inds and len(inds) > 0 and str(inds[0]) != "")
            return any(str(ind) != "" for ind in inds)
        except Exception:
            return False

    @staticmethod
    def is_config_placeholder_points_layer(layer: Points) -> bool:
        """Return True if this looks like the temporary config placeholder layer.

        - must be a Points layer
        - must carry a project hint
        - must not already be tied to image/root/paths context
        - must not contain actual point data
        """
        if layer is None or not isinstance(layer, Points):
            return False

        md = layer.metadata or {}
        if not md.get("project"):
            return False

        # Real labeled/prediction layers usually carry image/root/paths context.
        if md.get("root") or md.get("paths"):
            return False

        try:
            data = np.asarray(layer.data) if layer.data is not None else np.empty((0, 3))
        except Exception:
            data = np.empty((0, 3))

        return data.size == 0

    @staticmethod
    def is_machine_label_layer(layer: Any) -> bool:
        """Return True if this Points layer represents loaded machine labels.

        The source of truth is IO provenance:
            layer.metadata["io"]["kind"] == AnnotationKind.MACHINE

        This is better than detecting from the layer name because users may
        rename layers.
        """
        if layer is None or not isinstance(layer, Points):
            return False

        if LayerLifecycleManager.is_tracking_result_layer(layer):
            return False

        md = getattr(layer, "metadata", {}) or {}
        if not isinstance(md, dict):
            return False

        io_payload = md.get("io", None)
        if not isinstance(io_payload, dict):
            return False

        kind = io_payload.get("kind", None)

        if kind is AnnotationKind.MACHINE:
            return True

        # Be tolerant if metadata has been serialized/deserialized.
        try:
            return AnnotationKind(kind) is AnnotationKind.MACHINE
        except Exception:
            pass

        return str(kind).lower() in {
            "machine",
            "annotationkind.machine",
        }

    def points_display_role(self, layer: Any) -> PointsDisplaySource | None:
        """Resolve the semantic display role for a Points layer, if any."""
        if LayerLifecycleManager.is_tracking_result_layer(layer):
            return PointsDisplaySource.TRACKING_RESULT

        if LayerLifecycleManager.is_machine_label_layer(layer):
            return PointsDisplaySource.MACHINE_LABELS

        return None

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

    def validate_header(self, layer: Points) -> bool:
        res = read_points_meta(layer, migrate_legacy=True, drop_controls=True, drop_header=False)
        if hasattr(res, "errors") or getattr(res, "header", None) is None:
            # self.viewer.status = (
            #     "This Points layer does not look like a DLC keypoints layer. Missing a valid DLC header."
            # )
            logger.debug("Points layer %r failed DLC header validation: %s", getattr(layer, "name", layer), res)
            return False
        return True

    def _update_image_meta_from_layer(self, layer: Image) -> bool:
        """Update lifecycle-owned image metadata from an Image layer.

        Returns
        -------
        bool
            True if the authoritative image context changed, else False.
        """
        md = layer.metadata or {}

        paths = md.get("paths")
        try:
            shape = layer.level_shapes[0]
        except Exception:
            shape = None

        root = infer_image_root(
            explicit_root=md.get("root"),
            paths=paths,
            source_path=self._layer_source_path(layer),
        )

        incoming = ImageMetadata(
            paths=list(paths) if paths else None,
            root=str(root) if root else None,
            shape=tuple(shape) if shape is not None else None,
            name=getattr(layer, "name", None),
        )

        base = self._image_meta
        merged = base.model_copy(deep=True)
        for field, value in incoming.model_dump().items():
            if getattr(merged, field) in (None, "", []) and value not in (None, "", []):
                setattr(merged, field, value)

        changed = merged != self._image_meta
        self._image_meta = merged
        return changed

    def _sync_points_layers_from_image_meta(self) -> None:
        """Sync managed/all points metadata from lifecycle-owned image context."""
        if self._image_meta is None:
            return

        for ly in list(self.viewer.layers):
            if not isinstance(ly, Points):
                continue

            if ly.metadata is None:
                ly.metadata = {}

            res = read_points_meta(ly, migrate_legacy=True, drop_controls=False, drop_header=False)
            if hasattr(res, "errors"):
                logger.warning(
                    "Points metadata validation failed during sync for layer=%r: %s",
                    getattr(ly, "name", ly),
                    res,
                )
                continue

            pts_model: PointsMetadata = res
            synced = sync_points_from_image(self._image_meta, pts_model)

            out = write_points_meta(
                ly,
                synced,
                merge_policy=MergePolicy.MERGE_MISSING,
                migrate_legacy=True,
                validate=True,
            )
            if hasattr(out, "errors"):
                logger.warning(
                    "Failed to write synced points metadata for layer=%r: %s",
                    getattr(ly, "name", ly),
                    out,
                )

    def _cache_project_path_from_image_layer(self, layer: Image) -> None:
        """Best-effort lifecycle-owned cache of project path from an image/video layer."""
        project_path = resolve_project_path_from_image_layer(layer)
        if project_path is None:
            return

        self._project_path = project_path
        try:
            layer.metadata = dict(layer.metadata or {})
            layer.metadata.setdefault("project", self._project_path)
        except Exception:
            logger.debug(
                "Failed to set project path metadata on image layer %r",
                getattr(layer, "name", layer),
                exc_info=True,
            )

        self.bus.publish(VideoContextChanged())

    def _setup_image_layer(self, layer: Image, index: int | None = None, *, reorder: bool = True) -> None:
        """Lifecycle-owned setup for an inserted/adopted Image layer."""
        md = layer.metadata or {}
        paths = md.get("paths")
        if paths is None:
            try:
                if is_video(layer.name):
                    self.bus.publish(VideoLayerAvailability(available=True))
            except Exception:
                pass

        self._active_dlc_image_layer_id = id(layer)
        context_changed = self._update_image_meta_from_layer(layer)

        if not self._project_path:
            self._cache_project_path_from_image_layer(layer)
            if self._project_path is not None:
                try:
                    layer.metadata = dict(layer.metadata or {})
                    layer.metadata.setdefault("project", self._project_path)
                except Exception:
                    logger.debug(
                        "Failed to set project path metadata on image layer %r",
                        getattr(layer, "name", layer),
                        exc_info=True,
                    )

        if context_changed:
            self._sync_points_layers_from_image_meta()

        self.bus.publish(VideoContextChanged())

        logger.debug(
            "Setup image layer=%r index=%s reorder=%s paths_count=%s root=%r context_changed=%s",
            getattr(layer, "name", layer),
            index,
            reorder,
            len(md.get("paths") or []),
            md.get("root"),
            context_changed,
        )

        # the widget keeps session images at the bottom; it moves only layers with a known position
        self.bus.publish(ImageLayerAdopted(layer=layer, index=index if reorder else None))

    def _wire_points_layer(self, layer: Points) -> KeypointStore | None:
        """Lifecycle-owned wiring of a managed Points layer.

        The manager owns registration and lifecycle sequencing.
        Runtime/UI completion is delegated via points_layer_setup_requested.
        """
        if not self.validate_header(layer):
            return None

        existing = keypoints.store_of(layer)
        if existing is not None:
            self.register_managed_points_layer(layer, existing)

            runtime = self.get_live_runtime(layer)
            existing_resources = None
            if runtime is not None:
                existing_resources = runtime.resources.get("points_runtime", None)

            req = PointsLayerSetupRequest(
                layer=layer,
                store=existing,
                existing_resources=existing_resources,
            )
            self.bus.publish(KeypointLayerAdded(request=req))

            runtime = self.get_live_runtime(layer)
            if runtime is not None and req.runtime_resources is not None:
                runtime.resources["points_runtime"] = req.runtime_resources

            return existing

        mig = migrate_points_layer_metadata(layer)
        if hasattr(mig, "errors"):
            logger.warning(
                "Points metadata validation failed during wiring for layer=%r: %s",
                getattr(layer, "name", layer),
                mig,
            )

        store = keypoints.KeypointStore(self.viewer, layer)
        self.register_managed_points_layer(layer, store)

        keypoints.bind_store(layer, store)

        proj = layer.metadata.get("project")
        if proj:
            self._project_path = proj

        if not layer.metadata.get("root") and self._image_meta.root:
            layer.metadata["root"] = self._image_meta.root
        if not layer.metadata.get("paths") and self._image_meta.paths:
            layer.metadata["paths"] = self._image_meta.paths

        if root := layer.metadata.get("root"):
            update_save_history(root)

        layer.text.visible = False
        apply_bodypart_sizes(layer)
        keep_bodypart_sizes(layer)

        req = PointsLayerSetupRequest(layer=layer, store=store)
        self.bus.publish(KeypointLayerAdded(request=req))

        runtime = self.get_live_runtime(layer)
        if runtime is not None and req.runtime_resources is not None:
            runtime.resources["points_runtime"] = req.runtime_resources

        md = layer.metadata or {}
        logger.debug(
            "Wire points layer=%r existing_store=%s project=%s root=%s len_paths=%s",
            getattr(layer, "name", layer),
            keypoints.store_of(layer) is not None,
            md.get("project"),
            md.get("root"),
            len(md.get("paths", [])),
        )

        return store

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

    def _setup_points_layer(
        self,
        layer: Points,
        *,
        allow_merge: bool = True,
    ) -> PointsInsertResult:
        """Lifecycle-owned setup for an inserted/adopted Points layer."""
        if not self.validate_header(layer):
            return PointsInsertResult.SKIPPED

        if allow_merge:
            action = self._maybe_merge_config_points_layer(layer)

            if action is PlaceholderConfigAction.APPLY_TO_CURRENT:
                logger.debug(
                    "Applied config placeholder layer=%r to current managed layer(s)",
                    getattr(layer, "name", layer),
                )
                return PointsInsertResult.CONFIG_PLACEHOLDER_MERGED

            if action is PlaceholderConfigAction.CANCEL:
                logger.debug(
                    "Cancelled config placeholder handling for layer=%r",
                    getattr(layer, "name", layer),
                )
                return PointsInsertResult.SKIPPED

            # KEEP_AS_SEPARATE_LAYER means continue normal setup below.

        store = self._wire_points_layer(layer)
        if store is None:
            return PointsInsertResult.SKIPPED

        self.apply_points_display_settings(layer)
        logger.debug(
            "Setup points layer=%r allow_merge=%s metadata_keys=%s",
            getattr(layer, "name", layer),
            allow_merge,
            sorted((layer.metadata or {}).keys()),
        )
        return PointsInsertResult.ADDED

    def _schedule_post_remove_refresh(self) -> None:
        """Coalesce repeated UI refreshes during layer removal bursts."""
        self._schedule_once("post_remove_refresh", 0, self._flush_post_remove_refresh)

    def _flush_post_remove_refresh(self) -> None:
        with log_timing(logger, "_flush_post_remove_refresh total", threshold_ms=0.01):
            self.bus.publish(VideoContextChanged())
            self.bus.publish(LabelProgressChanged())

    def _handle_removed_layer(self, layer: Any) -> None:
        """Lifecycle-owned remove handling.

        Transitional note:
        ------------------
        UI/menu cleanup still delegates to a widget-owned UI hook.
        """
        with log_timing(
            logger,
            f"_handle_removed_layer total layer={getattr(layer, 'name', layer)!r}",
            threshold_ms=0.01,
        ):
            if isinstance(layer, Points):
                with log_timing(
                    logger,
                    f"unregister_managed_layer layer={getattr(layer, 'name', layer)!r}",
                    threshold_ms=0.01,
                ):
                    store = self.unregister_managed_layer(layer)

                if store is not None:
                    # managed layers left; plain Points layers (tracking results, a config
                    # placeholder, the user's own) do not keep the keypoint controls alive
                    n_points_layer = self.managed_points_count()
                    with log_timing(
                        logger,
                        f"points_layer_removed_requested layer={getattr(layer, 'name', layer)!r}",
                        threshold_ms=0.01,
                    ):
                        self.bus.publish(KeypointLayerRemoved(layer=layer, remaining=n_points_layer))

            elif isinstance(layer, Image):
                if self._active_dlc_image_layer_id == id(layer):
                    self._active_dlc_image_layer_id = None
                    self._image_meta = ImageMetadata()
                    self._project_path = None

                    paths = layer.metadata.get("paths")
                    if paths is None:
                        self.bus.publish(VideoLayerAvailability(available=False))
                else:
                    logger.debug(
                        "Removed non-session or inactive image layer=%r; keeping current DLC session context.",
                        getattr(layer, "name", layer),
                    )

            elif isinstance(layer, Tracks):
                self.bus.publish(TracksLayerRemoved(layer=layer))

            self._schedule_post_remove_refresh()

    def _remap_frame_indices(self, layer: Any) -> None:
        """Lifecycle-owned remap of non-Image layer time/frame indices."""
        try:
            new_paths = self._image_meta.paths
            if not new_paths:
                return

            if layer.metadata is None:
                layer.metadata = {}

            md = layer.metadata
            old_paths = md.get("paths") or []

            try:
                safe_image_meta = self._image_meta.model_dump(exclude_none=True)
                safe_image_meta.pop("paths", None)
                layer.metadata.update(safe_image_meta)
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
                layer.metadata["paths"] = list(new_paths)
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

    def _maybe_merge_config_points_layer(self, layer: Points) -> PlaceholderConfigAction | None:
        """Handle insertion of a temporary config placeholder layer.

        Returns
        -------
        PlaceholderConfigAction | None
            - APPLY_TO_CURRENT: current managed layer(s) were updated
            - KEEP_AS_SEPARATE_LAYER: do not merge, continue normal setup for the new layer
            - CANCEL: discard placeholder and do not update anything
            - None: not applicable / not a placeholder
        """
        if not self.is_config_placeholder_points_layer(layer):
            return None

        managed = list(self.iter_managed_points())
        if not managed:
            return None

        md = layer.metadata or {}
        logger.debug(
            "Maybe handle config placeholder layer=%r project=%r managed_layers=%d",
            getattr(layer, "name", layer),
            md.get("project"),
            len(managed),
        )

        new_metadata = md.copy()
        new_header = self.get_header_model_from_metadata(new_metadata)
        if new_header is None:
            logger.debug(
                "Skipping config placeholder handling for layer=%r: missing/invalid header",
                getattr(layer, "name", layer),
            )
            return None

        reference_layer, _reference_store = managed[0]
        reference_header = self.get_header_model_from_metadata(reference_layer.metadata or {})
        if reference_header is None:
            logger.debug(
                "Skipping config placeholder handling for layer=%r: reference managed layer has no valid header",
                getattr(layer, "name", layer),
            )
            return None

        # current_keypoint_set = set(reference_header.bodyparts)
        # new_keypoint_set = set(new_header.bodyparts)
        # diff = tuple(sorted(new_keypoint_set.difference(current_keypoint_set)))
        headers_equal = reference_header.model_dump() == new_header.model_dump()
        current_kpt_set = set(reference_header.bodyparts)
        new_kpt_set = set(new_header.bodyparts)
        diff = tuple(sorted(new_kpt_set.difference(current_kpt_set)))

        # message = f"New keypoint{'s' if len(diff) > 1 else ''} {', '.join(diff)} found from config." if diff else ""

        if diff:
            message = f"New keypoint{'s' if len(diff) > 1 else ''} {', '.join(diff)} found from config."
        elif not headers_equal:
            message = "Config keypoints differ from the current layer layout."
        else:
            message = ""

        action = self._resolve_placeholder_config_action(
            placeholder_layer=layer,
            managed_layers=tuple(ly for ly, _ in managed if ly is not layer),
            added_keypoints=diff,
            headers_match=headers_equal,
            message=message,
        )

        if action is PlaceholderConfigAction.KEEP_AS_SEPARATE_LAYER:
            logger.debug(
                "Keeping config placeholder layer=%r as separate layer",
                getattr(layer, "name", layer),
            )
            return action

        if action is PlaceholderConfigAction.CANCEL:
            logger.debug(
                "Cancelling placeholder config insertion for layer=%r",
                getattr(layer, "name", layer),
            )
            self._single_shot_owned(
                LAYER_REMOVAL_DELAY_MS,
                lambda ly=layer: self._remove_layer_if_present(ly),
            )
            return action

        # APPLY_TO_CURRENT
        if diff:
            self.viewer.status = message

        affected_layers: list[Points] = []

        # Merge header into all managed layers.
        for managed_layer, store in managed:
            pts = read_points_meta(
                managed_layer,
                migrate_legacy=True,
                drop_controls=True,
                drop_header=False,
            )
            if not hasattr(pts, "errors"):
                updated = pts.model_copy(update={"header": new_header})
                write_points_meta(
                    managed_layer,
                    updated,
                    merge_policy=MergePolicy.MERGE,
                    fields={"header"},
                )
            store.layer = managed_layer
            affected_layers.append(managed_layer)

        # Apply presentation metadata to existing managed layers.
        for managed_layer, store in managed:
            managed_layer.metadata["config_colormap"] = new_metadata.get(
                "config_colormap",
                managed_layer.metadata.get("config_colormap"),
            )
            if "face_color_cycles" in new_metadata:
                managed_layer.metadata["face_color_cycles"] = new_metadata["face_color_cycles"]
            managed_layer.metadata["colormap_name"] = new_metadata.get(
                "colormap_name",
                managed_layer.metadata.get("colormap_name"),
            )

            mark_layer_presentation_changed(managed_layer)
            store.layer = managed_layer

        def _finalize_placeholder_apply(ly=layer, affected=tuple(affected_layers)):
            self._remove_layer_if_present(ly)
            self.bus.publish(KeypointLayersMerged(layers=tuple(affected)))
            self.bus.publish(LabelProgressChanged())

        self._single_shot_owned(LAYER_REMOVAL_DELAY_MS, _finalize_placeholder_apply)
        return action

    def _resolve_placeholder_config_action(
        self,
        *,
        placeholder_layer: Any,
        managed_layers: tuple[Any, ...],
        added_keypoints: tuple[str, ...],
        headers_match: bool,
        message: str,
    ) -> PlaceholderConfigAction:

        def _default_action() -> PlaceholderConfigAction:
            if headers_match:
                return PlaceholderConfigAction.APPLY_TO_CURRENT
            return PlaceholderConfigAction.KEEP_AS_SEPARATE_LAYER

        provider = self._placeholder_config_decision_provider
        if provider is None:
            return _default_action()

        try:
            result = provider.resolve_placeholder_config_action(
                placeholder_layer=placeholder_layer,
                managed_layers=managed_layers,
                added_keypoints=added_keypoints,
                message=message,
            )
        except Exception:
            mode = _default_action()
            logger.debug(
                "Placeholder config decision provider failed; defaulting to %s",
                mode,
                exc_info=True,
            )
            return mode

        if not isinstance(result, PlaceholderConfigAction):
            mode = _default_action()
            logger.warning(
                "Placeholder config decision provider returned invalid result %r; "
                "expected PlaceholderConfigAction. Defaulting to %s",
                result,
                mode,
            )
            return mode

        return result

    def attach_points_layer_runtime(
        self,
        *,
        layer: Points,
        store: keypoints.KeypointStore,
        controls: Any,
        resolve_layer_by_id: Callable[[int], Points | None],
        get_label_mode: Callable[[], Any],
        schedule_recolor: Callable[[Points], None],
        existing_resources: PointsRuntimeResources | None = None,
        install_input: Callable[..., None] | None = None,
        install_viewer_input: Callable[[Any], None] | None = None,
    ) -> PointsRuntimeResources:
        """Attach managed runtime behavior to a Points layer.

        Responsibilities
        ----------------
        - bind lifecycle-backed layer resolution to the store
        - bind label-mode getter to the store
        - install paste patch
        - install add wrapper
        - add/connect query_next_frame event
        - install points-layer keybindings and the mouse scheme, through ``install_input``
          and ``install_viewer_input`` (``ui/layer_input.py``): the caller hands them in,
          so this core module does not import the ui and config layers

        This helper does NOT:
        - register the runtime in the lifecycle registry
        - own UI/menu setup
        - decide merge/remap/save policy
        """
        resources = existing_resources or PointsRuntimeResources()

        # Narrow lifecycle dependencies injected explicitly.
        store.attach_layer_resolver(resolve_layer_by_id)
        store.set_label_mode_getter(get_label_mode)

        # Add layer to store
        if not resources.add_wrapper_installed:
            add_impl = MethodType(keypoints.KeypointStore.add, store)
            install_add_wrapper(layer, add_impl=add_impl, schedule_recolor=schedule_recolor)
            resources.add_wrapper_installed = True

        # layer-specific navigation event
        if not hasattr(layer.events, "query_next_frame"):
            layer.events.add(query_next_frame=Event)
            resources.query_next_frame_event_added = True

        if not resources.query_next_frame_connected:
            try:
                layer.events.query_next_frame.connect(store._advance_step)
                resources.query_next_frame_connected = True
            except Exception:
                pass

        if not resources.keybindings_installed:
            if install_input is not None:
                install_input(layer, controls=controls, store=store, viewer=self.viewer)
            install_edit_history(layer, viewer=self.viewer)
            share_current_style(layer)
            if install_viewer_input is not None and not self.viewer_keybinds_installed:
                install_viewer_input(self.viewer)
                self.viewer_keybinds_installed = True
            resources.keybindings_installed = True

        return resources

    # ------------------------------------------------------------------ #
    # Tracking-result layer support                                      #
    # ------------------------------------------------------------------ #

    def tracking_result_metadata(self, layer: Any) -> dict | None:
        """Return tracking-result metadata payload for a Points layer, if present."""
        if layer is None or not isinstance(layer, Points):
            return None

        md = getattr(layer, "metadata", {}) or {}
        payload = md.get(TRACKING_LAYER_METADATA_KEY, None)
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def is_tracking_result_layer(layer: Any) -> bool:
        """
        Authoritative viewer/session-facing predicate for tracking-result layers.

        Notes
        -----
        This delegates the raw metadata check to the tracking module but keeps
        the semantic classification entry point centralized in the lifecycle manager.
        """
        return bool(isinstance(layer, Points) and is_tracking_result_points_layer(layer))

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

        if self.is_config_placeholder_points_layer(layer):
            return False

        try:
            data = np.asarray(layer.data) if layer.data is not None else np.empty((0, 3))
        except Exception:
            return False

        if data.ndim != 2 or len(data) == 0:
            return False

        # Tracking-result targets are allowed, but they are never "managed DLC"
        # for the managed-only pass.
        if LayerLifecycleManager.is_tracking_result_layer(layer):
            return not require_managed

        if not self.validate_header(layer):
            return False

        if require_managed and not self.is_managed(layer):
            return False

        return True

    def iter_tracking_result_layers(self) -> Iterator[Points]:
        """Iterate live tracking-result Points layers in current viewer order."""
        for layer in self.viewer.layers:
            if isinstance(layer, Points) and LayerLifecycleManager.is_tracking_result_layer(layer):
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
            should_remap = self._maybe_accept_and_setup_image_layer(
                layer,
                getattr(event, "index", None),
            )

        elif isinstance(layer, Points):
            outcome = self._setup_points_layer(layer, allow_merge=True)
            should_remap = outcome is PointsInsertResult.ADDED
            emit_insert_processed = outcome is PointsInsertResult.ADDED
            if outcome in (PointsInsertResult.ADDED, PointsInsertResult.CONFIG_PLACEHOLDER_MERGED):
                should_remap = self._adopt_videos_now_in_a_project() or should_remap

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

    def _maybe_accept_and_setup_image_layer(self, layer: Image, index: int | None) -> bool:
        if not self.is_dlc_session_image_layer(layer):
            logger.debug(
                "Ignoring non-DLC image layer during lifecycle setup: %r",
                getattr(layer, "name", layer),
            )
            return False

        ok, reason = self.can_accept_dlc_session_image(layer)
        if not ok:
            self._reject_conflicting_dlc_image_layer(
                layer,
                reason or "Conflicting DLC project/video layer",
            )
            return False

        self._setup_image_layer(layer, index, reorder=True)
        return True

    def _adopt_videos_now_in_a_project(self) -> bool:
        """Bring a video opened before its project was known into the session.

        A video opened with no config.yaml near it is a plain layer. When a keypoint
        layer arrives later (its config.yaml opened, say, or the file created since),
        the plugin's plain video layers are looked at again, and the first one that now
        has a project becomes the session video. Nothing happens while there is one.
        Returns whether a video joined.
        """
        if self.active_dlc_image_layer() is not None:
            return False
        for layer in list(self.viewer.layers):
            if not isinstance(layer, Image) or self.is_dlc_session_image_layer(layer):
                continue
            if self._dlc_meta_for_layer(layer) is None:
                continue  # not opened by the plugin's video reader
            path = getattr(getattr(layer, "source", None), "path", None)
            if not path or not is_video(str(path)):
                continue
            context = infer_dlc_project_from_video_path(path)
            if context is None:
                continue
            layer.metadata["dlc"] = dlc_layer_meta(session_role="video", project_context=context)
            if self._maybe_accept_and_setup_image_layer(layer, list(self.viewer.layers).index(layer)):
                logger.info("Video %r joined the session of project %s", layer.name, context.project_root)
                return True
        return False

    def _adopt_layer(self, layer: Any, index: int) -> None:
        logger.debug(
            "Lifecycle manager adopt layer=%r type=%s index=%s",
            getattr(layer, "name", layer),
            type(layer).__name__,
            index,
        )

        if isinstance(layer, Image):
            self._maybe_accept_and_setup_image_layer(layer, index)
        elif isinstance(layer, Points):
            if not self.registry.is_managed(layer):
                self._setup_points_layer(layer, allow_merge=False)
            self._adopt_videos_now_in_a_project()

        if not isinstance(layer, Image):
            self._remap_frame_indices(layer)

    def _resolve_inserted_layer(self, event: Any) -> Any | None:
        # Best case: event carries the inserted value directly
        layer = getattr(event, "value", None)
        if layer is not None:
            return layer

        # Prefer explicit event index over “last item in source”
        index = getattr(event, "index", None)
        if isinstance(index, int):
            try:
                return self.viewer.layers[index]
            except Exception:
                pass

        # Conservative fallback only
        source = getattr(event, "source", None)
        try:
            if source:
                return source[-1]
        except Exception:
            pass

        return None
