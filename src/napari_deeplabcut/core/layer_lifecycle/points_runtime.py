"""A managed keypoint layer's wiring: its store and registration, frame context, add wrapper, key bindings."""

from __future__ import annotations

import logging
from collections.abc import Callable
from enum import Enum
from types import MethodType
from typing import TYPE_CHECKING, Any

from napari.layers import Points
from napari.utils.events import Event
from napari.utils.history import update_save_history
from pydantic import ValidationError

from ...core import keypoints
from ...core.edit_history import install_edit_history
from ...core.layer_record import frame_paths, metadata_keys, project_of, root_of, set_frame_paths, set_root
from ...core.layers import apply_bodypart_sizes, keep_bodypart_sizes, share_current_style
from ...core.metadata import migrate_points_layer_metadata
from ...events import KeypointLayerAdded
from ...napari_compat import install_add_wrapper
from .merge import PlaceholderConfigAction, merge_config_placeholder
from .registry import PointsLayerSetupRequest, PointsRuntimeResources

if TYPE_CHECKING:
    from ..keypoints import KeypointStore
    from .manager import LayerLifecycleManager

logger = logging.getLogger(__name__)


def attach_points_layer_runtime(
    manager: LayerLifecycleManager,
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
            logger.debug("Could not connect the layer's next-frame event", exc_info=True)
            pass

    if not resources.keybindings_installed:
        if install_input is not None:
            install_input(layer, controls=controls, store=store, viewer=manager.viewer)
        install_edit_history(layer, viewer=manager.viewer)
        share_current_style(layer)
        if install_viewer_input is not None and not manager.viewer_keybinds_installed:
            install_viewer_input(manager.viewer)
            manager.viewer_keybinds_installed = True
        resources.keybindings_installed = True

    return resources


def wire_points_layer(manager: LayerLifecycleManager, layer: Points) -> KeypointStore | None:
    """Lifecycle-owned wiring of a managed Points layer.

    The manager owns registration and lifecycle sequencing.
    Runtime/UI completion is delegated via points_layer_setup_requested.
    """
    if not manager.validate_header(layer):
        return None

    existing = keypoints.store_of(layer)
    if existing is not None:
        manager.register_managed_points_layer(layer, existing)

        runtime = manager.get_live_runtime(layer)
        existing_resources = None
        if runtime is not None:
            existing_resources = runtime.resources.get("points_runtime", None)

        req = PointsLayerSetupRequest(
            layer=layer,
            store=existing,
            existing_resources=existing_resources,
        )
        manager.bus.publish(KeypointLayerAdded(request=req))

        runtime = manager.get_live_runtime(layer)
        if runtime is not None and req.runtime_resources is not None:
            runtime.resources["points_runtime"] = req.runtime_resources

        return existing

    mig = migrate_points_layer_metadata(layer)
    if isinstance(mig, ValidationError):
        logger.warning(
            "Points metadata validation failed during wiring for layer=%r: %s",
            getattr(layer, "name", layer),
            mig,
        )

    store = keypoints.KeypointStore(manager.viewer, layer)
    manager.register_managed_points_layer(layer, store)

    keypoints.bind_store(layer, store)

    if proj := project_of(layer):
        manager.session.project_path = proj

    if not root_of(layer) and manager.session.meta.root:
        set_root(layer, manager.session.meta.root)
    if not frame_paths(layer) and manager.session.meta.paths:
        set_frame_paths(layer, manager.session.meta.paths)

    if root := root_of(layer):
        update_save_history(root)

    layer.text.visible = False
    apply_bodypart_sizes(layer)
    keep_bodypart_sizes(layer)

    req = PointsLayerSetupRequest(layer=layer, store=store)
    manager.bus.publish(KeypointLayerAdded(request=req))

    runtime = manager.get_live_runtime(layer)
    if runtime is not None and req.runtime_resources is not None:
        runtime.resources["points_runtime"] = req.runtime_resources

    logger.debug(
        "Wire points layer=%r existing_store=%s project=%s root=%s len_paths=%s",
        getattr(layer, "name", layer),
        keypoints.store_of(layer) is not None,
        project_of(layer),
        root_of(layer),
        len(frame_paths(layer)),
    )

    return store


class PointsInsertResult(str, Enum):
    ADDED = "added"
    CONFIG_PLACEHOLDER_MERGED = "config_placeholder_merged"
    SKIPPED = "skipped"


def setup_points_layer(
    manager: LayerLifecycleManager, layer: Points, *, allow_merge: bool = True
) -> PointsInsertResult:
    """Lifecycle-owned setup for an inserted/adopted Points layer."""
    if not manager.validate_header(layer):
        return PointsInsertResult.SKIPPED

    if allow_merge:
        action = merge_config_placeholder(manager, layer)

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

    store = wire_points_layer(manager, layer)
    if store is None:
        return PointsInsertResult.SKIPPED

    manager.apply_points_display_settings(layer)
    logger.debug(
        "Setup points layer=%r allow_merge=%s metadata_keys=%s",
        getattr(layer, "name", layer),
        allow_merge,
        metadata_keys(layer),
    )
    return PointsInsertResult.ADDED


def inserted_layer(viewer, event: Any) -> Any | None:
    """The layer an insert event is about: its value, else the layer at its index, else the last one."""
    # Best case: event carries the inserted value directly
    layer = getattr(event, "value", None)
    if layer is not None:
        return layer

    # Prefer explicit event index over “last item in source”
    index = getattr(event, "index", None)
    if isinstance(index, int):
        try:
            return viewer.layers[index]
        except (IndexError, KeyError, TypeError):
            pass

    # Conservative fallback only
    source = getattr(event, "source", None)
    try:
        if source:
            return source[-1]
    except (IndexError, TypeError):
        pass

    return None
