"""Opening a config.yaml or project.toml while keypoint layers are open.

The reader gives a keypoint schema with no markers (a "placeholder"). When keypoint
layers are already managed, the schema is offered to them: applied (their header and
colours updated, the placeholder removed), kept as a layer of its own, or cancelled. A
decision provider (the widget's dialog) chooses; without one, matching schemas are
applied and differing ones kept.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

from napari.layers import Points

from ...core.layer_record import keypoint_schema, marker_style, project_of, set_marker_style
from ...core.layer_versioning import mark_layer_presentation_changed
from ...core.metadata import MergePolicy, read_points_meta, write_points_meta
from ...events import KeypointLayersMerged, LabelProgressChanged
from .classify import is_config_placeholder_points_layer

if TYPE_CHECKING:
    from .manager import LayerLifecycleManager

logger = logging.getLogger(__name__)

#: how long the placeholder stays before it is taken out, so napari finishes adding it
LAYER_REMOVAL_DELAY_MS = 300


class PlaceholderConfigAction(str, Enum):
    APPLY_TO_CURRENT = "apply_to_current"
    KEEP_AS_SEPARATE_LAYER = "keep_as_separate_layer"
    CANCEL = "cancel"


class PlaceholderConfigDecisionProvider(Protocol):
    def resolve_placeholder_config_action(
        self,
        *,
        placeholder_layer: Any,
        managed_layers: tuple[Any, ...],
        added_keypoints: tuple[str, ...],
        message: str,
    ) -> PlaceholderConfigAction: ...


def merge_config_placeholder(manager: LayerLifecycleManager, layer: Points) -> PlaceholderConfigAction | None:
    """Handle insertion of a temporary config placeholder layer.

    Returns
    -------
    PlaceholderConfigAction | None
        - APPLY_TO_CURRENT: current managed layer(s) were updated
        - KEEP_AS_SEPARATE_LAYER: do not merge, continue normal setup for the new layer
        - CANCEL: discard placeholder and do not update anything
        - None: not applicable / not a placeholder
    """
    if not is_config_placeholder_points_layer(layer):
        return None

    managed = list(manager.iter_managed_points())
    if not managed:
        return None

    logger.debug(
        "Maybe handle config placeholder layer=%r project=%r managed_layers=%d",
        getattr(layer, "name", layer),
        project_of(layer),
        len(managed),
    )

    new_header = keypoint_schema(layer)
    if new_header is None:
        logger.debug(
            "Skipping config placeholder handling for layer=%r: missing/invalid header",
            getattr(layer, "name", layer),
        )
        return None

    reference_layer, _reference_store = managed[0]
    reference_header = keypoint_schema(reference_layer)
    if reference_header is None:
        logger.debug(
            "Skipping config placeholder handling for layer=%r: reference managed layer has no valid header",
            getattr(layer, "name", layer),
        )
        return None

    headers_equal = reference_header.model_dump() == new_header.model_dump()
    current_kpt_set = set(reference_header.bodyparts)
    new_kpt_set = set(new_header.bodyparts)
    diff = tuple(sorted(new_kpt_set.difference(current_kpt_set)))

    if diff:
        message = f"New keypoint{'s' if len(diff) > 1 else ''} {', '.join(diff)} found from config."
    elif not headers_equal:
        message = "Config keypoints differ from the current layer layout."
    else:
        message = ""

    action = resolve_placeholder_action(
        manager._placeholder_config_decision_provider,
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
        manager._single_shot_owned(
            LAYER_REMOVAL_DELAY_MS,
            lambda ly=layer: manager._remove_layer_if_present(ly),
        )
        return action

    # APPLY_TO_CURRENT
    if diff:
        manager.viewer.status = message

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
    config_style = marker_style(layer)
    for managed_layer, store in managed:
        current = marker_style(managed_layer)
        set_marker_style(
            managed_layer,
            config_colormap=config_style.config_colormap or current.config_colormap,
            face_color_cycles=config_style.face_color_cycles or current.face_color_cycles,
            colormap_name=config_style.colormap_name or current.colormap_name,
        )

        mark_layer_presentation_changed(managed_layer)
        store.layer = managed_layer

    def _finalize_placeholder_apply(ly=layer, affected=tuple(affected_layers)):
        manager._remove_layer_if_present(ly)
        manager.bus.publish(KeypointLayersMerged(layers=tuple(affected)))
        manager.bus.publish(LabelProgressChanged())

    manager._single_shot_owned(LAYER_REMOVAL_DELAY_MS, _finalize_placeholder_apply)
    return action


def resolve_placeholder_action(
    provider: PlaceholderConfigDecisionProvider | None,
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
