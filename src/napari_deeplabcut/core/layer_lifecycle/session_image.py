"""The session's image layer: the frames (or video) the keypoint layers are drawn on.

One image layer at a time is the session's: a workspace video's frames, or a video in a
DLC project. :class:`SessionImage` accepts it (or turns away a second one), keeps what it
says -- its frame paths, root, shape and name (``meta``) and its project -- and hands
that to the keypoint layers. The lifecycle manager owns one and routes image layers to it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from napari.layers import Image, Points

from ...core.config_sync import layer_source_path
from ...core.io import is_video
from ...core.layer_record import frame_paths, root_of, session_info, set_project, set_session_info
from ...core.metadata import MergePolicy, infer_image_root, read_points_meta, sync_points_from_image, write_points_meta
from ...core.models import ImageMetadata, PointsMetadata
from ...core.project_paths import (
    dlc_layer_meta,
    infer_dlc_project_from_video_path,
    resolve_project_path_from_image_layer,
)
from ...core.video_sessions import role_of
from ...events import ImageLayerAdopted, SessionConflict, VideoContextChanged, VideoLayerAvailability

if TYPE_CHECKING:
    from .manager import LayerLifecycleManager

logger = logging.getLogger(__name__)


class SessionImage:
    """The session's image layer and its context."""

    def __init__(self, manager: LayerLifecycleManager) -> None:
        self._manager = manager
        self.layer_id: int | None = None
        self.meta = ImageMetadata()
        self.project_path: str | None = None

    def removed(self, layer: Image) -> None:
        """An image layer left the viewer: the session's own takes its context with it."""
        if self.layer_id != id(layer):
            logger.debug("Removed non-session image layer=%r; the session keeps its context.", layer.name)
            return
        self.layer_id = None
        self.meta = ImageMetadata()
        self.project_path = None
        if not frame_paths(layer):
            self._manager.bus.publish(VideoLayerAvailability(available=False))

    def is_session_image(self, layer: Image) -> bool:
        payload = session_info(layer)
        if not payload:
            return False

        role = payload.get("session_role", None)
        ctx = payload.get("project_context", None)

        return role in {"image", "video"} and isinstance(ctx, dict) and bool(ctx)

    def layer(self) -> Image | None:
        if self.layer_id is None:
            return None

        for layer in self._manager.viewer.layers:
            if id(layer) == self.layer_id and isinstance(layer, Image):
                return layer

        return None

    def can_accept(self, layer: Image) -> tuple[bool, str | None]:
        active = self.layer()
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

    def _reject(self, layer: Image, reason: str) -> None:
        """Reject a conflicting DLC session image safely.

        Do not remove synchronously inside the insert callback:
        napari may still be finalizing list insertion / selection.
        """

        mine, open_ = role_of(layer), role_of(self.layer())
        if mine is not None and open_ is not None and mine[0] == open_[0]:
            # the same workspace video opened again: the video sessions take its layers out and say so
            logger.debug("Same video opened again; its image layer %r is taken out", layer.name)
        else:
            self._manager.viewer.status = reason
            self._manager.bus.publish(SessionConflict(reason=reason))

        def _remove_later(ly=layer):
            try:
                if ly in self._manager.viewer.layers:
                    self._manager.viewer.layers.remove(ly)
            except Exception:
                logger.debug(
                    "Failed to remove conflicting DLC image layer %r",
                    getattr(ly, "name", ly),
                    exc_info=True,
                )

        self._manager._single_shot_owned(0, _remove_later)

    def accept(self, layer: Image, index: int | None) -> bool:
        if not self.is_session_image(layer):
            logger.debug(
                "Ignoring non-DLC image layer during lifecycle setup: %r",
                getattr(layer, "name", layer),
            )
            return False

        ok, reason = self.can_accept(layer)
        if not ok:
            self._reject(
                layer,
                reason or "Conflicting DLC project/video layer",
            )
            return False

        self._setup(layer, index, reorder=True)
        return True

    def _setup(self, layer: Image, index: int | None = None, *, reorder: bool = True) -> None:
        """Lifecycle-owned setup for an inserted/adopted Image layer."""
        if not frame_paths(layer):
            try:
                if is_video(layer.name):
                    self._manager.bus.publish(VideoLayerAvailability(available=True))
            except (AttributeError, TypeError):
                pass

        self.layer_id = id(layer)
        context_changed = self._update_from(layer)

        if not self.project_path:
            self._cache_project_path(layer)
            if self.project_path is not None:
                set_project(layer, self.project_path, keep_existing=True)

        if context_changed:
            self.sync_points_layers()

        self._manager.bus.publish(VideoContextChanged())

        logger.debug(
            "Setup image layer=%r index=%s reorder=%s paths_count=%s root=%r context_changed=%s",
            getattr(layer, "name", layer),
            index,
            reorder,
            len(frame_paths(layer)),
            root_of(layer),
            context_changed,
        )

        # the widget keeps session images at the bottom; it moves only layers with a known position
        self._manager.bus.publish(ImageLayerAdopted(layer=layer, index=index if reorder else None))

    def _update_from(self, layer: Image) -> bool:
        """Update lifecycle-owned image metadata from an Image layer.

        Returns
        -------
        bool
            True if the authoritative image context changed, else False.
        """
        paths = frame_paths(layer)
        try:
            shape = layer.level_shapes[0]
        except (AttributeError, IndexError):
            shape = None

        root = infer_image_root(
            explicit_root=root_of(layer),
            paths=paths,
            source_path=layer_source_path(layer),
        )

        incoming = ImageMetadata(
            paths=list(paths) if paths else None,
            root=str(root) if root else None,
            shape=tuple(shape) if shape is not None else None,
            name=getattr(layer, "name", None),
        )

        base = self.meta
        merged = base.model_copy(deep=True)
        for field, value in incoming.model_dump().items():
            if getattr(merged, field) in (None, "", []) and value not in (None, "", []):
                setattr(merged, field, value)

        changed = merged != self.meta
        self.meta = merged
        return changed

    def _cache_project_path(self, layer: Image) -> None:
        """Best-effort lifecycle-owned cache of project path from an image/video layer."""
        project_path = resolve_project_path_from_image_layer(layer)
        if project_path is None:
            return

        self.project_path = project_path
        set_project(layer, self.project_path, keep_existing=True)
        self._manager.bus.publish(VideoContextChanged())

    def sync_points_layers(self) -> None:
        """Sync managed/all points metadata from lifecycle-owned image context."""
        if self.meta is None:
            return

        for ly in list(self._manager.viewer.layers):
            if not isinstance(ly, Points):
                continue

            res = read_points_meta(ly, migrate_legacy=True, drop_controls=False, drop_header=False)
            if hasattr(res, "errors"):
                logger.warning(
                    "Points metadata validation failed during sync for layer=%r: %s",
                    getattr(ly, "name", ly),
                    res,
                )
                continue

            pts_model: PointsMetadata = res
            synced = sync_points_from_image(self.meta, pts_model)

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

    def frames_changed(self, layer: Image) -> None:
        """The session image layer lost or regained a frame: refresh the cached paths and shape."""
        if self.layer_id != id(layer):
            return
        paths = frame_paths(layer)
        try:
            shape = tuple(layer.level_shapes[0])
        except (AttributeError, IndexError):
            shape = self.meta.shape
        self.meta = self.meta.model_copy(update={"paths": list(paths) if paths else None, "shape": shape})

    def adopt_videos_now_in_a_project(self) -> bool:
        """Bring a video opened before its project was known into the session.

        A video opened with no config.yaml near it is a plain layer. When a keypoint
        layer arrives later (its config.yaml opened, say, or the file created since),
        the plugin's plain video layers are looked at again, and the first one that now
        has a project becomes the session video. Nothing happens while there is one.
        Returns whether a video joined.
        """
        if self.layer() is not None:
            return False
        for layer in list(self._manager.viewer.layers):
            if not isinstance(layer, Image) or self.is_session_image(layer):
                continue
            if session_info(layer) is None:
                continue  # not opened by the plugin's video reader
            path = getattr(getattr(layer, "source", None), "path", None)
            if not path or not is_video(str(path)):
                continue
            context = infer_dlc_project_from_video_path(path)
            if context is None:
                continue
            set_session_info(layer, dlc_layer_meta(session_role="video", project_context=context))
            if self.accept(layer, list(self._manager.viewer.layers).index(layer)):
                logger.info("Video %r joined the session of project %s", layer.name, context.project_root)
                return True
        return False
