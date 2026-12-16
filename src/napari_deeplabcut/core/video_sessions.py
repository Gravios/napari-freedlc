"""One owner per open workspace video: its image, labels and proposals layers.

A FreeDLC workspace video opens as an image layer of its extracted frames, a labels
layer (``labels.parquet``) and, when it has proposals, a proposals layer
(``proposals.parquet``). A :class:`VideoSession` holds those layers of one video; the
viewer's :class:`VideoSessions` makes and keeps them, from napari's own layer events:

* a layer of a video is registered in that video's session when it is inserted, and
  forgotten when it is removed (by the user, Reload video frames, anything);
* while a session holds layers, the video's folder holds FreeDLC's annotator lock
  (``.napari.lock``, :class:`~.workspace_contract.AnnotatorLock`), so FreeDLC's commands
  that would rewrite the labels refuse meanwhile; it goes when the last layer does, or
  when napari exits;
* opening a video that is already open does not add a second set of its layers: the
  ones added again are taken out on the next turn of the event loop, and the status
  bar says how to read the video again (File > Reload video frames);
* a points layer of a video follows the frames of *that video's* image layer -- by
  frame name, whichever video was opened last -- when it is inserted, when the image
  is, and when it is asked for by :meth:`VideoSession.layer` (``aligned=True``). Its
  ``paths`` metadata then equals the image's, and marker *n*'s frame is the image's
  slice *n*.

A session also keeps its labels layer's :class:`~.workspace_annotations.SaveBaseline`, read
when the layer registers: a save merges against what *this* viewer shows, so two
viewers with the same video do not share it.

Everything that needs "the labels layer of this video" asks the session
(:func:`napari_deeplabcut.core.workspace_layers.points_layer_of` does), instead of
taking the first matching layer in the layer list.
"""

from __future__ import annotations

import atexit
import logging
import weakref
from pathlib import Path

import numpy as np
from napari.layers import Image, Points

from napari_deeplabcut.core.edit_history import not_an_edit
from napari_deeplabcut.core.layer_record import LayerRole, frame_names, frame_paths, record_of, set_frame_paths
from napari_deeplabcut.core.layer_versioning import mark_layer_presentation_changed
from napari_deeplabcut.core.layers import per_point_styles, set_markers
from napari_deeplabcut.core.viewer_context import viewer_context
from napari_deeplabcut.core.workspace_annotations import (
    LABELS_FILE,
    PROPOSALS_FILE,
    SaveBaseline,
    WorkspaceAnnotation,
)
from napari_deeplabcut.core.workspace_contract import AnnotatorLock
from napari_deeplabcut.events import unwrap
from napari_deeplabcut.utils.qt_timers import later

logger = logging.getLogger(__name__)

__all__ = ["IMAGE", "VideoSession", "VideoSessions", "install_video_sessions", "save_baseline", "video_sessions"]

IMAGE = "image"
ROLES = (IMAGE, LABELS_FILE, PROPOSALS_FILE)
_ROLE_NAMES = {IMAGE: "frames", LABELS_FILE: "labels", PROPOSALS_FILE: "proposals"}

#: the annotator locks this process holds: released when it exits, whatever closed the videos
_held_locks: set = set()


def _release_all() -> None:
    for lock in list(_held_locks):
        lock.release()
    _held_locks.clear()


atexit.register(_release_all)


def _warn_other_annotator(viewer, annotation: WorkspaceAnnotation, other: dict) -> None:
    """Say in the viewer that another napari had ``annotation``'s video open first."""
    message = (
        f"{annotation.video_id} is open in another napari too (pid {other.get('pid')} on {other.get('host')}): "
        "the one that saves last keeps its changes to a marker both changed"
    )
    viewer.status = message
    try:
        from napari.utils.notifications import show_warning

        show_warning(message)
    except Exception:  # pragma: no cover - a notification is a courtesy
        logger.debug("Could not show the notification", exc_info=True)


def _key(annotation: WorkspaceAnnotation) -> tuple[str, str]:
    return str(Path(annotation.root).resolve()), str(annotation.video_id)


def _names(paths) -> list[str]:
    return [Path(str(p)).name for p in (paths or [])]


_SESSION_ROLES = {LayerRole.FRAMES: IMAGE, LayerRole.LABELS: LABELS_FILE, LayerRole.PROPOSALS: PROPOSALS_FILE}


def role_of(layer) -> tuple[WorkspaceAnnotation, str] | None:
    """``(video, role)`` of a layer of a workspace video: its frames, labels or proposals (core/layer_record.py)."""
    if not isinstance(layer, (Image, Points)):
        return None
    record = record_of(layer)
    role = _SESSION_ROLES.get(record.role)
    if role is None or (role == IMAGE) != isinstance(layer, Image):
        return None
    annotation = record.workspace_annotation()
    return (annotation, role) if annotation is not None else None


class VideoSession:
    """The open layers of one workspace video."""

    def __init__(self, viewer, annotation: WorkspaceAnnotation):

        self._viewer = weakref.ref(viewer)
        self.annotation = annotation
        self._layers: dict[str, weakref.ref] = {}
        #: tells FreeDLC the video is open (its commands that rewrite the labels refuse meanwhile)
        self.lock = AnnotatorLock(annotation.dir)
        self.other_annotator = None  # another napari's lock, when it had the video open first
        #: what this viewer's labels layer holds of labels.parquet: what its saves merge against
        self.baseline: SaveBaseline | None = None

    def __repr__(self) -> str:
        held = {role: getattr(self._live(role), "name", None) for role in ROLES}
        return f"VideoSession({self.annotation.video_id!r}, {held})"

    def _live(self, role: str):
        ref = self._layers.get(role)
        layer = ref() if ref is not None else None
        viewer = self._viewer()
        if layer is None or viewer is None or layer not in viewer.layers:
            self._layers.pop(role, None)
            return None
        return layer

    @property
    def image(self) -> Image | None:
        """The video's image layer (its extracted frames), when open."""
        return self._live(IMAGE)

    def layer(self, file_name: str, *, aligned: bool = False) -> Points | None:
        """The video's labels or proposals layer, when open; ``aligned``: on the image's frames first."""
        layer = self._live(file_name)
        if layer is not None and aligned:
            self.align(layer)
        return layer

    def layers(self) -> list:
        return [layer for role in ROLES if (layer := self._live(role)) is not None]

    def hold(self, role: str, layer) -> None:
        """Make ``layer`` the session's layer of ``role``."""
        self._layers[role] = weakref.ref(layer)

    def release(self, layer) -> None:
        """Let go of ``layer`` (and of layers napari has already dropped)."""
        for role, ref in list(self._layers.items()):
            if ref() is layer or ref() is None:
                self._layers.pop(role, None)

    @property
    def empty(self) -> bool:
        return not self.layers()

    def frames(self) -> list[str]:
        """The video's frame names in the order shown: the image layer's, else the folder's."""
        image = self.image
        if image is not None:
            return frame_names(image)
        return [p.name for p in self.annotation.frames()]

    def align(self, layer: Points) -> bool:
        """Put ``layer``'s markers on the image's frames, by frame name; False when it cannot.

        Not an edit: undo does not go back past it. A layer whose markers are on a frame
        the image does not show is left as it is (and logged).
        """

        image = self.image
        if image is None:
            return False
        image_paths = frame_paths(image)
        shown = _names(image_paths)
        own = frame_names(layer)
        if not shown or own == shown:
            return bool(shown)
        position = {name: i for i, name in enumerate(shown)}
        data = np.array(layer.data, dtype=float, copy=True)
        if len(data):
            frames = data[:, 0].astype(int)
            try:
                names = [own[f] for f in frames]
                data[:, 0] = [position[name] for name in names]
            except (IndexError, KeyError) as err:
                logger.warning(
                    "%s: markers on frame %s, which the image layer %r does not show; left on their own frames",
                    layer.name,
                    err,
                    image.name,
                )
                return False
        with not_an_edit(layer):
            set_frame_paths(layer, image_paths)
            if len(data):
                set_markers(layer, data, layer.features.copy(), per_point_styles(layer))
        mark_layer_presentation_changed(layer)
        logger.info("%s: put on the frames of %r (%d frames)", layer.name, image.name, len(shown))
        return True

    def align_all(self) -> None:
        for role in (LABELS_FILE, PROPOSALS_FILE):
            layer = self._live(role)
            if layer is not None:
                self.align(layer)


class VideoSessions:
    """The viewer's open workspace videos (:class:`VideoSession`), kept from napari's layer events."""

    def __init__(self, viewer):
        self._viewer = weakref.ref(viewer)
        self._sessions: dict[tuple[str, str], VideoSession] = {}
        self._pending: list[weakref.ref] = []  # layers to align or take out on the next event-loop turn
        self._scheduled = False
        viewer.layers.events.inserted.connect(self._on_inserted)
        viewer.layers.events.removed.connect(self._on_removed)
        for layer in list(viewer.layers):
            self._register(layer)

    def session(self, annotation: WorkspaceAnnotation, *, create: bool = False) -> VideoSession | None:
        key = _key(annotation)
        found = self._sessions.get(key)
        viewer = self._viewer()
        if found is None and create and viewer is not None:
            found = self._sessions[key] = VideoSession(viewer, annotation)
            found.other_annotator = found.lock.acquire()
            _held_locks.add(found.lock)
            if found.other_annotator is not None:
                _warn_other_annotator(viewer, annotation, found.other_annotator)
        return found

    def session_of(self, layer) -> VideoSession | None:
        found = role_of(layer)
        if found is None:
            return None
        session = self.session(found[0])
        return session if session is not None and layer in session.layers() else None

    def sessions(self) -> list[VideoSession]:
        return [s for s in self._sessions.values() if not s.empty]

    # ---------------------------------------------------------------- events
    def _register(self, layer) -> str:
        """Register ``layer`` in its video's session: "new", "duplicate" or "" (no video's layer)."""
        found = role_of(layer)
        if found is None:
            return ""
        annotation, role = found
        session = self.session(annotation, create=True)
        held = session.layer(role)
        if held is not None and held is not layer:
            return "duplicate"
        session.hold(role, layer)
        if role == LABELS_FILE:  # a labels layer just read shows the file: its saves merge against that
            session.baseline = SaveBaseline.read(annotation)
        return "new"

    def _on_inserted(self, event) -> None:
        layer = event.value
        state = self._register(layer)
        if state:
            self._pending.append(weakref.ref(layer))
            self._schedule()

    def _on_removed(self, event) -> None:
        layer = event.value
        for key, session in list(self._sessions.items()):
            session.release(layer)
            if session.empty:
                self._sessions.pop(key, None)
                session.lock.release()
                _held_locks.discard(session.lock)

    def _schedule(self) -> None:
        if self._scheduled:
            return
        self._scheduled = True
        later(0, self._settle)

    def _settle(self) -> None:
        """After napari (and the plugin's setup) handled the insertions: take out duplicates, align."""
        self._scheduled = False
        viewer = self._viewer()
        pending, self._pending = self._pending, []
        if viewer is None:
            return
        duplicates, touched = [], set()
        for ref in pending:
            layer = ref()
            if layer is None or layer not in viewer.layers:
                continue
            found = role_of(layer)
            session = self.session(found[0]) if found else None
            if session is None:
                continue
            if session.layer(found[1]) is not layer:
                duplicates.append((session, found[1], layer))
            else:
                touched.add(id(session))
        for session, _role, layer in duplicates:
            logger.info("%s is already open: %r taken out", session.annotation.video_id, layer.name)
            if layer in viewer.layers:  # the image may be gone already (one video image per window)
                viewer.layers.remove(layer)
        if duplicates:
            labels = duplicates[-1][0].layer(LABELS_FILE)
            if labels is not None:
                viewer.layers.selection.active = labels  # the video's own labels, as after opening it
            videos = sorted({s.annotation.video_id for s, _, _ in duplicates})
            viewer.status = (
                f"{', '.join(videos)}: already open, so its layers were not added again. To read it from "
                "disk again, use File > Reload video frames, or close its layers first."
            )
        for session in self.sessions():
            if id(session) in touched:
                session.align_all()


def install_video_sessions(viewer) -> VideoSessions:
    """The viewer's :class:`VideoSessions`, made on the first call."""

    context = viewer_context(unwrap(viewer))
    if context.sessions is None:
        context.sessions = VideoSessions(context.viewer)
    return context.sessions


def save_baseline(viewer, annotation: WorkspaceAnnotation) -> SaveBaseline | None:
    """The baseline the viewer's labels layer of ``annotation`` saves against (None when it has none open)."""
    sessions = video_sessions(viewer)
    session = sessions.session(annotation) if sessions is not None else None
    return session.baseline if session is not None else None


def video_sessions(viewer) -> VideoSessions | None:
    """The viewer's :class:`VideoSessions`, when installed (the Keypoint controls install it)."""

    context = viewer_context(viewer, create=False)
    return context.sessions if context is not None else None
