"""One :class:`ViewerContext` per napari viewer: the plugin's state that belongs to that viewer.

The viewer's edit history, its open workspace videos (with each video's save baseline),
its layer lifecycle manager and its held-key repeat timers live on the context, made by
the modules that own them on first use (``core/edit_history.py``,
``core/video_sessions.py``, ``core/layer_lifecycle/spawn.py``, ``config/keybinds.py``).
:func:`viewer_context` is the one registry of per-viewer state above the adapters: the
event bus stays with the events layer below (``events.event_bus``; the context hands it
out), and napari_compat marks the windows whose controls hand keys back to the canvas.

What is not per viewer stays where it is, on purpose:

* per layer, kept beside the layer in weak tables (its keypoint store and colouring, its
  edit tracking, its unsure markers, which layers keep their sizes and styles);
* per process: the clipboard (copying between windows is allowed), the annotator locks
  this process holds (released when it exits), the application bus and the keyboard
  preferences.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

from napari_deeplabcut.events import event_bus, unwrap

if TYPE_CHECKING:
    from napari_deeplabcut.core.edit_history import EditHistory
    from napari_deeplabcut.core.layer_lifecycle.manager import LayerLifecycleManager
    from napari_deeplabcut.core.video_sessions import VideoSessions

__all__ = ["ViewerContext", "viewer_context"]


class ViewerContext:
    """The plugin's state for one viewer (each part made by its owner on first use)."""

    def __init__(self, viewer) -> None:
        self._viewer = weakref.ref(viewer)
        self.history: EditHistory | None = None
        self.sessions: VideoSessions | None = None
        self.manager: LayerLifecycleManager | None = None
        #: held-key repeat timers of the frame keys, by key (config/keybinds.py)
        self.frame_repeat: dict[str, Any] = {}

    @property
    def viewer(self):
        return self._viewer()

    @property
    def bus(self):
        return event_bus(self._viewer())


_contexts: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def viewer_context(viewer, *, create: bool = True) -> ViewerContext | None:
    """The viewer's context (made on first use, unless ``create=False``)."""
    if viewer is None:
        return None
    viewer = unwrap(viewer)
    try:
        found = _contexts.get(viewer)
    except TypeError:  # not weak-referenceable (a test's stand-in)
        return None
    if found is None and create:
        found = _contexts[viewer] = ViewerContext(viewer)
    return found
