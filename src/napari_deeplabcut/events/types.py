"""The events of the plugin: what happened, as plain frozen dataclasses.

Three families:

- **Viewer facts**, published by :class:`~napari_deeplabcut.events.adapter.NapariEventAdapter`,
  the one place that listens to napari's own emitters: frame and frame range, theme,
  active layer, layers inserted, removed or reordered, and changes of the layers it
  watches.
- **Session facts**, published by the layer lifecycle manager: a keypoint layer was
  set up, merged or removed, an image layer was adopted, the video context changed.
- **Application facts**, which belong to no viewer and go on the process-wide
  :func:`~napari_deeplabcut.events.bus.app_bus`: the keyboard shortcuts changed.

Events state facts, not requests: the manager publishes ``ImageLayerAdopted``, and
the widget that keeps image layers at the bottom decides to move it. A new consumer
subscribes to the facts it cares about; the publisher does not change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "Event",
    "FrameChanged",
    "FrameRangeChanged",
    "ThemeChanged",
    "ActiveLayerChanged",
    "LayerInserted",
    "LayerRemoved",
    "LayersReordered",
    "LayerEdited",
    "VideoContextChanged",
    "LabelProgressChanged",
    "VideoLayerAvailability",
    "ImageLayerAdopted",
    "KeypointLayerAdded",
    "KeypointLayersMerged",
    "KeypointLayerRemoved",
    "TracksLayerRemoved",
    "ExistingLayersAdopted",
    "LayerInsertHandled",
    "LayerRemoveHandled",
    "SessionConflict",
    "KeybindingsChanged",
]


@dataclass(frozen=True)
class Event:
    """Base class: subscribing to ``Event`` receives everything."""


# --------------------------------------------------------------------------- viewer facts
@dataclass(frozen=True)
class FrameChanged(Event):
    """The viewer moved to another frame (or any other dims step changed)."""

    step: tuple[int, ...]

    @property
    def frame(self) -> int:
        return int(self.step[0]) if self.step else 0


@dataclass(frozen=True)
class FrameRangeChanged(Event):
    """The viewer's dims range changed (a video or layer of another length came or went).

    ``ranges`` holds ``(start, stop, step)`` per axis; axis 0 is the frame axis.
    """

    ranges: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class ThemeChanged(Event):
    """The viewer switched to another napari theme ("dark", "light", ...)."""

    theme: str


@dataclass(frozen=True)
class ActiveLayerChanged(Event):
    layer: Any  # the newly active layer, or None


@dataclass(frozen=True)
class LayerInserted(Event):
    layer: Any
    index: int | None = None

    @property
    def value(self) -> Any:  # napari's name, for handlers written against napari events
        return self.layer


@dataclass(frozen=True)
class LayerRemoved(Event):
    layer: Any
    index: int | None = None

    @property
    def value(self) -> Any:
        return self.layer


@dataclass(frozen=True)
class LayersReordered(Event):
    pass


@dataclass(frozen=True)
class LayerEdited(Event):
    """A watched layer changed; ``kind`` says what.

    The kinds are those of :data:`~napari_deeplabcut.events.adapter.LAYER_KINDS`:
    "data", "properties" and "size" are watched by default, and "selection" (the
    selected points), "current_properties", "visible", "shown" and "mode" on request.

    napari announces data edits in pairs ("adding" then "added", and "changing" on
    every step of a drag); ``finished`` is False for the first half, so a handler that
    recomputes something can skip it and wait for the edit to settle.
    """

    layer: Any
    kind: str
    action: str | None = None

    @property
    def finished(self) -> bool:
        return self.action is None or not self.action.endswith("ing")


# -------------------------------------------------------------------------- session facts
@dataclass(frozen=True)
class VideoContextChanged(Event):
    """What the video panel shows may have changed (layers, frame source, project)."""


@dataclass(frozen=True)
class LabelProgressChanged(Event):
    """Labels were added, merged or removed in a way that changes the progress shown."""


@dataclass(frozen=True)
class VideoLayerAvailability(Event):
    """A video layer became available (True) or the last one went away (False)."""

    available: bool


@dataclass(frozen=True)
class ImageLayerAdopted(Event):
    """An image layer of the labeling session was accepted (frames or a video).

    ``index`` is where it was inserted, or None when that is unknown (or the manager
    was asked not to reorder): a subscriber that rearranges layers should leave it be.
    """

    layer: Any
    index: int | None = None


@dataclass(frozen=True)
class KeypointLayerAdded(Event):
    """A keypoint (Points) layer was registered; ``request`` is its PointsLayerSetupRequest."""

    request: Any

    @property
    def layer(self) -> Any:
        return self.request.layer


@dataclass(frozen=True)
class KeypointLayersMerged(Event):
    """A config placeholder was merged into these existing keypoint layers."""

    layers: tuple[Any, ...]


@dataclass(frozen=True)
class KeypointLayerRemoved(Event):
    layer: Any
    remaining: int  # managed keypoint layers left


@dataclass(frozen=True)
class TracksLayerRemoved(Event):
    layer: Any


@dataclass(frozen=True)
class ExistingLayersAdopted(Event):
    """Layers already in the viewer when the plugin opened were taken over."""


@dataclass(frozen=True)
class LayerInsertHandled(Event):
    """The manager finished setting up an inserted layer."""

    layer: Any


@dataclass(frozen=True)
class LayerRemoveHandled(Event):
    """The manager finished tearing down a removed layer."""

    layer: Any


@dataclass(frozen=True)
class SessionConflict(Event):
    """A dataset from another project was opened on top of the current one, and refused."""

    reason: str


# ---------------------------------------------------------------------- application facts
@dataclass(frozen=True)
class KeybindingsChanged(Event):
    """The keyboard shortcuts were rebound (published on :func:`~napari_deeplabcut.events.bus.app_bus`)."""
