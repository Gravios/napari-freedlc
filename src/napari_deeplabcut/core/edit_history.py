"""Undo and redo for keypoint layers (Ctrl+Z, Ctrl+Shift+Z).

Each keypoint layer has an :class:`EditHistory`: a stack of the layer's earlier
states -- its points (``data``) and their features (bodypart, individual,
likelihood, ...) -- one per edit. An edit is whatever changes the layer between two
turns of the Qt event loop: adding a keypoint sets the data and then the features,
and both are one step. A drag is one step however long it lasts
(:meth:`EditHistory.transaction`). Selecting points is not an edit.

Undoing restores the earlier state through the layer's ``data`` and ``features``,
so the rest of the plugin hears of it as of any edit (unsaved status, keypoint
progress, ...), and goes to the frame the edit was made on. Redoing does the
reverse. A new edit after undoing drops the steps that could be redone.

The states are whole copies: simple, and cheap for labeled frames. The history
keeps at most :data:`MAX_STEPS` steps and about :data:`MAX_BYTES` of copies, and
forgets the oldest first.
"""

from __future__ import annotations

import logging
import weakref
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd
from napari.layers import Points
from qtpy.QtCore import QTimer

from napari_deeplabcut.events import event_bus

logger = logging.getLogger(__name__)

__all__ = ["EditHistory", "MAX_BYTES", "MAX_STEPS", "history_of", "install_edit_history"]

MAX_STEPS = 200
MAX_BYTES = 512 * 1024**2

_histories: weakref.WeakKeyDictionary[Points, EditHistory] = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class _State:
    data: np.ndarray
    features: pd.DataFrame

    @classmethod
    def of(cls, layer: Points) -> _State:
        return cls(np.array(layer.data, copy=True), layer.features.copy())

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes + self.features.memory_usage(index=False, deep=False).sum())

    def same_as(self, other: _State) -> bool:
        return (
            self.data.shape == other.data.shape
            and np.array_equal(self.data, other.data, equal_nan=True)
            and self.features.equals(other.features)
        )


@dataclass(frozen=True)
class _Step:
    state: _State  # the layer's state on the other side of the step
    frame: int | None  # the frame the edit was made on


def history_of(layer) -> EditHistory | None:
    """The edit history of a keypoint layer, if it has one."""
    try:
        return _histories.get(layer)
    except TypeError:  # not weak-referenceable
        return None


def install_edit_history(layer: Points, *, viewer=None) -> EditHistory:
    """Give ``layer`` an edit history (once); its present state is where undoing stops."""
    history = _histories.get(layer)
    if history is None:
        history = _histories[layer] = EditHistory(layer, viewer=viewer)
    return history


class EditHistory:
    """The undo and redo stacks of one keypoint layer."""

    def __init__(self, layer: Points, *, viewer=None):
        self._layer = weakref.ref(layer)
        self._viewer = weakref.ref(viewer) if viewer is not None else (lambda: None)
        self._undo: list[_Step] = []
        self._redo: list[_Step] = []
        self._baseline = _State.of(layer)  # the state after the last edit
        self._open = False  # an edit is under way
        self._depth = 0  # open transactions
        self._close_scheduled = False
        self._restoring = False
        if viewer is not None:
            event_bus(viewer).subscribe_layer(layer, ("data", "properties"), self._on_change, owner=layer)
        else:  # without a viewer (tests, scripts): napari's own events
            layer.events.data.connect(self._on_change)
            layer.events.features.connect(self._on_change)

    # ------------------------------------------------------------------ queries
    @property
    def can_undo(self) -> bool:
        return bool(self._undo)  # an edit under way is already on the stack

    @property
    def can_redo(self) -> bool:
        return bool(self._redo) and not self._open

    @property
    def undo_count(self) -> int:
        return len(self._undo)

    @property
    def redo_count(self) -> int:
        return len(self._redo)

    # ------------------------------------------------------------------ recording
    @contextmanager
    def transaction(self):
        """Make everything done inside one step (a drag, say), however many event-loop turns it takes."""
        self._depth += 1
        try:
            yield self
        finally:
            self._depth -= 1
            if self._depth == 0 and self._open:
                self._close()

    def _on_change(self, event=None) -> None:
        if self._restoring or self._layer() is None:
            return
        if not self._open:
            self._open_step()
        if self._depth == 0 and not self._close_scheduled:
            self._close_scheduled = True
            QTimer.singleShot(0, self._scheduled_close)

    def _open_step(self) -> None:
        self._open = True
        self._undo.append(_Step(self._baseline, self._current_frame()))
        self._trim()

    def _scheduled_close(self) -> None:
        self._close_scheduled = False
        if self._open and self._depth == 0:
            self._close()

    def _close(self) -> None:
        layer = self._layer()
        self._open = False
        if layer is None:
            return
        state = _State.of(layer)
        if state.same_as(self._baseline):  # nothing changed after all
            self._undo.pop()
            return
        self._baseline = state
        self._redo.clear()

    def _trim(self) -> None:
        while len(self._undo) > MAX_STEPS:
            self._undo.pop(0)
        total = sum(step.state.nbytes for step in self._undo)
        while len(self._undo) > 1 and total > MAX_BYTES:
            total -= self._undo.pop(0).state.nbytes

    # ------------------------------------------------------------------ undo / redo
    def undo(self) -> bool:
        """Go back one step; False when there is nothing to undo."""
        if self._open and self._depth == 0:
            self._close()  # an edit made in this event-loop turn is undone at once
        if self._depth or not self._undo:
            return False
        step = self._undo.pop()
        self._redo.append(_Step(self._baseline, step.frame))
        self._restore(step)
        return True

    def redo(self) -> bool:
        """Go forward one step; False when there is nothing to redo."""
        if self._open or self._depth or not self._redo:
            return False
        step = self._redo.pop()
        self._undo.append(_Step(self._baseline, step.frame))
        self._restore(step)
        return True

    def _restore(self, step: _Step) -> None:
        layer = self._layer()
        if layer is None:
            return
        self._restoring = True
        try:
            layer.selected_data = set()
            layer.data = step.state.data.copy()
            # after the data: napari resets the features when the data is set
            layer.features = step.state.features.copy()
            layer.refresh_colors(update_color_mapping=False)
        finally:
            self._restoring = False
        self._baseline = _State.of(layer)
        self._go_to(step.frame)

    # ------------------------------------------------------------------ frames
    def _current_frame(self) -> int | None:
        viewer = self._viewer()
        if viewer is None:
            return None
        step = viewer.dims.current_step
        return int(step[0]) if len(step) else None

    def _go_to(self, frame: int | None) -> None:
        viewer = self._viewer()
        if viewer is None or frame is None or frame == self._current_frame():
            return
        try:
            viewer.dims.set_current_step(0, frame)
        except Exception:
            logger.debug("Could not go to frame %s after undo/redo", frame, exc_info=True)
