"""Undo and redo for keypoint layers (Ctrl+Z, Ctrl+Shift+Z).

A viewer has one :class:`EditHistory` for all its keypoint layers: a stack of steps,
newest last. Most steps hold the earlier states -- points (``data``) and their
features (bodypart, individual, likelihood, ...) -- of the layers an edit changed.
An edit is whatever changes the keypoint layers between two turns of the Qt event
loop: adding a keypoint sets the data and then the features, and both are one step.
A drag is one step however long it lasts (:meth:`EditHistory.transaction`).
Selecting points is not an edit.

Other steps are :class:`Action` objects that undo and redo themselves -- removing a
frame from a video's annotation set (:mod:`napari_deeplabcut.ui.frame_removal`),
which changes files and the image layer as well as the keypoint layers. Because
there is one stack, steps are always undone in the reverse order they were made,
whichever layer is active, so every step finds the layers as it left them.

Undoing restores the earlier state through the layers' ``data`` and ``features``,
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
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd
from napari.layers import Points
from qtpy.QtCore import QTimer

from napari_deeplabcut.events import event_bus

logger = logging.getLogger(__name__)

__all__ = [
    "Action",
    "EditHistory",
    "MAX_BYTES",
    "MAX_STEPS",
    "history_of",
    "install_edit_history",
    "not_an_edit",
    "step_history",
    "viewer_history",
]

MAX_STEPS = 200
MAX_BYTES = 512 * 1024**2

_by_viewer: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_by_layer: weakref.WeakKeyDictionary[Points, EditHistory] = weakref.WeakKeyDictionary()


class Action(Protocol):
    """A step that undoes and redoes itself (for edits beyond a keypoint layer's points)."""

    #: bytes the action holds, counted against :data:`MAX_BYTES`
    nbytes: int

    def undo(self) -> None: ...

    def redo(self) -> None: ...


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


@dataclass
class _Step:
    frame: int | None  # the frame the edit was made on
    states: dict[weakref.ref, _State] = field(default_factory=dict)  # layer -> its state on the other side
    action: Action | None = None

    @property
    def nbytes(self) -> int:
        held = sum(state.nbytes for state in self.states.values())
        return held + (int(getattr(self.action, "nbytes", 0)) if self.action is not None else 0)

    def is_live(self) -> bool:
        return self.action is not None or any(ref() is not None for ref in self.states)


def history_of(layer) -> EditHistory | None:
    """The edit history a keypoint layer's edits go to, if it has one."""
    try:
        return _by_layer.get(layer)
    except TypeError:  # not weak-referenceable
        return None


def viewer_history(viewer) -> EditHistory | None:
    """The edit history of ``viewer``'s keypoint layers, once one of them has been opened."""
    try:
        return _by_viewer.get(viewer)
    except TypeError:  # not weak-referenceable
        return None


def step_history(history: EditHistory | None, *, redo: bool, viewer=None) -> bool:
    """Undo (or redo) one step of ``history`` and say so in ``viewer``'s status bar."""
    word = "Redo" if redo else "Undo"
    done = history is not None and (history.redo() if redo else history.undo())
    if viewer is not None:
        left = (history.redo_count if redo else history.undo_count) if history is not None else 0
        viewer.status = f"{word}: {left} more" if done else f"Nothing to {word.lower()}"
    return done


@contextmanager
def not_an_edit(layer):
    """Changes to ``layer`` made inside are not edits (the plugin remapping its frames, say).

    The history takes the result as the layer's starting point, so undoing never goes
    back past it.
    """
    history = history_of(layer)
    if history is None:
        yield
        return
    with history.paused():
        yield


def install_edit_history(layer: Points, *, viewer) -> EditHistory:
    """Record ``layer``'s edits in ``viewer``'s history; its present state is where undoing stops."""
    history = _by_viewer.get(viewer)
    if history is None:
        history = _by_viewer[viewer] = EditHistory(viewer)
    history.track(layer)
    return history


class EditHistory:
    """The undo and redo stacks of one viewer's keypoint layers."""

    def __init__(self, viewer):
        self._viewer = weakref.ref(viewer)
        self._undo: list[_Step] = []
        self._redo: list[_Step] = []
        self._baselines: weakref.WeakKeyDictionary[Points, _State] = weakref.WeakKeyDictionary()
        self._open: _Step | None = None  # the edit under way
        self._depth = 0  # open transactions
        self._close_scheduled = False
        self._paused = 0
        self._forgetting = False  # listening for closed layers

    def track(self, layer: Points) -> None:
        """Record ``layer``'s edits from now on."""
        if layer in self._baselines:
            return
        self._baselines[layer] = _State.of(layer)
        _by_layer[layer] = self
        event_bus(self._viewer()).subscribe_layer(
            layer, ("data", "properties"), lambda event: self._on_change(event.layer), owner=layer
        )
        if not self._forgetting:
            from napari_deeplabcut.events import LayerRemoved

            event_bus(self._viewer()).subscribe(LayerRemoved, lambda event: self.forget(event.layer), owner=self)
            self._forgetting = True

    def forget(self, layer) -> None:
        """Drop what the history holds of a closed layer: its states, and steps left empty.

        Steps of other layers, and actions (a frame deletion puts files back even when
        its layers are gone), stay.
        """
        from napari_deeplabcut.events import unwrap

        layer = unwrap(layer)
        if layer not in self._baselines:
            return
        del self._baselines[layer]
        for stack in (self._undo, self._redo):
            for step in list(stack):
                for ref in [ref for ref in step.states if ref() is layer]:
                    del step.states[ref]
                if step.action is None and not step.states and step is not self._open:
                    stack.remove(step)

    # ------------------------------------------------------------------ queries
    @property
    def undo_count(self) -> int:
        return len(self._undo)  # an edit under way is already on the stack

    @property
    def redo_count(self) -> int:
        return len(self._redo)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo) and self._open is None

    # ------------------------------------------------------------------ recording
    @contextmanager
    def transaction(self):
        """Make everything done inside one step (a drag, say), however many event-loop turns it takes."""
        self._depth += 1
        try:
            yield self
        finally:
            self._depth -= 1
            if self._depth == 0 and self._open is not None:
                self._close()

    @contextmanager
    def paused(self):
        """Do not record what is done inside (an :class:`Action` changing the layers itself)."""
        self._finish_open_edit()  # an edit made just before is a step of its own
        self._paused += 1
        try:
            yield self
        finally:
            self._paused -= 1
            if not self._paused:
                self._rebase()

    def record(self, action: Action, *, frame: int | None = None) -> None:
        """Add an :class:`Action` just carried out (under :meth:`paused`) as a step.

        ``frame`` is the frame to go to when it is undone or redone (default: the one shown).
        """
        self._finish_open_edit()
        self._undo.append(_Step(self._current_frame() if frame is None else frame, action=action))
        self._redo.clear()
        self._trim()

    def _on_change(self, layer: Points) -> None:
        if self._paused or layer not in self._baselines:
            return
        if self._open is None:
            self._open = _Step(self._current_frame())
            self._undo.append(self._open)
        ref = weakref.ref(layer)
        if ref not in self._open.states:
            self._open.states[ref] = self._baselines[layer]
        if self._depth == 0 and not self._close_scheduled:
            self._close_scheduled = True
            QTimer.singleShot(0, self._scheduled_close)

    def _scheduled_close(self) -> None:
        self._close_scheduled = False
        if self._open is not None and self._depth == 0:
            self._close()

    def _close(self) -> None:
        step, self._open = self._open, None
        for ref in list(step.states):
            layer = ref()
            if layer is None:
                del step.states[ref]
                continue
            state = _State.of(layer)
            if state.same_as(self._baselines[layer]):  # changed and changed back
                del step.states[ref]
            else:
                self._baselines[layer] = state
        if not step.states:
            self._undo.remove(step)
            return
        self._redo.clear()
        self._trim()

    def _finish_open_edit(self) -> None:
        if self._open is not None and self._depth == 0:
            self._close()

    def _rebase(self) -> None:
        for layer in list(self._baselines):
            self._baselines[layer] = _State.of(layer)

    def _trim(self) -> None:
        while len(self._undo) > MAX_STEPS:
            self._undo.pop(0)
        total = sum(step.nbytes for step in self._undo)
        while len(self._undo) > 1 and total > MAX_BYTES:
            total -= self._undo.pop(0).nbytes

    # ------------------------------------------------------------------ undo / redo
    def undo(self) -> bool:
        """Go back one step; False when there is nothing to undo."""
        self._finish_open_edit()  # an edit made in this event-loop turn is undone at once
        return self._step(self._undo, self._redo, forward=False)

    def redo(self) -> bool:
        """Go forward one step; False when there is nothing to redo."""
        if self._open is not None:
            return False
        return self._step(self._redo, self._undo, forward=True)

    def _step(self, source: list[_Step], target: list[_Step], *, forward: bool) -> bool:
        if self._depth:
            return False
        while source and not source[-1].is_live():  # every layer it changed is gone
            source.pop()
        if not source:
            return False
        step = source.pop()
        with self.paused():
            if step.action is None:
                back = _Step(step.frame)
                for ref, state in step.states.items():
                    layer = ref()
                    if layer is not None:
                        back.states[ref] = self._baselines[layer]
                        _restore(layer, state)
                target.append(back)
            else:
                try:
                    if forward:
                        step.action.redo()
                    else:
                        step.action.undo()
                except Exception:
                    logger.exception("Could not %s %r", "redo" if forward else "undo", step.action)
                    source.append(step)
                    return False
                target.append(step)
        self._go_to(step.frame)
        return True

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


def _restore(layer: Points, state: _State) -> None:
    from napari_deeplabcut.core.layers import apply_bodypart_sizes, set_features

    layer.selected_data = set()
    layer.data = state.data.copy()
    # after the data: napari resizes the features (and sizes, colors) from the end
    set_features(layer, state.features.copy())
    layer.refresh_colors(update_color_mapping=False)
    apply_bodypart_sizes(layer)  # the sizes follow the rows' bodyparts again (no-op without any)
