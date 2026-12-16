"""Markers a model placed without being sure of them, drawn as rings until a person moves them.

**Label frame with fdlc** places a model's markers whose likelihood reaches P, which can
be set low for a model meeting new animals. Those below :data:`SURE_LIKELIHOOD` --
FreeDLC's own default cutoff, so only there because P was lowered -- are the ones to
check first: they are drawn with :data:`UNSURE_SYMBOL` instead of the layer's symbol.

A marker stays marked until it moves (dragged, or pasted over) or goes (deleted, or its
placement undone); the mark is a matter of display only, never saved and never an edit.
Markers are known by frame, bodypart and individual, so other edits of the layer leave
the marks where they belong. Choosing a symbol in the layer controls applies it to every
marker and clears the marks.

The other markers are drawn with the layer's own symbol, kept here, not napari's current
symbol: selecting a ring sets the current symbol to "ring" (napari shows the selection's
symbol in the controls), and drawing with it turned unmarked markers, and markers added
next, into rings.
"""

from __future__ import annotations

import weakref

import numpy as np
from napari.layers import Points

from napari_deeplabcut.core.layers import keypoint_keys

__all__ = ["SURE_LIKELIHOOD", "UNSURE_SYMBOL", "clear_unsure", "mark_unsure", "unsure_keys"]

#: a model's marker at least this likely is not marked (FreeDLC's default pcutoff)
SURE_LIKELIHOOD = 0.6
UNSURE_SYMBOL = "ring"

#: layer -> {(frame, bodypart, individual): (y, x) where it was placed}
_unsure: weakref.WeakKeyDictionary[Points, dict] = weakref.WeakKeyDictionary()
#: layers whose current symbol this module is setting back (not a symbol chosen)
_restoring: weakref.WeakKeyDictionary[Points, bool] = weakref.WeakKeyDictionary()
#: layer -> the symbol its unmarked markers are drawn with (the layer's own)
_base: weakref.WeakKeyDictionary[Points, str] = weakref.WeakKeyDictionary()


def _base_symbol(layer: Points) -> str:
    current = str(layer.current_symbol)
    return _base.setdefault(layer, current if current != UNSURE_SYMBOL else "disc")


def _key(frame, bodypart_individual) -> tuple[int, str, str]:
    return (int(frame), *bodypart_individual)


def unsure_keys(layer: Points) -> set[tuple[int, str, str]]:
    """The ``(frame, bodypart, individual)`` of ``layer``'s markers still marked unsure."""
    return set(_unsure.get(layer, {}))


def mark_unsure(layer: Points, indices) -> None:
    """Mark the markers at ``indices`` of ``layer`` as placed unsure (see the module docstring)."""
    indices = [int(i) for i in indices]
    if not indices:
        return
    data = np.asarray(layer.data)
    keys = keypoint_keys(layer.features)
    marks = _unsure.get(layer)
    if marks is None:
        _base_symbol(layer)  # before any ring is selected
        marks = _unsure[layer] = {}
        ref = weakref.ref(layer)
        layer.events.data.connect(lambda event, ref=ref: _follow(ref))
        if hasattr(layer.events, "features"):  # the plugin sets the features just after the data
            layer.events.features.connect(lambda event, ref=ref: _follow(ref))
        layer.events.current_symbol.connect(lambda event, ref=ref: _clear(ref))
    for i in indices:
        marks[_key(data[i, 0], keys[i])] = (float(data[i, -2]), float(data[i, -1]))
    _draw(layer)


def clear_unsure(layer: Points) -> None:
    """Drop every mark of ``layer`` and draw its markers with the layer's symbol."""
    if _unsure.get(layer):
        _unsure[layer].clear()
        _draw(layer)


def _clear(ref) -> None:
    layer = ref()
    if layer is None:
        return
    # Selecting markers sets the layer's current symbol to theirs, with napari's property
    # updates blocked; that is not a symbol chosen, and must leave the other marks be.
    if not getattr(layer, "_update_properties", True):
        return
    if _restoring.get(layer):
        return  # our own reset of the current symbol (see _draw)
    _base[layer] = str(layer.current_symbol)  # chosen in the layer controls: the layer's symbol now
    clear_unsure(layer)


def _follow(ref) -> None:
    """After a change of the layer's data: forget marks of markers moved or gone, and redraw."""
    layer = ref()
    marks = _unsure.get(layer) if layer is not None else None
    if marks is None:
        return  # with marks gone, still redraw: a marker added after selecting a ring took the ring
    data = np.asarray(layer.data)
    if len(layer.features) != len(data):
        return  # napari sets the data before the features: wait for both
    where = {
        _key(data[i, 0], key): (float(data[i, -2]), float(data[i, -1]))
        for i, key in enumerate(keypoint_keys(layer.features))
    }
    for key, placed in list(marks.items()):
        now = where.get(key)
        if now is None or not np.allclose(now, placed):
            del marks[key]
    _draw(layer)


def _draw(layer: Points) -> None:
    n = len(layer.data)
    if not n:
        return
    marks = _unsure.get(layer, {})
    data = np.asarray(layer.data)
    unsure = np.array(
        [_key(data[i, 0], key) in marks for i, key in enumerate(keypoint_keys(layer.features))], dtype=bool
    )
    if len(unsure) != n:
        return
    base = _base_symbol(layer)
    symbols = np.full(n, base, dtype=object)
    symbols[unsure] = UNSURE_SYMBOL
    current = np.asarray(layer.symbol).astype(str)
    if current.shape != (n,) or (current != symbols.astype(str)).any():
        layer.symbol = symbols
    if str(layer.current_symbol) != base and not len(layer.selected_data):
        # a ring selected earlier left napari's current symbol at "ring": new markers would take it
        _restoring[layer] = True
        try:
            layer.current_symbol = base
        finally:
            _restoring[layer] = False
