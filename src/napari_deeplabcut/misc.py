# src/napari_deeplabcut/misc.py
from __future__ import annotations

import logging
from collections.abc import Sequence
from enum import Enum, EnumMeta
from itertools import cycle
from typing import Protocol

import numpy as np
from natsort import natsorted

from napari_deeplabcut.core.project_paths import canonicalize_path

logger = logging.getLogger(__name__)
# DEPRECATED: If another refactor occurs, please consider finalizing the deprecation of this file
# and moving any remaining functions to more specific locations.


class HeaderLike(Protocol):
    @property
    def bodyparts(self) -> list[str]: ...
    @property
    def individuals(self) -> list[str]: ...


def encode_categories(categories: Sequence, return_unique: bool = False, is_path: bool = True, do_sort: bool = True):
    """
    Convert a list of categories (typically filenames) into integer indices

    Args:
        categories: list of categories (strings or numbers)
        return_unique: if True, also returns a list of unique categories
        is_path: if True, canonicalize categories as paths
        do_sort: if True, sort unique categories naturally

    Returns:
        inds: array of integer indices corresponding to categories
        unique_cat: list of unique categories (if return_unique is True)
    """
    # Canonicalize all categories (important!)
    if is_path:
        categories = [canonicalize_path(c) for c in categories]

    # Determine unique values in stable order, but natural-sorted
    unique_cat = list(dict.fromkeys(categories))
    if do_sort:
        unique_cat = natsorted(unique_cat)
    map_ = {k: i for i, k in enumerate(unique_cat)}

    inds = np.array([map_[c] for c in categories], dtype=int)

    if return_unique:
        return inds, unique_cat
    return inds


def unsorted_unique(array: Sequence) -> np.ndarray:
    """Return the unsorted unique elements of an array."""
    _, inds = np.unique(array, return_index=True)
    return np.asarray(array)[np.sort(inds)]


# TODO move to keypoints.py
class CycleEnumMeta(EnumMeta):
    def __new__(metacls, cls, bases, classdict, **kwargs):
        enum_ = super().__new__(metacls, cls, bases, classdict, **kwargs)
        enum_._cycle = cycle(enum_._member_map_[name] for name in enum_._member_names_)
        return enum_

    def __iter__(cls):
        return cls._cycle

    def __next__(cls):
        return next(cls.__iter__())

    def __getitem__(self, item):
        if isinstance(item, str):
            item = item.upper()
        return super().__getitem__(item)


# TODO move to keypoints.py
class CycleEnum(Enum, metaclass=CycleEnumMeta):
    def _generate_next_value_(name, start, count, last_values):
        return name.lower()

    def __str__(self):
        return self.value


def _is_nan_value(x) -> bool:
    try:
        return bool(np.isnan(x))
    except Exception:
        return False


def _array_has_nan(arr) -> bool:
    try:
        a = np.asarray(arr)
        return any(_is_nan_value(v) for v in a.ravel())
    except Exception:
        return False
