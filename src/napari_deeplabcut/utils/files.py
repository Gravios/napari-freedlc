"""Writing files whole: a reader never sees a torn file, and a failed write leaves no leftover."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

__all__ = ["write_whole"]


def write_whole(path: str | Path, write: Callable[[Path], object]) -> None:
    """Call ``write(partial)`` on a hidden file beside ``path``, then move it into place.

    The move replaces ``path`` in one step on the same file system. If ``write`` fails,
    ``path`` is left as it was and the partial file is removed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.stem}.part{path.suffix}")
    try:
        write(partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
