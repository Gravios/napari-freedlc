"""What napari-freedlc and FreeDLC agree on about a workspace video's annotation folder.

The same values as FreeDLC's ``deeplabcut/workspace/contract.py``; FreeDLC's
``docs/workspace_contract.md`` has them in prose. Both repositories test against the
same sample folder (``_tests/contract_sample/`` here). Change them in both places and
raise :data:`CONTRACT_VERSION`.

* the files (:data:`LABELS_FILE`, :data:`LABELS_RECORD_FILE`, :data:`PROPOSALS_FILE`,
  ``frames/`` :data:`FRAMES_KIND`), their columns, the individual :data:`SINGLE_INDIVIDUAL`
  and the likelihood cutoff :data:`DEFAULT_PCUTOFF`;
* files are written whole and renamed into place (:func:`~napari_deeplabcut.utils.files.write_whole`);
  ``proposals.parquet`` is rewritten under :func:`file_lock`;
* while a video is open, :class:`AnnotatorLock` keeps :data:`ANNOTATOR_LOCK` in its folder,
  and FreeDLC's commands that would rewrite the labels refuse;
* FreeDLC is run only when ``fdlc version --json`` reports at least :data:`CONTRACT_VERSION`.

Qt-free.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = [
    "ANNOTATOR_LOCK",
    "AnnotatorLock",
    "CONTRACT_VERSION",
    "DEFAULT_PCUTOFF",
    "FRAMES_KIND",
    "LABELS_FILE",
    "LABELS_RECORD_FILE",
    "LABEL_COLUMNS",
    "PROPOSALS_FILE",
    "PROPOSAL_COLUMNS",
    "SCHEMA_VERSION",
    "SINGLE_INDIVIDUAL",
    "check_schema_version",
    "file_lock",
    "other_annotator",
]

#: the contract this napari-freedlc keeps; FreeDLC must report at least this one
CONTRACT_VERSION = 2
LABELS_FILE = "labels.parquet"
LABELS_RECORD_FILE = "labels.toml"
PROPOSALS_FILE = "proposals.parquet"
FRAMES_KIND = "original"
LABEL_COLUMNS = ["image", "individual", "bodypart", "x", "y"]
PROPOSAL_COLUMNS = [*LABEL_COLUMNS, "likelihood"]
SINGLE_INDIVIDUAL = "single"
DEFAULT_PCUTOFF = 0.6
ANNOTATOR_LOCK = ".napari.lock"
#: the newest version of FreeDLC's manifests (project.toml, labels.toml) this reads as it should
SCHEMA_VERSION = 1

_warned: set[str] = set()


def check_schema_version(data: dict, where: str | Path) -> None:
    """Warn (once per file) when a FreeDLC manifest is newer than this napari-freedlc knows."""
    try:
        version = int(data.get("schema_version", 1))
    except (TypeError, ValueError):
        return
    if version > SCHEMA_VERSION and str(where) not in _warned:
        _warned.add(str(where))
        logger.warning(
            "%s was written by a newer FreeDLC (schema version %d; this napari-freedlc reads %d): "
            "update napari-freedlc (git pull in its clone, then pip install -e .)",
            where,
            version,
            SCHEMA_VERSION,
        )


@contextlib.contextmanager
def file_lock(path: str | Path, *, timeout: float = 30.0, stale: float = 120.0) -> Iterator[Path]:
    """Hold ``<path>.lock`` while rewriting ``path`` (FreeDLC waits for it, and it for FreeDLC).

    A lock older than ``stale`` seconds is taken to be left by a process that died.

    Raises:
        TimeoutError: when the lock is not free within ``timeout`` seconds.
    """
    lock = Path(f"{path}.lock")
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > stale:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"{lock} is held by another process; delete it if none is running") from None
            time.sleep(0.05)
            continue
        with os.fdopen(fd, "w") as fh:
            fh.write(f"{os.getpid()}@{socket.gethostname()}\n")
        break
    try:
        yield lock
    finally:
        with contextlib.suppress(FileNotFoundError):
            lock.unlink()


def _plugin_version() -> str:
    """napari-freedlc's installed version, read without importing the package root."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("napari-deeplabcut")
    except PackageNotFoundError:  # pragma: no cover - a source tree that is not installed
        return "unknown"


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":  # pragma: no cover - Windows
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def other_annotator(folder: str | Path) -> dict | None:
    """The lock of another live napari that has the video of ``folder`` open, if any."""
    lock = Path(folder) / ANNOTATOR_LOCK
    try:
        info = json.loads(lock.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    pid, host = int(info.get("pid") or 0), str(info.get("host") or "")
    if host == socket.gethostname() and (pid == os.getpid() or not _alive(pid)):
        return None
    return info


class AnnotatorLock:
    """:data:`ANNOTATOR_LOCK` in a video's folder while this napari has the video open."""

    def __init__(self, folder: str | Path):
        self.path = Path(folder) / ANNOTATOR_LOCK
        self.held = False

    def acquire(self) -> dict | None:
        """Write the lock; return another live napari's lock when one has the video open (then kept)."""
        other = other_annotator(self.path.parent)
        if other is not None:
            logger.warning(
                "%s is open in another napari too (pid %s on %s): the one that saves last keeps its labels",
                self.path.parent.name,
                other.get("pid"),
                other.get("host"),
            )
            return other
        __version__ = _plugin_version()
        info = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "tool": "napari-freedlc",
            "version": str(__version__),
            "contract": CONTRACT_VERSION,
        }
        try:
            self.path.write_text(json.dumps(info), encoding="utf-8")
            self.held = True
        except OSError:
            logger.warning("Could not write %s: FreeDLC will not know the video is open", self.path, exc_info=True)
        return None

    def release(self) -> None:
        if not self.held:
            return
        self.held = False
        try:
            info = json.loads(self.path.read_text(encoding="utf-8"))
            if int(info.get("pid") or 0) != os.getpid():
                return  # another napari's by now
            self.path.unlink()
        except (OSError, ValueError):
            pass
