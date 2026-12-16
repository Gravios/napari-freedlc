"""A FreeDLC workspace video's annotations, read and written where FreeDLC keeps them.

A workspace project (``project.toml`` at its root) keeps each video's annotations in
``sources/annotations/<video_id>/``:

* ``frames/original/`` -- the frames to annotate, at the video's original resolution;
* ``labels.parquet`` -- the labels, long form: one row per image, individual and
  bodypart, with columns ``image, individual, bodypart, x, y`` (``image`` is a file
  name in ``frames/original/``; ``individual`` is ``"single"`` in a single-animal
  project, and for a multi-animal project's unique bodyparts);
* ``labels.toml`` -- which pixel space ``labels.parquet`` is in (``space`` is
  ``"original"`` or ``"processed"``, with the original->processed ``scale_x``/``scale_y``
  that put it there);
* ``proposals.parquet`` -- a model's proposed positions, the same columns plus
  ``likelihood``, always in original pixels. They are not labels until accepted.

napari shows the original frames, so this module puts everything in original pixels
on the way in -- labels written by older FreeDLC versions may be in processed pixels,
which ``labels.toml`` records -- and writes original pixels on the way out, with a
``labels.toml`` saying so. Converting to the processed frames stays with FreeDLC,
which does it when it trains or evaluates.

A labels or proposals layer is made straight from the long form; its frame axis is
keyed ``frames/original/<image>``, the same trailing path components an image layer of
``frames/original/`` gets, so labels and frames line up.

Qt-free; pandas is imported lazily, and reading or writing Parquet needs pyarrow.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from napari_deeplabcut.core.workspace_config import WORKSPACE_MANIFEST_NAME, is_workspace_manifest
from napari_deeplabcut.utils.files import write_whole

if sys.version_info >= (3, 11):
    import tomllib
else:  # the package supports 3.10, where tomllib is not in the stdlib
    import tomli as tomllib

logger = logging.getLogger(__name__)

__all__ = [
    "SINGLE_INDIVIDUAL",
    "LABELS_FILE",
    "LABELS_RECORD_FILE",
    "PROPOSALS_FILE",
    "SaveBaseline",
    "WorkspaceAnnotation",
    "LabelsSpace",
    "find_workspace_annotation",
    "is_workspace_table",
    "read_labels_space",
    "keypoint_slots",
    "read_labels",
    "read_long",
    "labeled_images",
    "write_labels",
    "write_table",
    "prune_proposals",
    "three_way_merge",
]

# the annotation contract with FreeDLC (core/workspace_contract.py): the files, their columns,
# the individual of a single-animal project's markers (and of unique bodyparts), the frames
# annotated (the video's original resolution), and the manifest version written (labels.toml)
from napari_deeplabcut.core.workspace_contract import (  # noqa: E402
    FRAMES_KIND,
    LABELS_FILE,
    LABELS_RECORD_FILE,
    PROPOSALS_FILE,
    SCHEMA_VERSION,
    SINGLE_INDIVIDUAL,
    check_schema_version,
    file_lock,
)
from napari_deeplabcut.core.workspace_contract import LABEL_COLUMNS as _LONG_COLUMNS  # noqa: E402

_KEY = ["image", "individual", "bodypart"]


@dataclass(frozen=True)
class WorkspaceAnnotation:
    """One video's annotation folder in a FreeDLC workspace project."""

    root: Path  # the project folder, holding project.toml
    video_id: str

    @property
    def manifest(self) -> Path:
        return self.root / WORKSPACE_MANIFEST_NAME

    @property
    def dir(self) -> Path:
        return self.root / "sources" / "annotations" / self.video_id

    @property
    def frames_dir(self) -> Path:
        return self.dir / "frames" / FRAMES_KIND

    @property
    def labels(self) -> Path:
        return self.dir / LABELS_FILE

    @property
    def labels_record(self) -> Path:
        return self.dir / LABELS_RECORD_FILE

    @property
    def proposals(self) -> Path:
        return self.dir / PROPOSALS_FILE

    def frames(self) -> list[Path]:
        """The frame images, sorted by name (FreeDLC names them in frame order)."""
        if not self.frames_dir.is_dir():
            return []
        return sorted(p for p in self.frames_dir.iterdir() if p.suffix.lower() == ".png" and p.is_file())

    def missing_frames(self) -> list[str]:
        """Frames FreeDLC counts that cannot be read: links to files that are gone (or not mounted)."""
        if not self.frames_dir.is_dir():
            return []
        return sorted(p.name for p in self.frames_dir.iterdir() if p.suffix.lower() == ".png" and not p.exists())

    def row_key(self, image: str) -> tuple[str, str, str]:
        """A wide table's row key for ``image``: its trailing path components, as napari keys frames."""
        return ("frames", FRAMES_KIND, image)


def find_workspace_annotation(path: str | Path) -> WorkspaceAnnotation | None:
    """The workspace annotation folder ``path`` is in, or None.

    ``path`` may be the folder itself (``sources/annotations/<id>``), its ``frames`` or
    ``frames/original`` folder, a file in those, or its ``labels.parquet``/``proposals.parquet``.
    The project root must hold a workspace ``project.toml``.
    """
    try:
        cur = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return None
    for _ in range(4):  # a file in frames/original/ is three levels below the video's folder
        parent = cur.parent
        if parent.name == "annotations" and parent.parent.name == "sources":
            root = parent.parent.parent
            if is_workspace_manifest(root / WORKSPACE_MANIFEST_NAME):
                return WorkspaceAnnotation(root=root, video_id=cur.name)
            return None
        if parent == cur:
            return None
        cur = parent
    return None


def is_workspace_table(path: str | Path | None) -> bool:
    """True if ``path`` is a workspace ``labels.parquet`` or ``proposals.parquet``."""
    if not path:
        return False
    p = Path(path)
    return p.name in (LABELS_FILE, PROPOSALS_FILE) and find_workspace_annotation(p) is not None


# ---------------------------------------------------------------------------- pixel space
@dataclass(frozen=True)
class LabelsSpace:
    """Which pixels ``labels.parquet`` is in; ``scale_*`` map original to processed pixels."""

    space: str = FRAMES_KIND
    scale_x: float = 1.0
    scale_y: float = 1.0

    def to_original(self) -> tuple[float, float]:
        """The ``(x, y)`` factors that put the stored labels in original pixels.

        Raises:
            ValueError: for processed-space labels whose scale is unknown.
        """
        if self.space == FRAMES_KIND:
            return (1.0, 1.0)
        if not (self.scale_x and self.scale_y):
            raise ValueError("the labels are in processed pixels and the scale they were written with is unknown")
        return (1.0 / self.scale_x, 1.0 / self.scale_y)


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _video_size(ann: WorkspaceAnnotation, kind: str) -> tuple[float, float] | None:
    path = ann.root / "sources" / "videos" / kind / f"{ann.video_id}.toml"
    try:
        record = _read_toml(path)
        width, height = float(record.get("width") or 0), float(record.get("height") or 0)
    except (OSError, tomllib.TOMLDecodeError, TypeError, ValueError):
        return None
    return (width, height) if width and height else None


def read_labels_space(ann: WorkspaceAnnotation) -> LabelsSpace:
    """The pixel space of ``ann``'s labels, from ``labels.toml``.

    Labels written before FreeDLC kept that record have none; their space is then
    inferred as FreeDLC does: processed when a processed video is registered whose
    size differs from the original's, original otherwise.

    Raises:
        ValueError: if ``labels.toml`` is unreadable or names an unknown space.
    """
    if ann.labels_record.is_file():
        try:
            record = _read_toml(ann.labels_record)
        except (OSError, tomllib.TOMLDecodeError) as err:
            raise ValueError(f"could not read {ann.labels_record}: {err}") from err
        check_schema_version(record, ann.labels_record)
        space = str(record.get("space", FRAMES_KIND))
        if space not in (FRAMES_KIND, "processed"):
            raise ValueError(f"{ann.labels_record}: unknown label space {space!r}")
        return LabelsSpace(space, float(record.get("scale_x", 1.0)), float(record.get("scale_y", 1.0)))
    original, processed = _video_size(ann, "original"), _video_size(ann, "processed")
    if original is None or processed is None:
        return LabelsSpace()
    scale = (processed[0] / original[0], processed[1] / original[1])
    return LabelsSpace() if scale == (1.0, 1.0) else LabelsSpace("processed", *scale)


# ---------------------------------------------------------------------------- long form
def read_long(path: Path, *, space: LabelsSpace | None = None):
    """A long-form table from ``path``, in original pixels (``space`` says where it is now)."""
    import pandas as pd

    long = pd.read_parquet(path)
    missing = [c for c in _LONG_COLUMNS if c not in long.columns]
    if missing:
        raise ValueError(f"{path} lacks the column(s) {missing}")
    sx, sy = (space or LabelsSpace()).to_original()
    if (sx, sy) != (1.0, 1.0):
        long = long.assign(x=long["x"] * sx, y=long["y"] * sy)
    return long


# A labels table the reader just read, kept for the save baseline its layer's session takes
# next (SaveBaseline.read), so opening a video reads labels.parquet once. Keyed by the
# file, and only used while the file is unchanged; taken once, and only a few are kept.
_JUST_READ: dict[Path, tuple[tuple[int, int], Any]] = {}
_JUST_READ_MAX = 8


def _signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def read_labels(ann: WorkspaceAnnotation):
    """``ann``'s labels.parquet in original pixels (empty when it has none), for a layer to show.

    The table is kept for the save baseline of the layer made from it (:meth:`SaveBaseline.read`).
    """
    import pandas as pd

    if not ann.labels.is_file():
        return pd.DataFrame({c: pd.Series(dtype=float if c in ("x", "y") else str) for c in _LONG_COLUMNS})
    signature = _signature(ann.labels)
    long = read_long(ann.labels, space=read_labels_space(ann))
    _JUST_READ.pop(ann.labels, None)
    _JUST_READ[ann.labels] = (signature, long[_LONG_COLUMNS].copy())
    while len(_JUST_READ) > _JUST_READ_MAX:
        _JUST_READ.pop(next(iter(_JUST_READ)))
    return long


def _take_just_read(path: Path):
    """The table :func:`read_labels` kept for ``path``, if the file has not changed since (else None)."""
    kept = _JUST_READ.pop(path, None)
    if kept is None:
        return None
    signature, long = kept
    try:
        return long if _signature(path) == signature else None
    except OSError:
        return None


def labeled_images(long) -> set[str]:
    """Images that hold at least one placed marker."""
    return set(long.loc[long["x"].notna() & long["y"].notna(), "image"])


def keypoint_slots(config: dict[str, Any]) -> list[tuple[str, str]]:
    """The project's markers as ``(individual, bodypart)`` pairs, in the order napari shows them.

    ``config`` is as from :func:`~napari_deeplabcut.core.workspace_config.workspace_config_as_dict`.
    A single-animal project's markers are all under ``single``; a multi-animal project's
    are every individual's bodyparts, then its unique bodyparts under ``single``.
    """
    from napari_deeplabcut.core.models import KeypointSchema

    return [(i or SINGLE_INDIVIDUAL, b) for i, b in KeypointSchema.from_config(config).pairs]


# ---------------------------------------------------------------------------- writing
def _write_parquet(long, path: Path) -> None:
    write_whole(path, lambda partial: long.to_parquet(partial, index=False))


def write_table(long, path: Path) -> None:
    """Write a long-form table (labels or proposals) to ``path`` as it is, replacing it whole."""
    _write_parquet(long, path)


def _write_labels_record(ann: WorkspaceAnnotation) -> None:
    import tomli_w

    record = {
        "video_id": ann.video_id,
        "space": FRAMES_KIND,
        "scale_x": 1.0,
        "scale_y": 1.0,
        "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "schema_version": SCHEMA_VERSION,
    }
    write_whole(ann.labels_record, lambda partial: partial.write_text(tomli_w.dumps(record), encoding="utf-8"))


@dataclass
class SaveBaseline:
    """What napari's labels layer of a video holds of its labels.parquet: what a save merges against.

    One per open video and viewer (core/video_sessions.py keeps it in the video's session),
    so two viewers with the same video each merge against what *they* show.

    ``base``: the layer's labels as last read or saved (long, original pixels).
    ``written``: labels.parquet as napari last read or wrote it -- more than ``base`` when a
    save kept markers FreeDLC added, which the layer does not show.
    ``notes``: what saves found changed on disk and kept, until the save reports them.
    """

    base: Any
    written: Any
    notes: list[str] = field(default_factory=list)

    @classmethod
    def read(cls, ann: WorkspaceAnnotation) -> SaveBaseline:
        """The baseline of a labels layer just read from ``ann``'s labels.parquet."""
        long = _take_just_read(ann.labels)
        if long is None and ann.labels.is_file():
            long = read_long(ann.labels, space=read_labels_space(ann))
        if long is None:
            import pandas as pd

            long = pd.DataFrame(columns=_LONG_COLUMNS)
        return cls(long[_LONG_COLUMNS].copy(), long[_LONG_COLUMNS].copy())

    def remember(self, long, *, written=None) -> None:
        """``long`` is what the layer holds now; ``written`` what labels.parquet holds (default: ``long``)."""
        self.base = long[_LONG_COLUMNS].copy()
        self.written = (long if written is None else written)[_LONG_COLUMNS].copy()

    def pop_notes(self) -> list[str]:
        notes, self.notes = self.notes, []
        return notes


def _cells(long):
    import pandas as pd

    if long is None or not len(long):
        return pd.DataFrame(columns=["x", "y"], index=pd.MultiIndex.from_arrays([[], [], []], names=_KEY), dtype=float)
    table = long[_LONG_COLUMNS].astype({"image": str, "individual": str, "bodypart": str})
    return table.drop_duplicates(_KEY, keep="last").set_index(_KEY)[["x", "y"]].astype(float)


def three_way_merge(base, disk, mine, *, written=None):
    """Merge napari's labels (``mine``) with ``disk``'s, given what napari read (``base``).

    Each marker (image, individual, bodypart) is napari's when napari changed it since
    it read the labels, and the file's otherwise -- so markers added, moved or removed on
    disk meanwhile (``fdlc import labels``, ``fdlc purge``, another napari) are kept, and
    napari's own edits are written. A marker changed on both sides keeps napari's.
    Images left with no marker placed are not written. Returns the merged long table
    and ``(kept, conflicts)``: how many markers came from the disk's changes, and how
    many changed on both sides. ``written`` (default ``base``): what napari last wrote
    in the file, so markers it kept from the disk at an earlier save are not counted
    as changed there again.
    """
    import numpy as np

    b, d, m = _cells(base), _cells(disk), _cells(mine)
    w = b if written is None else _cells(written)
    keys = d.index.union(m.index).union(b.index).union(w.index)
    b, d, m, w = (t.reindex(keys) for t in (b, d, m, w))

    def same(p, q):
        return ((p.isna() & q.isna()) | ((p - q).abs() < 1e-6)).all(axis=1).to_numpy()

    mine_changed, disk_changed = ~same(m, b), ~same(d, b)
    merged = d.copy()
    merged[mine_changed] = m[mine_changed]
    new_on_disk = ~same(d, w)
    kept = int((new_on_disk & disk_changed & ~mine_changed).sum())
    conflicts = int((mine_changed & disk_changed & new_on_disk & ~same(m, d)).sum())
    long = merged.reset_index()
    placed = long["x"].notna() & long["y"].notna()
    labeled = set(long.loc[placed, "image"])
    long = long[long["image"].isin(labeled)]
    long = long.sort_values(_KEY, kind="stable").reset_index(drop=True)[_LONG_COLUMNS]
    long[["x", "y"]] = long[["x", "y"]].astype(np.float64)
    return long, (kept, conflicts)


def _placed(long):
    placed = long["x"].notna() & long["y"].notna()
    return long[placed].reset_index(drop=True)


def write_labels(ann: WorkspaceAnnotation, long, *, baseline: SaveBaseline | None = None) -> list[Path]:
    """Write ``long`` as ``ann``'s labels, in original pixels, and record that space.

    With the labels layer's ``baseline`` (:class:`SaveBaseline`), the file is merged
    rather than replaced (:func:`three_way_merge`): what changed on disk since -- FreeDLC
    importing or purging, another napari -- is kept, and only napari's own changes are
    written over it; what was kept goes into ``baseline.notes`` for the save to report,
    and the baseline then holds what was saved.
    Frames that now hold labels are dropped from the proposals (:func:`prune_proposals`).
    Returns the files written.
    """
    long = long[_LONG_COLUMNS].reset_index(drop=True)
    if baseline is not None and ann.labels.is_file():
        disk = read_long(ann.labels, space=read_labels_space(ann))
        mine = long
        long, (kept, conflicts) = three_way_merge(baseline.base, disk, mine, written=baseline.written)
        if kept or conflicts:
            note = f"{ann.video_id}: kept {kept} marker(s) changed in labels.parquet since napari read it"
            if conflicts:
                note += f"; {conflicts} changed there and here too: yours were saved"
            logger.warning("%s", note)
            baseline.notes.append(note)
    else:
        mine = long
        labeled = labeled_images(long)
        long = long[long["image"].isin(labeled)].reset_index(drop=True)
    _write_parquet(long, ann.labels)
    _write_labels_record(ann)
    if baseline is not None:
        # napari's layer holds its own labels, not the markers kept from the disk: the next
        # save merges against those, or it would take them out as deleted in napari
        baseline.remember(_placed(mine), written=long)
    written = [ann.labels, ann.labels_record]
    if prune_proposals(ann, labeled_images(long)):
        written.append(ann.proposals)
    return written


def prune_proposals(ann: WorkspaceAnnotation, labeled: Iterable[str]) -> int:
    """Drop the images in ``labeled`` from ``ann``'s proposals; return how many went.

    A proposal is only ever a starting point for a label, so once an image is labeled
    its proposals are spent. The file is removed when no image is left in it.
    """
    import pandas as pd

    if not ann.proposals.is_file():
        return 0
    labeled = set(labeled)
    with file_lock(ann.proposals):  # FreeDLC may be writing proposals (Label all unlabeled frames)
        if not ann.proposals.is_file():
            return 0
        proposals = pd.read_parquet(ann.proposals)
        spent = proposals["image"].isin(labeled)
        dropped = int(proposals.loc[spent, "image"].nunique())
        if not dropped:
            return 0
        if spent.all():
            ann.proposals.unlink()
        else:
            _write_parquet(proposals.loc[~spent].reset_index(drop=True), ann.proposals)
    logger.info("%s: %d labeled image(s) dropped from the proposals", ann.dir, dropped)
    return dropped
