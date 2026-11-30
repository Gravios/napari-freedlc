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

The plugin's keypoint machinery works on DLC's wide ``CollectedData`` tables, so the
reader turns the long form into one (:func:`long_to_wide`) and the writer turns it back
(:func:`wide_to_long`). Its rows are keyed ``frames/original/<image>``, the same
trailing path components an image layer of ``frames/original/`` gets, so labels and
frames line up as they do in a ``labeled-data`` folder.

Qt-free; pandas is imported lazily, and reading or writing Parquet needs pyarrow.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from napari_deeplabcut.core.workspace_config import WORKSPACE_MANIFEST_NAME, is_workspace_manifest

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
    "WorkspaceAnnotation",
    "LabelsSpace",
    "find_workspace_annotation",
    "is_workspace_table",
    "read_labels_space",
    "read_long",
    "read_wide",
    "long_to_wide",
    "wide_to_long",
    "labeled_images",
    "write_labels",
    "write_table",
    "prune_proposals",
]

#: the individual of a single-animal project's markers, and of unique bodyparts
SINGLE_INDIVIDUAL = "single"
LABELS_FILE = "labels.parquet"
LABELS_RECORD_FILE = "labels.toml"
PROPOSALS_FILE = "proposals.parquet"
#: frames are annotated at the video's original resolution
FRAMES_KIND = "original"
#: the version of FreeDLC's manifests this writes (``labels.toml``)
SCHEMA_VERSION = 1

_LONG_COLUMNS = ["image", "individual", "bodypart", "x", "y"]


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


def read_wide(path: str | Path, *, scorer: str | None = None):
    """A workspace ``labels.parquet`` or ``proposals.parquet`` as a wide DLC table, in original pixels.

    Proposals keep their likelihood. ``scorer`` names the scorer level (default: the
    project's first experimenter).
    """
    from napari_deeplabcut.core.workspace_config import workspace_config_as_dict

    path = Path(path)
    ann = find_workspace_annotation(path)
    if ann is None:
        raise ValueError(f"{path} is not in a FreeDLC workspace video's annotation folder")
    config = workspace_config_as_dict(ann.manifest)
    proposals = path.name == PROPOSALS_FILE
    long = read_long(path, space=None if proposals else read_labels_space(ann))
    return long_to_wide(long, config, ann, scorer=scorer or config["scorer"], likelihood=proposals)


def labeled_images(long) -> set[str]:
    """Images that hold at least one placed marker."""
    return set(long.loc[long["x"].notna() & long["y"].notna(), "image"])


def long_to_wide(long, config: dict[str, Any], ann: WorkspaceAnnotation, *, scorer: str, likelihood: bool = False):
    """The wide DLC table for long-form labels, rows keyed by :meth:`WorkspaceAnnotation.row_key`.

    Columns follow the project's markers (``config`` as from
    :func:`~napari_deeplabcut.core.workspace_config.workspace_config_as_dict`):
    ``scorer/bodyparts/coords``, or ``scorer/individuals/bodyparts/coords`` for a
    multi-animal project, whose unique bodyparts sit under the ``single`` individual.
    With ``likelihood`` the coords are ``x, y, likelihood``. Markers the project does
    not have are dropped, with a warning.
    """
    import numpy as np
    import pandas as pd

    coords = ("x", "y", "likelihood") if likelihood else ("x", "y")
    multi = bool(config.get("multianimalproject"))
    bodyparts = [str(b) for b in config.get("multianimalbodyparts" if multi else "bodyparts") or []]
    unique = [str(u) for u in config.get("uniquebodyparts") or []]
    if multi:
        slots = [(str(i), b) for i in config.get("individuals") or [] for b in bodyparts]
        slots += [(SINGLE_INDIVIDUAL, u) for u in unique]
        columns = pd.MultiIndex.from_tuples(
            [(scorer, i, b, c) for i, b in slots for c in coords],
            names=["scorer", "individuals", "bodyparts", "coords"],
        )
    else:
        slots = [(SINGLE_INDIVIDUAL, b) for b in [*bodyparts, *unique]]
        columns = pd.MultiIndex.from_tuples(
            [(scorer, b, c) for _, b in slots for c in coords],
            names=["scorer", "bodyparts", "coords"],
        )
    images = sorted(dict.fromkeys(str(i) for i in long["image"]))
    row = {name: k for k, name in enumerate(images)}
    width = len(coords)
    col = {slot: width * k for k, slot in enumerate(slots)}
    values = np.full((len(images), len(columns)), np.nan)
    unknown: set[tuple[str, str]] = set()
    if likelihood and "likelihood" not in long.columns:
        long = long.assign(likelihood=np.nan)
    for entry in long[["image", "individual", "bodypart", *coords]].itertuples(index=False):
        image, individual, bodypart, *numbers = entry
        key = (str(individual) if multi else SINGLE_INDIVIDUAL, str(bodypart))
        if key not in col:
            if not all(pd.isna(numbers[:2])):
                unknown.add(key)
            continue
        values[row[str(image)], col[key] : col[key] + width] = numbers
    if unknown:
        logger.warning("%s: markers the project does not have were left out: %s", ann.dir, sorted(unknown))
    keys = [ann.row_key(name) for name in images]
    index = pd.MultiIndex.from_arrays([[k[level] for k in keys] for level in range(3)])  # empty-safe
    return pd.DataFrame(values, index=index, columns=columns)


def _image_name(key: Any) -> str:
    if isinstance(key, tuple):
        return str(key[-1])
    return Path(str(key)).name


def wide_to_long(wide, *, likelihood: bool = False):
    """Long-form labels from a wide DLC table (the inverse of :func:`long_to_wide`).

    The scorer level is dropped. An empty individual (napari's single-animal form) is
    written as ``single``, as FreeDLC writes it. Every slot of every row is kept, NaN
    where unplaced, in the table's column order.
    """
    import numpy as np
    import pandas as pd

    names = list(wide.columns.names)
    images = [_image_name(k) for k in wide.index]
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for column in wide.columns:
        fields = dict(zip(names, column, strict=True))
        individual = str(fields.get("individuals", "") or SINGLE_INDIVIDUAL)
        coord = fields["coords"]
        if coord in ("x", "y", "likelihood"):
            groups.setdefault((individual, str(fields["bodyparts"])), {})[coord] = column
    nan = np.full(len(wide), np.nan)
    columns = [*_LONG_COLUMNS, *(["likelihood"] if likelihood else [])]
    parts = []
    for (individual, bodypart), found in groups.items():
        part = {
            "image": images,
            "individual": individual,
            "bodypart": bodypart,
            "x": wide[found["x"]].to_numpy(dtype=float) if "x" in found else nan,
            "y": wide[found["y"]].to_numpy(dtype=float) if "y" in found else nan,
        }
        if likelihood:
            part["likelihood"] = wide[found["likelihood"]].to_numpy(dtype=float) if "likelihood" in found else nan
        parts.append(pd.DataFrame(part))
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)[columns]


# ---------------------------------------------------------------------------- writing
def _write_parquet(long, path: Path) -> None:
    """Write without a torn file: beside the target, then moved into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.stem}.part{path.suffix}")
    try:
        long.to_parquet(partial, index=False)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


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
    partial = ann.labels_record.with_name(f".{LABELS_RECORD_FILE}.part")
    with partial.open("wb") as fh:
        tomli_w.dump(record, fh)
    partial.replace(ann.labels_record)


def write_labels(ann: WorkspaceAnnotation, long) -> list[Path]:
    """Write ``long`` as ``ann``'s labels, in original pixels, and record that space.

    Frames that now hold labels are dropped from the proposals (:func:`prune_proposals`).
    Returns the files written.
    """
    long = long[_LONG_COLUMNS].reset_index(drop=True)
    _write_parquet(long, ann.labels)
    _write_labels_record(ann)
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
