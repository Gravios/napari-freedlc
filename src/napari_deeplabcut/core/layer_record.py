"""What a layer is to napari-freedlc: one typed record per layer, stamped where the layer is made.

The readers know what they make -- a workspace video's frames, labels or proposals, a
keypoint schema, a video -- and the tracker knows its results. Each stamps a
:class:`LayerRecord` into the layer's metadata (under :data:`RECORD_KEY`), and
:func:`record_of` is the one place that reads it. Code that asks "is this the labels
layer?", "which video is it?" or "is it multi-animal?" asks :func:`record_of`, not the
layer's metadata keys.

A layer without a stamp -- made by another plugin, or by hand in a test -- is inferred
from the metadata keys the plugin used before records (``io``, ``project``, the
tracking key, the keypoint schema), and is :attr:`LayerRole.OTHER` when nothing fits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from napari_deeplabcut.core.models import KeypointSchema

__all__ = [
    "RECORD_KEY",
    "LayerRecord",
    "LayerRole",
    "frame_names",
    "frame_paths",
    "keypoint_schema",
    "record_of",
    "set_frame_paths",
    "stamp",
]

RECORD_KEY = "napari_freedlc"


class LayerRole(str, Enum):
    FRAMES = "frames"  # a workspace video's extracted frames
    LABELS = "labels"  # a workspace video's labels.parquet
    PROPOSALS = "proposals"  # a workspace video's proposals.parquet (the model's markers)
    SCHEMA = "schema"  # a keypoint schema with no video: config.yaml or project.toml
    TRACKING_RESULT = "tracking-result"  # markers a tracker made from a keypoint layer
    VIDEO = "video"  # a video file's frames
    OTHER = "other"


KEYPOINT_ROLES = frozenset({LayerRole.LABELS, LayerRole.PROPOSALS, LayerRole.SCHEMA, LayerRole.TRACKING_RESULT})


@dataclass(frozen=True)
class LayerRecord:
    """What a layer is.

    ``annotation``: the workspace video's annotation folder (frames, labels, proposals).
    ``project``: the project folder (a workspace root, or a config.yaml's folder).
    ``multi_animal``: the keypoints have named individuals.
    """

    role: LayerRole
    annotation: str | None = None
    project: str | None = None
    multi_animal: bool = False

    def workspace_annotation(self):
        """The workspace video (``WorkspaceAnnotation``) of a frames, labels or proposals layer."""
        if self.annotation is None:
            return None
        from napari_deeplabcut.core.workspace_annotations import find_workspace_annotation

        return find_workspace_annotation(self.annotation)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["role"] = self.role.value
        return out

    @classmethod
    def from_dict(cls, data: dict) -> LayerRecord:
        return cls(
            role=LayerRole(data["role"]),
            annotation=data.get("annotation"),
            project=data.get("project"),
            multi_animal=bool(data.get("multi_animal", False)),
        )


def stamp(metadata: dict, record: LayerRecord) -> dict:
    """Put ``record`` into a layer's ``metadata`` (a reader's layer kwargs, or a live layer's)."""
    metadata[RECORD_KEY] = record.to_dict()
    return metadata


def record_of(layer) -> LayerRecord:
    """The layer's record: its stamp, or what its metadata says when it has none."""
    metadata = getattr(layer, "metadata", None) or {}
    raw = metadata.get(RECORD_KEY) if isinstance(metadata, dict) else None
    if isinstance(raw, LayerRecord):
        return raw
    if isinstance(raw, dict) and "role" in raw:
        try:
            return LayerRecord.from_dict(raw)
        except (ValueError, KeyError):
            pass
    return _inferred(layer, metadata if isinstance(metadata, dict) else {})


# ---------------------------------------------------------------------------- a layer's keypoints
def keypoint_schema(source) -> KeypointSchema | None:
    """The markers a keypoint layer can hold (its ``header`` metadata), or None.

    ``source`` is a layer, or a layer's metadata dict.
    """
    metadata = source if isinstance(source, dict) else getattr(source, "metadata", None)
    return KeypointSchema.coerce(metadata.get("header")) if isinstance(metadata, dict) else None


# ---------------------------------------------------------------------------- a layer's frames
def frame_paths(layer) -> list[str]:
    """The frame images a layer's frame axis stands for, in order (its ``paths`` metadata).

    A workspace video's frames, labels and proposals layers all hold the image layer's
    list (core/video_sessions.py aligns them); empty for a layer with no frames.
    """
    metadata = getattr(layer, "metadata", None) or {}
    return [str(p) for p in (metadata.get("paths") or [])]


def frame_names(layer) -> list[str]:
    """The file names of :func:`frame_paths` (``img0042.png``)."""
    return [Path(p).name for p in frame_paths(layer)]


def set_frame_paths(layer, paths) -> None:
    """Say which frame images the layer's frame axis stands for (see :func:`frame_paths`)."""
    if layer.metadata is None:
        layer.metadata = {}
    layer.metadata["paths"] = list(paths)


# ---------------------------------------------------------------------------- layers with no stamp
def _inferred(layer, metadata: dict) -> LayerRecord:
    from napari.layers import Image, Points

    tracking = metadata.get("ndlc_tracking")  # the tracker's own key, on any layer-like object
    if isinstance(tracking, dict) and tracking.get("kind") == "cotracker-result":
        multi = _multi_animal(metadata, layer)
        return LayerRecord(LayerRole.TRACKING_RESULT, project=_text(metadata.get("project")), multi_animal=multi)
    if isinstance(layer, Points):
        multi = _multi_animal(metadata, layer)
        io = metadata.get("io") if isinstance(metadata.get("io"), dict) else {}
        table = io.get("source_relpath_posix")
        if table in ("labels.parquet", "proposals.parquet") and io.get("project_root"):
            role = LayerRole.LABELS if table == "labels.parquet" else LayerRole.PROPOSALS
            return LayerRecord(
                role, annotation=str(io["project_root"]), project=_text(metadata.get("project")), multi_animal=multi
            )
        if metadata.get("project") and not metadata.get("root") and not metadata.get("paths"):
            return LayerRecord(LayerRole.SCHEMA, project=_text(metadata.get("project")), multi_animal=multi)
        return LayerRecord(LayerRole.OTHER, project=_text(metadata.get("project")), multi_animal=multi)
    if isinstance(layer, Image):
        root = metadata.get("root")
        if root:
            from napari_deeplabcut.core.workspace_annotations import find_workspace_annotation

            found = find_workspace_annotation(root)
            if found is not None and Path(str(root)).resolve() == found.frames_dir.resolve():
                return LayerRecord(LayerRole.FRAMES, annotation=str(found.dir), project=str(found.root))
    return LayerRecord(LayerRole.OTHER)


def _multi_animal(metadata: dict, layer) -> bool:
    if metadata.get("header") is None:
        ids = (getattr(layer, "properties", None) or {}).get("id")
        return ids is not None and len(ids) > 0 and isinstance(ids[0], str) and ids[0] != ""
    schema = keypoint_schema(metadata)  # a header napari-freedlc cannot read is not a multi-animal one
    return schema is not None and any(i != "" for i in schema.individuals)


def _text(value) -> str | None:
    return str(value) if value else None
