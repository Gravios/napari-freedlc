"""What a layer is to napari-freedlc: one typed record per layer, stamped where the layer is made.

The readers know what they make -- a workspace video's frames, labels or proposals, a
keypoint schema, a video -- and the tracker knows its results. Each stamps a
:class:`LayerRecord` into the layer's metadata (under :data:`RECORD_KEY`), and
:func:`record_of` is the one place that reads it. Code that asks "is this the labels
layer?", "which video is it?" or "is it multi-animal?" asks :func:`record_of`, not the
layer's metadata keys.

This module is also the one place that reads or writes the plugin's other keys in a
layer's metadata (the project, the frames, the keypoint schema, the marker style, ...):
everything else uses its accessors, and ``_tests/test_architecture.py`` checks that
nothing outside it, ``core/metadata.py`` (the Pydantic model of the same dict) and
``napari_compat`` touches ``layer.metadata``.

A layer without a stamp -- made by another plugin, or by hand in a test -- is inferred
from the metadata keys the plugin used before records (``io``, ``project``, the
tracking key, the keypoint schema), and is :attr:`LayerRole.OTHER` when nothing fits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any

from napari_deeplabcut.core.models import KeypointSchema

__all__ = [
    "RECORD_KEY",
    "LayerRecord",
    "LayerRole",
    "MarkerStyle",
    "conversion_tables",
    "copied_metadata",
    "frame_names",
    "frame_paths",
    "keypoint_schema",
    "marker_style",
    "metadata_keys",
    "project_of",
    "record_of",
    "root_of",
    "session_info",
    "set_conversion_tables",
    "set_frame_paths",
    "set_marker_style",
    "set_project",
    "set_root",
    "set_session_info",
    "set_trails_source",
    "stamp",
    "tracking_info",
    "trails_source",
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


# ---------------------------------------------------------------------------- metadata access
def _md(source) -> dict:
    """The metadata of ``source`` (a layer, or a layer's metadata dict); ``{}`` when it has none."""
    metadata = source if isinstance(source, dict) else getattr(source, "metadata", None)
    return metadata if isinstance(metadata, dict) else {}


def _dict_at(source, key: str) -> dict | None:
    value = _md(source).get(key)
    return value if isinstance(value, dict) else None


def _writable(layer) -> dict:
    """The layer's metadata dict, made one if it has none (writes go into it in place)."""
    if not isinstance(layer.metadata, dict):
        layer.metadata = {}
    return layer.metadata


def copied_metadata(source) -> dict:
    """A deep copy of the layer's metadata, for a layer made from it (a tracking result, say)."""
    from copy import deepcopy

    return deepcopy(_md(source))


def metadata_keys(source) -> list[str]:
    """The keys in the layer's metadata, sorted (for diagnostics)."""
    return sorted(map(str, _md(source)))


# ---------------------------------------------------------------------------- where a layer is from
def project_of(source) -> str | None:
    """The project folder the layer belongs to (a workspace root or a config.yaml's folder)."""
    return _text(_md(source).get("project"))


def set_project(layer, project, *, keep_existing: bool = False) -> None:
    """Say which project the layer belongs to; ``keep_existing`` leaves a known one alone."""
    md = _writable(layer)
    if not (keep_existing and md.get("project")):
        md["project"] = str(project)
    raw = md.get(RECORD_KEY)
    if isinstance(raw, dict) and raw.get("project") != md["project"]:
        raw["project"] = md["project"]  # the record names the same project as the metadata


def root_of(source) -> str | None:
    """The folder the layer's frames (or the frames its markers are on) were read from."""
    return _text(_md(source).get("root"))


def set_root(layer, root) -> None:
    _writable(layer)["root"] = str(root)


def session_info(source) -> dict | None:
    """An image layer's session role and project (core/project_paths.dlc_layer_meta)."""
    return _dict_at(source, "dlc")


def set_session_info(layer, info: dict) -> None:
    _writable(layer)["dlc"] = dict(info)


# ---------------------------------------------------------------------------- a layer's keypoints
def keypoint_schema(source) -> KeypointSchema | None:
    """The markers a keypoint layer can hold (its ``header`` metadata), or None."""
    return KeypointSchema.coerce(_md(source).get("header"))


def conversion_tables(source) -> dict:
    """The SuperAnimal conversion tables the project's config carries (``{model: {ours: theirs}}``)."""
    tables = _md(source).get("tables")
    return tables if isinstance(tables, dict) else {}


def set_conversion_tables(layer, tables: dict) -> None:
    _writable(layer)["tables"] = dict(tables)


@dataclass(frozen=True)
class MarkerStyle:
    """How a keypoint layer's markers are drawn, as its project's config says.

    ``config_colormap``: the config's colormap; ``colormap_name``: the one in use;
    ``face_color_cycles``: ``{"label": {bodypart: color}, "id": {individual: color}}``;
    ``bodypart_colors``/``bodypart_sizes``: the config's per-bodypart overrides;
    ``dotsize``: the size of a marker with no size of its own; ``skeleton``: bodypart pairs.
    """

    config_colormap: str | None = None
    colormap_name: str | None = None
    face_color_cycles: dict = field(default_factory=dict)
    bodypart_colors: dict = field(default_factory=dict)
    bodypart_sizes: dict = field(default_factory=dict)
    dotsize: float | None = None
    skeleton: list = field(default_factory=list)


_STYLE_FIELDS = tuple(f.name for f in fields(MarkerStyle))


def marker_style(source) -> MarkerStyle:
    """The layer's :class:`MarkerStyle` (defaults for what its metadata does not say)."""
    md = _md(source)
    values = {}
    for name in _STYLE_FIELDS:
        value = md.get(name)
        if value is None:
            continue
        if name in ("config_colormap", "colormap_name"):
            value = str(value) if value else None
        elif name == "dotsize":
            value = float(value)
        elif name == "skeleton":
            value = list(value) if isinstance(value, (list, tuple)) else []
        elif not isinstance(value, dict):
            continue
        values[name] = value
    return MarkerStyle(**values)


def set_marker_style(layer, **changes) -> None:
    """Change parts of the layer's :class:`MarkerStyle` (``config_colormap="magma"``, ...)."""
    unknown = set(changes) - set(_STYLE_FIELDS)
    if unknown:
        raise TypeError(f"not marker-style fields: {sorted(unknown)}")
    _writable(layer).update(changes)


# ---------------------------------------------------------------------------- a layer's frames
def frame_paths(source) -> list[str]:
    """The frame images a layer's frame axis stands for, in order (its ``paths`` metadata).

    A workspace video's frames, labels and proposals layers all hold the image layer's
    list (core/video_sessions.py aligns them); empty for a layer with no frames.
    """
    return [str(p) for p in (_md(source).get("paths") or [])]


def frame_names(source) -> list[str]:
    """The file names of :func:`frame_paths` (``img0042.png``)."""
    return [Path(p).name for p in frame_paths(source)]


def set_frame_paths(layer, paths) -> None:
    """Say which frame images the layer's frame axis stands for (see :func:`frame_paths`)."""
    _writable(layer)["paths"] = list(paths)


# ---------------------------------------------------------------------------- tracking results
def tracking_info(source) -> dict | None:
    """A tracking result's record of how it was made (tracker, source layer, query frame)."""
    return _dict_at(source, "ndlc_tracking")  # tracking.core.data.TRACKING_LAYER_METADATA_KEY


# ---------------------------------------------------------------------------- the trails layer
def trails_source(trails_layer) -> tuple[int | None, object]:
    """The trails layer's source: the id of the keypoint layer it draws, and its anchor."""
    md = _md(trails_layer)
    return md.get("_source_points_layer_id"), md.get("_dlc_trails_anchor")


def set_trails_source(trails_layer, source_id: int, anchor) -> None:
    md = dict(_md(trails_layer))
    md.update(_source_points_layer_id=source_id, _dlc_trails_anchor=anchor)
    trails_layer.metadata = md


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
