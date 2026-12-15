# src/napari_deeplabcut/_reader.py
"""napari's readers for napari-freedlc.

* a FreeDLC workspace video: its annotation folder, its ``frames/original/`` folder, or its
  ``labels.parquet`` / ``proposals.parquet`` (core/workspace_reader.py);
* a keypoint schema: a DeepLabCut ``config.yaml`` or a FreeDLC ``project.toml``;
* a video file, as frames.

Labels are kept only in FreeDLC workspace videos: DeepLabCut's h5 files and
``labeled-data`` folders are not read (FreeDLC imports them).
"""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path

from napari_deeplabcut.config._autostart import maybe_install_keypoint_controls_autostart
from napari_deeplabcut.core.io import SUPPORTED_VIDEOS, read_config, read_video
from napari_deeplabcut.core.project_paths import dlc_layer_meta, infer_dlc_project_from_video_path
from napari_deeplabcut.core.workspace_annotations import find_workspace_annotation, is_workspace_table
from napari_deeplabcut.core.workspace_config import is_workspace_manifest
from napari_deeplabcut.core.workspace_reader import read_workspace_annotation

logger = logging.getLogger(__name__)


def get_video_reader(path):
    if not isinstance(path, str) or not any(path.lower().endswith(ext) for ext in SUPPORTED_VIDEOS):
        return None

    ctx = infer_dlc_project_from_video_path(path)
    if ctx is None:
        # Generic non-DLC video layer: allowed, but ignored by lifecycle session context.
        return partial(
            read_video,
            dlc_meta=dlc_layer_meta(
                session_role=None,
                project_context=None,
            ),
        )

    maybe_install_keypoint_controls_autostart()
    return partial(
        read_video,
        dlc_meta=dlc_layer_meta(
            session_role="video",
            project_context=ctx,
        ),
    )


def get_config_reader(path):
    if isinstance(path, list):
        path = path[0]
    if not (str(path).endswith(".yaml") or is_workspace_manifest(path)):
        return None
    maybe_install_keypoint_controls_autostart()
    return read_config


def get_workspace_table_reader(path):
    """A FreeDLC workspace video's ``labels.parquet`` or ``proposals.parquet``: open its whole folder."""
    if isinstance(path, list):
        path = path[0]
    if not is_workspace_table(path):
        return None
    maybe_install_keypoint_controls_autostart()
    annotation = find_workspace_annotation(path)
    return lambda _: read_workspace_annotation(annotation)


def get_folder_parser(path):
    if not path or not Path(path).is_dir():
        return None
    # a FreeDLC workspace video's annotation folder (or its frames folder)
    annotation = find_workspace_annotation(path)
    if annotation is not None:
        maybe_install_keypoint_controls_autostart()
        return lambda _: read_workspace_annotation(annotation)
    return None  # not ours: napari tries its other readers (raising would stop them)
