"""What kind of DeepLabCut annotation a file holds, from its name.

DeepLabCut names its ground-truth tables ``CollectedData*`` and its machine labels
``machinelabels*``. The plugin no longer reads those files (labels live in FreeDLC
workspace videos), but layer metadata written from them still names them.
"""

from __future__ import annotations

from pathlib import Path

from napari_deeplabcut.core.models import AnnotationKind


def infer_annotation_kind_for_file(file_path: str | Path) -> AnnotationKind | None:
    """GT for ``CollectedData*``, MACHINE for ``machinelabels*``, else None."""
    low = Path(file_path).stem.lower()
    if low.startswith("collecteddata"):
        return AnnotationKind.GT
    if low.startswith("machinelabels"):
        return AnnotationKind.MACHINE
    return None
