from __future__ import annotations

from napari_deeplabcut.core.discovery import infer_annotation_kind_for_file
from napari_deeplabcut.core.models import AnnotationKind


def test_annotation_kind_follows_deeplabcuts_file_names():
    assert infer_annotation_kind_for_file("labeled-data/a/CollectedData_John.h5") == AnnotationKind.GT
    assert infer_annotation_kind_for_file("machinelabels-iter0.csv") == AnnotationKind.MACHINE
    assert infer_annotation_kind_for_file("sources/annotations/clip/labels.parquet") is None
