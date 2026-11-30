"""Which layers tracked points can be merged into (core/layer_lifecycle/manager.py)."""

from __future__ import annotations

import numpy as np
import pytest
from napari.layers import Points

from napari_deeplabcut.events import unwrap
from napari_deeplabcut.tracking.core.data import build_tracking_result_metadata

from ..workspace_utils import FRAMES, labels_long, make_workspace


@pytest.fixture
def layers(viewer, keypoint_controls, qtbot, tmp_path):
    """A managed keypoint layer, two tracking results (one from it) and a plain Points layer."""
    viewer.open(str(make_workspace(tmp_path, labels=labels_long(FRAMES[:1]))), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    labels = unwrap(next(ly for ly in viewer.layers if ly.name == "clip-01 labels"))

    def tracked(name, source):
        md = build_tracking_result_metadata({}, tracker_name="t", source_layer_name=source, query_frame=0)
        return unwrap(viewer.add_points(np.array([[0.0, 1.0, 1.0]]), metadata=md, name=name))

    from_labels = tracked("from labels", labels.name)
    from_elsewhere = tracked("from elsewhere", "gone")
    plain = unwrap(viewer.add_points(np.array([[0.0, 2.0, 2.0]]), name="plain"))
    return keypoint_controls.layer_manager, labels, from_labels, from_elsewhere, plain


def test_mergeable_layers_are_managed_keypoint_layers_then_tracking_results(viewer, layers):
    manager, labels, from_labels, from_elsewhere, plain = layers
    assert list(manager.iter_mergeable_dlc_points_layers(managed_only=True)) == [labels]
    everything = list(manager.iter_mergeable_dlc_points_layers())
    assert everything[0] is labels and set(map(id, everything)) == {id(labels), id(from_labels), id(from_elsewhere)}
    assert plain not in everything  # no DLC header
    assert [ly.name for ly in manager.iter_tracking_result_layers()] == ["from labels", "from elsewhere"]

    assert not manager.is_mergeable_dlc_points_layer(None)
    assert not manager.is_mergeable_dlc_points_layer(from_labels, require_managed=True)
    viewer.layers.remove(next(ly for ly in viewer.layers if unwrap(ly) is labels))
    assert labels not in list(manager.iter_mergeable_dlc_points_layers())


def test_the_suggested_target_is_the_source_then_the_active_then_the_first(viewer, layers):
    manager, labels, from_labels, from_elsewhere, _plain = layers
    viewer.layers.selection.active = from_elsewhere
    assert manager.suggest_merge_target(from_labels) is labels  # the layer it was tracked from
    assert manager.suggest_merge_target(None) is None

    viewer.layers.selection.active = from_labels
    assert manager.suggest_merge_target(from_elsewhere) is from_labels  # the active one
    viewer.layers.selection.active = from_elsewhere
    assert manager.suggest_merge_target(from_elsewhere) is labels  # the first managed one
    viewer.layers.remove(next(ly for ly in viewer.layers if unwrap(ly) is labels))
    assert manager.suggest_merge_target(from_elsewhere) is from_labels  # the first live one
    assert manager.tracking_result_source_layer_name(from_elsewhere) == "gone"
