"""compute_label_progress: the vectorised version gives what the per-point loop gave."""

from __future__ import annotations

import time

import numpy as np
import pytest
from napari.layers import Points

from napari_deeplabcut.config.models import DLCHeaderModel
from napari_deeplabcut.core.layers import (
    _iter_labeled_slots,
    compute_label_progress,
    infer_observed_bodypart_names,
    infer_observed_individual_names,
    populate_keypoint_layer_properties,
)


def _reference_details(layer, frame_count):
    """The per-point loop compute_label_progress used before (kept verbatim as the oracle)."""
    slots = set(_iter_labeled_slots(layer) or [])
    observed_labels = infer_observed_bodypart_names(layer)
    observed_ids = infer_observed_individual_names(layer)
    expected_ids = observed_ids if observed_ids else [""]
    expected_pairs = {(id_text, label) for id_text in expected_ids for label in observed_labels}
    expected_per_frame = len(expected_pairs)
    frame_to_pairs: dict[int, set[tuple[str, str]]] = {}
    for frame, id_text, label in slots:
        frame_to_pairs.setdefault(frame, set()).add((id_text, label))
    frame_slot_counts = {frame: len(pairs) for frame, pairs in frame_to_pairs.items()}
    completed_frames = 0
    incomplete_frames = []
    by_individual = {id_text: 0 for id_text in expected_ids}
    missing_points = {id_text: 0 for id_text in expected_ids}
    if frame_count > 0 and expected_per_frame > 0:
        for frame in range(frame_count):
            present = frame_to_pairs.get(frame, set())
            if frame_slot_counts.get(frame, 0) >= expected_per_frame:
                completed_frames += 1
                continue
            incomplete_frames.append(frame)
            missing_by_individual: dict[str, int] = {}
            for id_text, _label in expected_pairs - present:
                missing_by_individual[id_text] = missing_by_individual.get(id_text, 0) + 1
            for id_text, count in missing_by_individual.items():
                by_individual[id_text] = by_individual.get(id_text, 0) + 1
                missing_points[id_text] = missing_points.get(id_text, 0) + count
    return completed_frames, tuple(incomplete_frames), by_individual, missing_points


def _layer(rng, *, individuals, bodyparts, n_frames, fill):
    multi = individuals != [""]
    config = {"scorer": "me", "multianimalproject": multi}
    if multi:
        config.update(individuals=individuals, multianimalbodyparts=bodyparts, uniquebodyparts=[])
    else:
        config.update(bodyparts=bodyparts)
    header = DLCHeaderModel.from_config(config)
    rows = [(f, i, b) for f in range(n_frames) for i in individuals for b in bodyparts if rng.random() < fill]
    rows += [rows[k] for k in rng.integers(0, len(rows), size=len(rows) // 10)] if rows else []  # duplicates
    rows += [(n_frames + 3, individuals[0], bodyparts[0]), (-1, individuals[0], bodyparts[0])]  # out of range
    frames = np.array([r[0] for r in rows], dtype=float) + rng.random(len(rows)) * 0.4  # non-integer frames
    ids = [r[1] for r in rows]
    if individuals != [""]:
        ids = [("" if rng.random() < 0.05 else v) for v in ids]  # some points with no id
    labels = [r[2] for r in rows]
    labels = [("" if rng.random() < 0.03 else v) for v in labels]  # some unlabeled points
    props = populate_keypoint_layer_properties(header, labels=labels, ids=ids, likelihood=np.ones(len(rows)))
    data = np.c_[frames, rng.random((len(rows), 2)) * 100]
    return Points(data, properties=props["properties"], metadata=props["metadata"])


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("individuals", [[""], ["mouse1", "mouse2", "mouse3"]])
def test_vectorised_progress_matches_the_loop(seed, individuals):
    rng = np.random.default_rng(seed)
    n_frames = 30
    layer = _layer(rng, individuals=individuals, bodyparts=["a", "b", "c", "d"], n_frames=n_frames, fill=0.8)
    for frame_count in (n_frames, n_frames // 2, n_frames + 5):
        got = compute_label_progress(layer, fallback_n_frames=frame_count)
        completed, incomplete, by_individual, missing = _reference_details(layer, frame_count)
        assert got.completed_frames == completed
        assert got.incomplete_frames == incomplete
        assert got.incomplete_frames_by_individual == by_individual
        assert got.missing_points_by_individual == missing


def test_progress_of_an_empty_layer():
    layer = Points(np.empty((0, 3)), properties={"label": np.array([], dtype=object), "id": np.array([], dtype=object)})
    got = compute_label_progress(layer, fallback_n_frames=10)
    assert got.completed_frames == 0 and got.incomplete_frames == () and got.incomplete_frames_by_individual == {"": 0}


def test_progress_of_a_whole_video_of_predictions_is_fast():
    rng = np.random.default_rng(0)
    bodyparts = [f"bp{i}" for i in range(20)]
    layer = _layer(rng, individuals=[""], bodyparts=bodyparts, n_frames=20_000, fill=0.99)  # ~400k points
    start = time.perf_counter()
    got = compute_label_progress(layer, fallback_n_frames=20_000)
    elapsed = time.perf_counter() - start
    assert got.completed_frames + len(got.incomplete_frames) == 20_000
    assert elapsed < 1.0, f"{elapsed:.2f} s"  # the loop took ~1 s here
