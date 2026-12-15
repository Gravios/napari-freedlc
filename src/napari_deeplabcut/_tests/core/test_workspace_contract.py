"""The annotation contract with FreeDLC (core/workspace_contract.py), against the shared sample folder."""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from napari_deeplabcut.core import workspace_annotations as wa
from napari_deeplabcut.core import workspace_contract as wc
from napari_deeplabcut.core.workspace_config import workspace_config_as_dict
from napari_deeplabcut.core.workspace_reader import read_workspace_annotation

SAMPLE = Path(__file__).resolve().parents[1] / "contract_sample"


def _sample(tmp_path) -> wa.WorkspaceAnnotation:
    root = tmp_path / "sample"
    shutil.copytree(SAMPLE, root)
    return wa.WorkspaceAnnotation(root=root.resolve(), video_id="clip")


def _long(rows):
    return pd.DataFrame(rows, columns=wc.LABEL_COLUMNS)


def test_the_values_are_freedlcs():
    # the same as FreeDLC's deeplabcut/workspace/contract.py (contract 2)
    assert wc.CONTRACT_VERSION == 2
    assert (wc.LABELS_FILE, wc.LABELS_RECORD_FILE, wc.PROPOSALS_FILE) == (
        "labels.parquet",
        "labels.toml",
        "proposals.parquet",
    )
    assert wc.LABEL_COLUMNS == ["image", "individual", "bodypart", "x", "y"]
    assert wc.PROPOSAL_COLUMNS == [*wc.LABEL_COLUMNS, "likelihood"]
    assert (wc.SINGLE_INDIVIDUAL, wc.FRAMES_KIND, wc.DEFAULT_PCUTOFF, wc.ANNOTATOR_LOCK) == (
        "single",
        "original",
        0.6,
        ".napari.lock",
    )
    assert wa.LABELS_FILE is wc.LABELS_FILE and wa.SINGLE_INDIVIDUAL is wc.SINGLE_INDIVIDUAL


def test_the_sample_folder_reads_as_freedlc_wrote_it(tmp_path):
    ann = _sample(tmp_path)
    assert [p.name for p in ann.frames()] == ["img0000.png", "img0005.png", "img0010.png"]
    assert wa.read_labels_space(ann) == wa.LabelsSpace()
    labels = wa.read_wide(ann.labels)
    assert list(labels.index.get_level_values(-1)) == ["img0000.png", "img0005.png"]
    proposals = wa.read_wide(ann.proposals)

    def cell(bodypart, coord):
        return proposals.xs((bodypart, coord), level=("bodyparts", "coords"), axis=1).iloc[0, 0]

    assert cell("snout", "likelihood") == 0.95 and np.isnan(cell("paw", "x"))  # below the cutoff: unplaced
    config = workspace_config_as_dict(ann.manifest)
    assert config["bodyparts"] == ["snout", "paw"] and config["dotsize"] == 6
    layers = read_workspace_annotation(ann)
    assert [kind for *_, kind in layers] == ["image", "points", "points"]


def test_the_merge_keeps_changes_made_on_disk_and_writes_napari_s():
    base = _long([("a.png", "single", "snout", 1.0, 1.0), ("b.png", "single", "snout", 2.0, 2.0)])
    disk = _long(
        [
            ("a.png", "single", "snout", 1.0, 1.0),
            ("b.png", "single", "snout", 9.0, 9.0),  # moved on disk
            ("c.png", "single", "snout", 3.0, 3.0),  # imported on disk
        ]
    )
    mine = _long(
        [
            ("a.png", "single", "snout", 5.0, 5.0),  # moved in napari
            ("b.png", "single", "snout", 2.0, 2.0),
            ("c.png", "single", "snout", np.nan, np.nan),  # napari shows the frame, unlabeled
        ]
    )
    merged, (kept, conflicts) = wa.three_way_merge(base, disk, mine)
    got = {r.image: (r.x, r.y) for r in merged.itertuples()}
    assert got == {"a.png": (5.0, 5.0), "b.png": (9.0, 9.0), "c.png": (3.0, 3.0)}
    assert (kept, conflicts) == (2, 0)

    both = _long([("a.png", "single", "snout", 7.0, 7.0), ("b.png", "single", "snout", 2.0, 2.0)])
    merged, (kept, conflicts) = wa.three_way_merge(base, both, mine)
    assert {r.image: r.x for r in merged.itertuples()}["a.png"] == 5.0 and conflicts == 1  # napari's wins

    gone = _long([("a.png", "single", "snout", 1.0, 1.0)])  # b removed on disk (fdlc purge)
    merged, _ = wa.three_way_merge(base, gone, base)
    assert list(merged["image"]) == ["a.png"]

    deleted = _long([("a.png", "single", "snout", np.nan, np.nan), ("b.png", "single", "snout", 2.0, 2.0)])
    merged, _ = wa.three_way_merge(base, base, deleted)  # deleted in napari
    assert list(merged["image"]) == ["b.png"]  # an image with no marker left is not written


def test_a_save_merges_with_what_changed_on_disk_and_notes_it(tmp_path, caplog):
    ann = _sample(tmp_path)
    read_workspace_annotation(ann)  # remembers what napari read
    wa.pop_save_notes()
    disk = pd.read_parquet(ann.labels)
    imported = _long([("img0010.png", "single", "snout", 4.0, 4.0)])
    pd.concat([disk, imported]).to_parquet(ann.labels, index=False)  # fdlc import labels meanwhile
    mine = disk.copy()
    mine.loc[0, "x"] = 7.0
    with caplog.at_level(logging.WARNING):
        wa.write_labels(ann, mine)
    saved = pd.read_parquet(ann.labels)
    assert set(saved["image"]) == {"img0000.png", "img0005.png", "img0010.png"}
    assert saved.loc[(saved["image"] == "img0000.png") & (saved["bodypart"] == "snout"), "x"].item() == 7.0
    assert wa.pop_save_notes() == ["clip: kept 1 marker(s) changed in labels.parquet since napari read it"]
    assert "since napari read it" in caplog.text
    assert not ann.proposals.exists()  # img0010 is labeled now: its proposal is spent
    wa.write_labels(ann, saved)  # the base moved on: nothing to note
    assert wa.pop_save_notes() == []


def test_proposals_are_pruned_under_freedlcs_lock(tmp_path):
    ann = _sample(tmp_path)
    lock = Path(f"{ann.proposals}.lock")
    lock.write_text("held by fdlc propose")
    done = []
    thread = threading.Thread(target=lambda: done.append(wa.prune_proposals(ann, {"img0010.png"})))
    thread.start()
    time.sleep(0.2)
    assert not done and ann.proposals.exists()  # waits
    lock.unlink()
    thread.join(5)
    assert done == [1] and not ann.proposals.exists()


def test_a_newer_freedlc_manifest_is_warned_about_once(tmp_path, caplog):
    ann = _sample(tmp_path)
    ann.labels_record.write_text(ann.labels_record.read_text().replace("schema_version = 1", "schema_version = 9"))
    with caplog.at_level(logging.WARNING):
        wa.read_labels_space(ann)
        wa.read_labels_space(ann)
    assert caplog.text.count("newer FreeDLC (schema version 9") == 1


def test_frames_freedlc_counts_but_napari_cannot_read_are_reported(tmp_path, caplog):
    ann = _sample(tmp_path)
    os.symlink(tmp_path / "unmounted" / "img0020.png", ann.frames_dir / "img0020.png")
    assert ann.missing_frames() == ["img0020.png"] and len(ann.frames()) == 3
    with caplog.at_level(logging.WARNING):
        read_workspace_annotation(ann)
    assert "1 frame(s) cannot be read" in caplog.text and "img0020.png" in caplog.text


def test_the_annotator_lock_is_written_and_released_and_another_napari_s_is_seen(tmp_path):
    ann = _sample(tmp_path)
    lock = wc.AnnotatorLock(ann.dir)
    assert lock.acquire() is None and lock.held
    info = json.loads((ann.dir / wc.ANNOTATOR_LOCK).read_text())
    assert info["pid"] == os.getpid() and info["tool"] == "napari-freedlc" and info["contract"] == 2
    assert wc.other_annotator(ann.dir) is None  # our own
    lock.release()
    assert not (ann.dir / wc.ANNOTATOR_LOCK).exists()

    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (ann.dir / wc.ANNOTATOR_LOCK).write_text(json.dumps({"pid": other.pid, "host": socket.gethostname()}))
        assert wc.AnnotatorLock(ann.dir).acquire()["pid"] == other.pid  # another napari had it first
    finally:
        other.kill()
        other.wait()
    assert wc.other_annotator(ann.dir) is None  # gone: its lock no longer counts


def test_the_labels_and_proposals_layers_have_all_the_video_s_frames(tmp_path):
    # The labels layer used to get only the frames its markers are on, and relied on being
    # fitted to the image's frames later: when that was missed, Label frame with fdlc worked
    # on the labeled frames only.
    ann = _sample(tmp_path)
    frames = [p.name for p in ann.frames()]
    _image, proposals, labels = read_workspace_annotation(ann)
    for _data, props, _ in (proposals, labels):
        assert [Path(p).name for p in props["metadata"]["paths"]] == frames
    assert sorted(set(labels[0][:, 0].astype(int))) == [0, 1]  # img0000, img0005
    assert sorted(set(proposals[0][:, 0].astype(int))) == [2]  # img0010
    wa.write_labels(ann, wa.wide_to_long(wa.read_wide(ann.labels)))
    assert set(pd.read_parquet(ann.labels)["image"]) == {"img0000.png", "img0005.png"}  # no rows of NaN
