"""utils/files.py: writing a file whole."""

from __future__ import annotations

import pytest

from napari_deeplabcut.utils.files import write_whole


def test_a_file_is_replaced_whole(tmp_path):
    path = tmp_path / "sub" / "labels.csv"
    write_whole(path, lambda partial: partial.write_text("new"))
    assert path.read_text() == "new" and [p.name for p in path.parent.iterdir()] == ["labels.csv"]


def test_a_failed_write_leaves_the_file_and_no_leftover(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("old")

    def fail(partial):
        partial.write_text("half")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        write_whole(path, fail)
    assert path.read_text() == "old" and [p.name for p in tmp_path.iterdir()] == ["labels.csv"]
