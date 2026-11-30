"""Saving a layer opened from a FreeDLC workspace ``project.toml``: refused with an explanation."""

from napari.layers import Points
from qtpy.QtWidgets import QMessageBox

from .utils import _set_or_add_bodypart_xy, _write_minimal_png

MANIFEST = (
    'task = "t"\nbodyparts = ["snout", "tail"]\nexperimenters = ["John"]\nmulti_animal = false\n'
    "individuals = []\nunique_bodyparts = []\nskeleton = []\nschema_version = 1\n"
)


def test_workspace_layer_save_is_refused_with_fdlc_annotate_hint(
    viewer, keypoint_controls, qtbot, tmp_path, monkeypatch, overwrite_confirm
):
    ws = tmp_path / "ws"
    frames = ws / "sources" / "annotations" / "vid" / "frames" / "original"
    frames.mkdir(parents=True)
    for i in range(3):
        _write_minimal_png(frames / f"img{i:03d}.png")
    (ws / "project.toml").write_text(MANIFEST)

    viewer.open(str(ws / "project.toml"), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    viewer.open(sorted(str(p) for p in frames.glob("*.png")), stack=True, plugin="napari")
    qtbot.waitUntil(lambda: len(viewer.layers) >= 2, timeout=10_000)

    points = next(ly for ly in viewer.layers if isinstance(ly, Points))
    _set_or_add_bodypart_xy(points, keypoint_controls.get_layer_store(points), "snout", x=11.0, y=22.0)

    warnings = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *args, **kwargs: warnings.append(args) or QMessageBox.StandardButton.Ok
    )
    before = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    viewer.layers.selection.select_only(points)
    keypoint_controls._save_layers_dialog(selected=True)
    qtbot.wait(100)

    assert warnings and warnings[0][1] == "Cannot save into a FreeDLC workspace"
    assert "fdlc annotate" in warnings[0][2]
    assert sorted(p for p in tmp_path.rglob("*") if p.is_file()) == before  # nothing written
    assert (ws / "project.toml").read_text() == MANIFEST
