"""Build small FreeDLC workspace projects on disk, as FreeDLC lays them out, for tests.

The plugin does not depend on FreeDLC, so the files are written directly: a
``project.toml``, the registered videos' records, and one video's annotation folder
(``frames/original/`` PNGs, ``labels.parquet`` + ``labels.toml``, ``proposals.parquet``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from skimage.io import imsave

BODYPARTS = ["snout", "paw", "tail"]
INDIVIDUALS = ["mouse1", "mouse2"]
VIDEO_ID = "clip-01"
FRAME_SHAPE = (48, 64)  # height, width
FRAMES = [f"img{i:04d}.png" for i in (2, 7, 12, 17, 22, 27)]


def write_manifest(root: Path, *, multi: bool = False, unique: tuple[str, ...] = ()) -> Path:
    individuals = "[" + ", ".join(f'"{i}"' for i in INDIVIDUALS) + "]" if multi else "[]"
    text = (
        'task = "reach"\n'
        "bodyparts = [" + ", ".join(f'"{b}"' for b in BODYPARTS) + "]\n"
        'experimenters = ["gravio"]\n'
        f"multi_animal = {'true' if multi else 'false'}\n"
        f"individuals = {individuals}\n"
        "unique_bodyparts = [" + ", ".join(f'"{u}"' for u in unique) + "]\n"
        "skeleton = []\nschema_version = 1\n"
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / "project.toml"
    path.write_text(text)
    return path


def write_video_record(root: Path, kind: str, width: int, height: int, video_id: str = VIDEO_ID) -> None:
    folder = root / "sources" / "videos" / kind
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{video_id}.toml").write_text(f'video_id = "{video_id}"\nwidth = {width}\nheight = {height}\n')


def labels_long(images, individuals=("single",), bodyparts=BODYPARTS, *, likelihood=None) -> pd.DataFrame:
    """Long-form labels with a distinct position per image, individual and bodypart."""
    rows = []
    for i, image in enumerate(images):
        for k, individual in enumerate(individuals):
            for j, bodypart in enumerate(bodyparts):
                row = {
                    "image": image,
                    "individual": individual,
                    "bodypart": bodypart,
                    "x": 10.0 + 10 * j + 3 * k,
                    "y": 8.0 + 5 * j + 2 * i,
                }
                if likelihood is not None:
                    row["likelihood"] = likelihood
                rows.append(row)
    return pd.DataFrame(rows)


def make_workspace(
    tmp_path: Path,
    *,
    multi: bool = False,
    unique: tuple[str, ...] = (),
    labels: pd.DataFrame | None = None,
    labels_toml: str | None = 'space = "original"\nscale_x = 1.0\nscale_y = 1.0\n',
    proposals: pd.DataFrame | None = None,
) -> Path:
    """A workspace with one video and its frames; returns the video's annotation folder."""
    root = tmp_path / "ws"
    write_manifest(root, multi=multi, unique=unique)
    write_video_record(root, "original", FRAME_SHAPE[1], FRAME_SHAPE[0])
    annotation = root / "sources" / "annotations" / VIDEO_ID
    frames = annotation / "frames" / "original"
    frames.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in FRAMES:
        imsave(frames / name, rng.integers(0, 255, (*FRAME_SHAPE, 3), dtype=np.uint8), check_contrast=False)
    if labels is not None:
        labels.to_parquet(annotation / "labels.parquet", index=False)
        if labels_toml is not None:
            (annotation / "labels.toml").write_text(f'video_id = "{VIDEO_ID}"\n{labels_toml}schema_version = 1\n')
    if proposals is not None:
        proposals.to_parquet(annotation / "proposals.parquet", index=False)
    return annotation


def placed(path: Path) -> pd.DataFrame:
    """The placed markers of a long-form parquet, indexed (image, individual, bodypart)."""
    long = pd.read_parquet(path)
    return long.dropna(subset=["x", "y"]).set_index(["image", "individual", "bodypart"]).sort_index()
