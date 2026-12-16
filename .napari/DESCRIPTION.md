# napari-freedlc

Keypoint labeling for [FreeDLC](https://github.com/Gravios/FreeDLC) workspace projects,
forked from [napari-deeplabcut](https://github.com/DeepLabCut/napari-deeplabcut).

## What it does

- Opens a FreeDLC workspace video's annotation folder: the original-resolution frames,
  the labels (`labels.parquet`) and a model's proposals (`proposals.parquet`).
- Labels without switching modes: `Alt` + click adds a keypoint, right drag moves,
  middle click deletes; undo and redo, copy and paste, rebindable keys and mouse chords.
- Runs FreeDLC's model on the frame on screen (**Label frame with fdlc**) and puts its
  markers into the labels layer for you to correct.
- Saves into the workspace, keeping what FreeDLC changed in the file meanwhile.
- Optionally tracks markers through a video with CoTracker3 (Tracking controls).

## Supported data

- A workspace video's folder, `<project>/sources/annotations/<video_id>/`, its
  `frames/original/` folder, or its `labels.parquet` / `proposals.parquet`.
- A workspace `project.toml` (keypoint schema; lists the project's videos) or a
  DeepLabCut `config.yaml` (keypoint schema).
- Video files (`.mp4`, `.mov`, `.avi`), for viewing and tracking.

DeepLabCut h5 label files are not read; `fdlc migrate` converts a DeepLabCut project.

## Installation

Install from a clone (`pip install -e ./napari-freedlc`); requires napari 0.10, Qt 6
(PySide6 or PyQt6 6.5+) and `numpy>=2`. See the
[README](https://github.com/Gravios/napari-freedlc#readme).

## Getting help

File an issue at https://github.com/Gravios/napari-freedlc/issues, with the output of
**Help → Generate napari-dlc log** or `tools/ndlc_diag.py`.
