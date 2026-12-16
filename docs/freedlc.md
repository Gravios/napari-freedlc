# napari-freedlc and FreeDLC

How napari-freedlc works with a FreeDLC workspace video, and what it agrees on with
FreeDLC. The agreement itself (files, columns, locks, commands) is FreeDLC's
[workspace annotation contract](https://github.com/Gravios/FreeDLC/blob/main/docs/workspace_contract.md);
this page is the napari side of it. Both sides keep a copy of the same sample folder
(`src/napari_deeplabcut/_tests/contract_sample/` here, `tests/workspace/contract_sample/`
in FreeDLC), and each side's tests read it, so a change on one side that the other
does not follow fails a test.

napari-freedlc keeps **contract 2** (`core/workspace_contract.py`,
`CONTRACT_VERSION`). FreeDLC's `fdlc annotate` refuses to start a napari-freedlc that
keeps an older one and says to update it.

## Opening a video

Open the video's folder, `<project>/sources/annotations/<video_id>/` (or its
`frames/original/`, or its `labels.parquet`); `fdlc annotate <video_id>` does that
for you. napari shows:

- the frames in `frames/original/`, at original resolution;
- the labels (`labels.parquet`), as the video's labels layer;
- the model's proposals (`proposals.parquet`), as a layer of their own.

Opening the project's `project.toml` with Keypoint controls open lists the project's
videos, with how many frames are extracted and labeled in each, and opens the one you
pick the same way (`ui/video_picker.py`). Without a video picked, `project.toml` gives
only the keypoint schema: a layer with no video behind it, view only, that is refused
on save.

**Switch video…** (Keypoint controls, File menu) replaces the open video with another of
its project's: unsaved edits are saved, discarded or kept (the switch is then
cancelled), the video's layers close, which removes its `.napari.lock`, and the picked
video opens and takes its own lock.

Both keypoint layers have a row for every frame from the start, so their frames line
up with the image layer's even where a frame has no marker yet. A labels file naming
a frame whose image is gone is reported (status bar and log) instead of failing.

## The lock: FreeDLC knows the video is open

While a video's layers are open, its folder holds `.napari.lock` (JSON: pid, host,
start time, `napari-freedlc`, version, contract). It is removed when the video's
last layer closes, and when napari exits. A lock left by a napari that crashed is
ignored by both sides once its process is gone (same computer); a lock written on
another computer always counts.

While the lock is held, FreeDLC commands that would rewrite the labels under napari
refuse and name the lock:

| Command | While the video is open |
|---|---|
| `fdlc import labels` | refused; `--force` imports anyway (see *Saving* below) |
| `fdlc purge --unlabeled-frames` | refused; `--force` purges anyway |
| `fdlc annotate`'s staging migration | skipped for that video |
| `fdlc propose` (also from napari) | allowed: it only writes `proposals.parquet` |

Refused commands exit with code 2. Close the video's layers (or napari) and run the
command again.

If another napari already has the video open when you open it, the viewer says so
(status bar and a notification). Both can edit; for a marker both changed, the one
that saves last keeps its change.

## Saving: what FreeDLC changed is kept

napari remembers the labels it read, per window: two napari windows with the same
video open each remember their own. Saving the labels layer merges, marker by marker
(image, individual, bodypart):

- a marker you changed in napari is written as you left it;
- a marker you did not touch keeps what `labels.parquet` holds now, so labels that
  `fdlc import labels --force`, `fdlc purge --force` or another napari wrote
  meanwhile stay;
- a marker changed on both sides keeps yours.

When the save kept something from the file, the status bar and a message say how
many markers, and how many were changed on both sides. The check before a save
(*Overwrite warning* / *Confirm keypoint deletions*) names only what napari's own edits
overwrite or delete, never markers FreeDLC added that the save keeps; and markers kept
from the file stay kept at every later save, though the open layer does not show them
until the video is opened again (or *File > Reload video frames*). Frames left with no marker are
not written. Frames that now hold labels are dropped from `proposals.parquet`.

Every write is whole: the new file is written next to the old one and then renamed
over it, so a reader never sees half a file. `proposals.parquet` is rewritten under
`proposals.parquet.lock`, which FreeDLC takes too; a lock older than two minutes is
taken as left behind.

## Labeling with FreeDLC from napari

**Label frame with fdlc** (`L`) and **Label all unlabeled frames** (`Shift+L`), in
Keypoint controls, run FreeDLC's model and put its markers into the labels layer, as
one undo step (`ui/fdlc_panel.py`).

Which FreeDLC runs: the one installed in napari's own Python environment first (the
`deeplabcut` package with `workspace/cli.py`), else `fdlc` on `PATH`. Before the first
run, napari asks it `fdlc version --json`. A FreeDLC that does not keep contract 2
(or does not answer) is refused with a message saying which versions were found;
update FreeDLC. The answer is remembered for the session.

How it runs depends on what that FreeDLC offers (`features` in its version answer):

- **`propose-serve`**: napari starts `fdlc propose --serve --project <root>` once per
  project and keeps it running, so the model is loaded once, not on every press. It
  is stopped when napari quits. If it ends on its own, the next press starts it
  again, and the error shows the exit code and the end of its output.
- otherwise, one `fdlc propose <video> --relabel` per press, given the frames on
  stdin (`--images-from -`) when FreeDLC offers `propose-images-from`, else as
  `--image` arguments.

FreeDLC works through the frames in chunks of 8 and writes the proposals after each
chunk. For more than one frame the button shows `Labeling d/t frames…`. **Stop**
ends the run; the proposals of the chunks done so far stay in `proposals.parquet`
and appear in the proposals layer.

Only markers whose likelihood reaches **P ≥** (beside the buttons, 0.6 by default)
are placed. Markers placed below 0.6 are drawn as rings until you move them. Beside
P, the model: the project's latest (re-read if a newer one appears while the server
runs), or any model in its `models/`.

## Point size

Changing **Point size** on a workspace video's keypoint layer keeps it as the
project's default: napari runs `fdlc display --dotsize N --project <root>`, which
writes `[display] dotsize` in `project.toml` (FreeDLC keeps every other table there,
including the ones only napari reads). napari never writes `project.toml` itself. The
status bar says whether the size was kept; an older FreeDLC without `fdlc display`
is named there.

## Checking a setup

`tools/ndlc_diag.py` (run it with the Python napari runs in) prints what is
installed, which fixes are present, which FreeDLC napari would run and its version
answer, and the lock state of a video folder:

```bash
python tools/ndlc_diag.py <project>/sources/annotations/<video_id>
```

Send its output with a bug report.
