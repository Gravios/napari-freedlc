# napari-freedlc - keypoint labeling for FreeDLC workspaces

[![License: LGPL-3.0](https://img.shields.io/badge/License-LGPL%203.0-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0)

napari-freedlc is a [napari](https://napari.org) plugin for labeling the videos of a
[FreeDLC](https://github.com/Gravios/FreeDLC) workspace project with keypoints. It is a
fork of [napari-deeplabcut](https://github.com/DeepLabCut/napari-deeplabcut), the
labeling GUI DeepLabCut ships, reworked around FreeDLC's workspace layout: labels are
kept in the workspace as parquet files, FreeDLC's model can label a frame from inside
napari, and saving keeps what FreeDLC changed while the video was open.

- [docs/freedlc.md](docs/freedlc.md): how napari-freedlc and FreeDLC work together
  (the annotation contract, the lock, saving, labeling with FreeDLC's model)
- FreeDLC's [workspace guide](https://github.com/Gravios/FreeDLC/blob/main/docs/workspace_cli.md)
- [docs/architecture.md](docs/architecture.md): how the code is laid out, for
  contributors
- [ROADMAP.md](ROADMAP.md): where the work stands and what comes next

---

## Installation

Install it from a clone, in the Python environment FreeDLC runs in:

```bash
git clone https://github.com/Gravios/napari-freedlc.git
pip install -e ./napari-freedlc
```

It installs under upstream's package name, `napari-deeplabcut`, as version
`0.4.0+freedlc`. That satisfies the `napari-deeplabcut>=0.4.0` that `FreeDLC[gui]` asks
for, so installing or re-installing FreeDLC keeps it. Only an upgrade
(`pip install -U ...`) replaces it with upstream's PyPI release; run the last line again
if that happens.

It requires Python 3.10 or later, `numpy>=2` (as FreeDLC does), napari 0.10 and Qt 6.

**Qt 6 only.** The plugin runs on PySide6 (installed with it) or PyQt6, version 6.5 or
later. If napari starts on a Qt 5 binding (PyQt5 is still the default of
`napari[all]`), the plugin does not load and says so: start napari with
`QT_API=pyside6` (FreeDLC's `fdlc annotate` does), or remove PyQt5:

```bash
pip uninstall pyqt5 pyqt5-qt5 pyqt5-sip
```

On Linux with X11, Qt 6.5+ needs the `xcb-cursor` system library; without it Qt aborts
with *Could not load the Qt platform plugin "xcb"*:

```bash
sudo apt install libxcb-cursor0
```

**Tracking** (optional): the Tracking controls run the CoTracker3 point tracker, which
needs PyTorch. Install the `tracking` extra; the model is downloaded from PyTorch Hub
on its first run:

```bash
pip install -e "./napari-freedlc[tracking]"
```

---

## Opening

napari-freedlc labels the videos of a FreeDLC workspace project. DeepLabCut's h5 files
and `labeled-data` folders are not read; to bring a DeepLabCut project's labels in,
convert the project with `fdlc migrate`.

- **A workspace video**: `fdlc annotate <video_id> --project <project>` extracts frames
  if needed and opens it. In napari, open its folder,
  `<project>/sources/annotations/<video_id>/` (or its `frames/original/` folder, or its
  `labels.parquet`). This gives the original-resolution frames, the labels layer and,
  when FreeDLC has run a model on the video, the proposals layer. The labels layer is
  the active one, ready to label.
- **A FreeDLC `project.toml`**: with Keypoint controls open, it lists the project's
  videos (frames extracted and labeled for each) and opens the one you pick.
- **A keypoint schema** on its own (a DeepLabCut `config.yaml`, or a `project.toml`
  whose video you did not pick) gives an empty keypoint layer with the project's
  bodyparts, colours and skeleton. It has no video behind it, so it is view only: the
  layer status panel says so, and saving it is refused. Opened while a video's layers
  are open, it offers its bodyparts and colours to them instead.
- **A video file** (`.mp4`, `.mov`, `.avi`): its frames, for viewing and tracking;
  labels are not saved on it.

Keypoint controls open by themselves when a workspace video is opened, or from
**Plugins → napari-freedlc → Keypoint controls**.

**Switch video…** (in Keypoint controls, and in the File menu) moves on to another video
of the same project: it lists the project's videos, starting on the one after the open
video, and the one you pick replaces the open one, so a window holds one video and a
save cannot land in another video's labels. With edits not saved, it asks whether to
save them, discard them or stay; if the save is cancelled, the video stays open.

---

## Labeling

### Mouse

A keypoint layer is labeled without switching modes. The shipped mouse bindings (each
one rebindable, see *Customizing shortcuts*):

| Mouse | Does |
|---|---|
| `Alt` + left click | add the current keypoint there, on top of a marker too (the labeling mode, `M`, applies) |
| left click on a marker | select it (click again on stacked markers: the next one under it); with `Shift`, add it to or take it out of the selection |
| left click elsewhere | clear the selection (as `Escape` does) |
| left drag | selection box: select the markers in it (with `Shift`: add them) |
| right drag on a marker | move it, or the whole selection when it is selected |
| middle click on a marker | delete it and make its keypoint the current one: the next `Alt` + click places it again |
| `Ctrl` + left drag | pan |
| scroll wheel | the keypoint to label next: down for the next, up for the previous |
| `Ctrl` + scroll wheel | zoom, about the cursor |

The marker under the cursor is highlighted, so it is clear which one a click, drag or
middle click will take. A trackpad pinch zooms as in napari, and so does a wheel chord
the scheme has no command for. On macOS either `Ctrl` or `Cmd` pans, and `Alt` is
`Option`. napari's mode keys (`2`/`3`/`4`/`5`) do nothing on keypoint layers, and their
layer controls show no mode buttons.

The status bar says what a click acts on: on the right, the active layer, the keypoint the
next `Alt` + click places (in its colour) and the frame on screen (`clip labels · next: ●
snout · frame 3/20 img0015.png`); in the middle, the mouse scheme's chords as they are
bound now. Markers are drawn as filled discs, 12 pixels across unless the project sets a
size (`[display] dotsize` in `project.toml`, or **Point size** below). A marker you add
takes that size, whichever marker was selected before; changing **Point size** (or the
point size in napari's layer controls) resizes every marker and the ones added after.

> [!NOTE]
> Some Linux desktops (Xfce, Cinnamon, MATE) move windows on `Alt` + drag and keep
> `Alt` + clicks from reaching napari. If `Alt` + click adds nothing, rebind
> *Add the current keypoint* (Customize shortcuts, Mouse) to another chord, or set
> the window manager's move modifier to `Super`.

### Keyboard

The plugin's shipped keys, on keypoint layers unless noted:

| Keys | Does |
|---|---|
| `D` or `Space` / `A` or `Ctrl+Space` | next / previous frame, fast while held (any layer) |
| `Down` or `S` / `Up` or `W` | select the next / previous keypoint |
| `Shift+Right` / `Shift+Left` | the next / previous frame missing a keypoint (partly labeled frames count; wraps) |
| `M` | labeling mode: sequential (keypoint after keypoint), quick (adding a placed keypoint moves it) or loop (one keypoint, frame after frame) |
| `Ctrl+Z` / `Ctrl+Shift+Z` | undo / redo |
| `Ctrl+C` / `Ctrl+V` | copy the selected markers / paste them onto the frame on screen, leaving out keypoints it already has (into the same or another keypoint layer) |
| `Escape` | clear the selection |
| `Delete` | delete the frame on screen from a workspace video's annotation frames (elsewhere: the selected points) |
| `L` / `Shift+L` | **Label frame with fdlc** / **Label all unlabeled frames** (workspace videos; see below) |
| `F` | colour markers by bodypart or by individual (multi-animal layers) |
| `E` | toggle the markers' edge colour (any keypoint layer) |
| `N` | show the marker names while held (any layer) |
| `Ctrl+B` | hide the side panels, or bring them back (any layer; see *Side panels*) |

napari's own keys still work: `Ctrl+A` selects every marker of the layer, `Backspace`
deletes the selected markers, `V` hides or shows the selected layer, and the frame
number beside the frame slider can be typed into to jump to a frame. With Tracking
controls open, `G` / `H` track forward / backward, `K` / `J` to the end / start, and
`I` / `U` step a frame (`NAPARI_DLC_TRACKING_SHORTCUTS_ENABLED=0` turns these off).

> [!TIP]
> **View shortcuts** in Keypoint controls lists the keys as they are bound now.

### Undo

Each edit of the keypoint layers -- an added keypoint, a drag, a deletion, a paste, a
deleted frame, a model's markers -- is a step of the viewer's history: `Ctrl+Z` undoes
the last one, whichever keypoint layer is active, `Ctrl+Shift+Z` redoes it, and both go
to the frame the edit was made on. *Edit > Undo* and *Redo* do the same, from any
layer. Selecting is not an edit. The history keeps the last 200 steps.

### Deleting a frame

`Delete` removes the frame on screen from a FreeDLC workspace video's annotation set,
for frames that are no use for labeling (no animal in view, say). After you confirm,
the frame's image is deleted from `frames/original/` (and `frames/processed/`), its rows
go from `labels.parquet` and `proposals.parquet`, and the frame leaves the open layers;
the video is not touched. Other frames' labels and unsaved edits stay as they are.
`Ctrl+Z` brings the frame back while napari is open; after that it is gone.

### Labeling with FreeDLC's model

For a workspace video, **Label frame with fdlc** in Keypoint controls (`L`) runs
FreeDLC's model on the frame on screen (`fdlc propose --relabel`, in the background; the
model sees the processed frame and its markers are scaled back to original pixels) and
replaces the frame's markers in the labels layer with the model's, as one undo step.
**Label all unlabeled frames** (`Shift+L`) does the same for every frame with no marker yet,
in one run and one undo step. Correct the markers and save.

- Only markers whose likelihood reaches **P ≥** (beside the buttons, 0.6 by default and
  kept between sessions) are placed. Lower it for a model unsure of new animals; 0
  places every marker. Markers placed below 0.6 are drawn as rings until you move
  them. If the model places nothing, the frame is left as it was and a message says so.
- Beside P, the model: the project's latest, or any model in its `models/`
  (`fdlc models --import` brings one from another project).
- FreeDLC is kept running between presses, shows progress, and **Stop** ends a run;
  see [docs/freedlc.md](docs/freedlc.md).

### Customizing shortcuts

**Customize shortcuts…** (next to *View shortcuts* in Keypoint controls) rebinds the
plugin's own commands: click a field and press a key. For the *Mouse* commands, press
the mouse button in the field (holding the modifiers you want), or turn the wheel
there; a mouse command takes only its own kind of chord (a button for the clicks and
drags, the wheel for the wheel ones). A key used twice is tinted red; one that replaces
a napari shortcut on keypoint layers (`S` is napari's select mode, `A` its select-all)
is tinted amber. Only your changes are stored, in Qt's settings, so commands you never
touched follow new defaults. *Save as…* keeps the current keys as a named layout, and
*Export…* / *Import…* move a layout between machines as a small TOML file:

```toml
name = "Left hand"
description = "frames on F and A"

[bindings]
"navigation.next_frame" = ["F"]
"navigation.next_keypoint" = ["Down", "R"]
"mouse.add" = ["Shift+Alt+LeftButton"]
"wheel.zoom" = ["Wheel"]
"wheel.keypoint" = ["Shift+Wheel"]
```

Mouse chords are modifiers (`Ctrl`, `Shift`, `Alt`, `Meta`) and `LeftButton`,
`RightButton`, `MiddleButton` or `Wheel`. The command ids appear as tooltips on the row
labels. napari's own keys (`2`/`3`/`4`, `V`, `Backspace`, ...) are set in napari's
preferences, not here.

---

## Keypoint controls

Beside the labeling buttons, the dock widget holds:

- **the layer status panel**: the video's folder, how many frames are labeled, and
  **Point size** (up to 32). For a workspace video, a changed point size is kept as the
  project's default (`fdlc display --dotsize`);
- **Warn on overwrite**: ask before a save moves or deletes markers that are in the file;
- **Show trails**: each marker's path over time in the viewer; trails follow your edits
  (moves, additions, deletions, undo);
- **Show trajectories**: a plot of the markers' coordinates over time, in a dock of its own;
- **Show color scheme**: the colours in use, by bodypart or individual;
- **Show skeleton**: join the markers on the frame shown by the project's skeleton, so
  swapped markers show as crossed lines;
- **Switch video…**: close the video and open another of the project's (see *Opening*);
- **View shortcuts** and **Customize shortcuts…**.

A marker's colour and size can be set per bodypart: `bodypart_colors` and
`bodypart_sizes` in a DeepLabCut `config.yaml`, or the `[display.bodyparts]` table of a
workspace's `project.toml`. Colours apply when markers are coloured by bodypart;
multi-animal layers colour by individual, so there only the sizes apply.

**File > Reload video frames** opens a workspace video again with the frames
`fdlc extract` added since (save the labels first); the frame on screen stays.

### Side panels

The panels on each side of the frames collapse to a strip one button wide, so the frames
get the window. The left side holds napari's layer controls and layer list, the right
side Keypoint controls and other plugins' panels. Each strip keeps that side's most used
buttons, with icons:

- **left**: select the layer above / below, hide or show the active layer, delete the
  selected layers;
- **right**: the keypoint to place next (its colour; a click moves on to the next one),
  **Label frame with fdlc**, **Label all unlabeled frames**, **Stop**, **Switch video…**,
  save, undo, redo, **Show trails**, **Show skeleton** and **View shortcuts**.

A strip button does what the panel's button does and is enabled, shown and checked as it
is (Stop shows only while FreeDLC runs, the fdlc buttons only for a workspace video);
hover over it for what it does. The strip's top button brings the side back.

Each side's top panel has a collapse button in its title bar, at the outer corner: top
left on the left side, top right on the right. **View > Hide left panels** and **Hide
right panels** do the same, and `Ctrl+B` collapses both sides, or brings back what it
collapsed. A side comes back as it was:
panels closed before stay closed, and floating panels are left alone.

The panels start collapsed. If you leave both sides shown, the next start shows them;
collapse either side again and the next start collapses both.

---

## Saving

Select the labels layer and press `Ctrl+S` (**File → Save Selected Layer(s)...**).

- **The labels layer** is written into the video's `labels.parquet` (original pixels,
  with a `labels.toml` saying so), merged with what FreeDLC changed in the file since
  napari opened it: what you changed is written as you left it, the rest keeps what the
  file holds ([docs/freedlc.md](docs/freedlc.md)). If the save would move or delete
  markers that are in the file, it asks first; uncheck **Warn on overwrite** to skip
  the question.
- **The proposals layer**: saving it accepts its markers as the video's labels, and the
  frames that now hold labels leave `proposals.parquet`.
- **A keypoint schema layer** (no video behind it) is refused, with a message saying why.
- **Any other layer** (a tracking result, a layer of another plugin) is saved with
  napari's own writers, to a file you pick.

---

## Tracking controls

**Plugins → napari-freedlc → Tracking controls** (with the `tracking` extra installed)
tracks the selected markers through the video with CoTracker3: pick the keypoint layer
and the video, set a reference frame and a range, and track forward, backward or both
ways. The tracked markers go to a layer of their own; **Merge tracked points** copies
them into a keypoint layer, and **Delete selected points in future frames** clears a
track that went wrong.

---

## Settings

Kept between sessions (Qt settings): **P ≥**, **Warn on overwrite**, whether the side
panels start collapsed, the shortcut changes and layouts.

Environment variables:

| Variable | Default | Does |
|---|---|---|
| `NAPARI_DLC_TRACKING_SHORTCUTS_ENABLED` | `1` | `0` turns off the Tracking controls' keys |
| `NAPARI_DLC_VIDEO_READER_MIN_CHUNK_SIZE` | `8` | fewest frames a video file is read in at a time; lower it with very little RAM |
| `NAPARI_DLC_VIDEO_READER_CHUNK_TARGET_MB` | `256` | memory a chunk of a video file aims at; lower it with very little RAM |
| `NAPARI_DLC_LOG_TIMING` | unset | `1` logs how long loading, refreshing and saving take (at DEBUG level) |
| `NAPARI_DLC_DISPLAY_HINT` | `1` | `0` hides the note shown when napari draws over SSH X forwarding |

---

## Getting help

- **Help → Generate napari-dlc log** shows the plugin's recent log, to attach to a report.
- `python tools/ndlc_diag.py <project>/sources/annotations/<video_id>` (with the Python
  napari runs in) prints what is installed, which FreeDLC napari would run, and the
  video's lock state.
- `python tools/launch_napari_debug.py` starts napari with verbose logging and crash
  diagnostics, for crashes in Qt.
- **Over SSH X forwarding** (`ssh -X`, through a jump host too) every frame napari draws
  goes back over the network, so the viewer lags and a click can need repeating; napari
  says so once when it starts that way. A remote desktop session on the machine napari
  runs on (ThinLinc, VNC, x2go) or VirtualGL (`vglconnect`, `vglrun`) draws it there
  instead.

Report problems at
[Gravios/napari-freedlc issues](https://github.com/Gravios/napari-freedlc/issues), with
the log or the diagnostics output and, if you can, the steps that lead to it.

---

## Development

```bash
pip install -e ".[dev]"
pre-commit install
```

Run the tests with pytest (`pytest-xdist` and `pytest-timeout` speed them up and keep
a hung GUI test from stalling the run; on a machine without a display, run them under
`xvfb-run`):

```bash
QT_API=pyside6 python -m pytest src/napari_deeplabcut/_tests
```

- [docs/architecture.md](docs/architecture.md) describes the module layers, the layer
  lifecycle, per-viewer state, layer metadata and error handling;
  `_tests/test_architecture.py` enforces them.
- `tools/ast_audit.py` measures the package (size, complexity, import cycles, broad
  exception handlers, metadata keys, unused code) and writes a JSON report.
- The annotation contract sample, `_tests/contract_sample/`, is shared with FreeDLC:
  change it on both sides together.

## Differences from upstream napari-deeplabcut

- Opens FreeDLC workspace videos, their labels and the model's proposals, and saves
  into the workspace (parquet), merging with what FreeDLC changed meanwhile; holds a
  lock FreeDLC honours while a video is open.
- Labels frames with FreeDLC's model from napari.
- Reads a workspace `project.toml` (keypoint schema, `[display]` table) and offers its
  videos.
- No h5 files, `labeled-data` folders, machine-label refinement or crop panel.
- One mouse scheme instead of napari's modes on keypoint layers; undo and redo;
  copy and paste; rebindable keys and mouse chords, saved as layouts.
- Per-bodypart colours and sizes; colormaps with many colours are sampled across their
  range; names shown while `N` is held; the skeleton overlay.
- A per-viewer bus of typed events between napari and the widgets.
- Qt 6 and napari 0.10 only.

## License

Distributed under the terms of the [LGPL-3.0](https://www.gnu.org/licenses/lgpl-3.0).

## Acknowledgements

napari-freedlc builds on [napari-deeplabcut](https://github.com/DeepLabCut/napari-deeplabcut)
by the DeepLabCut team, which was generated with
[Cookiecutter](https://github.com/audreyr/cookiecutter) using
[@napari](https://github.com/napari)'s
[cookiecutter-napari-plugin](https://github.com/napari/cookiecutter-napari-plugin)
template, and whose initial development the Chan Zuckerberg Initiative (CZI) funded.
