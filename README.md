# napari-deeplabcut - Keypoint annotation tool for pose estimation

<img src="https://images.squarespace-cdn.com/content/v1/57f6d51c9f74566f55ecf271/1d409ffe-c9f4-47e1-bde2-3010c1c40455/naparidlc.png?format=750w" width="450" title="napari-deeplabcut" alt="napari+deeplabcut" align="right" vspace="80">

[📚 Plugin Documentation](https://deeplabcut.github.io/DeepLabCut/docs/gui/napari_GUI.html) |
[🛠️ DeepLabCut Installation](https://deeplabcut.github.io/DeepLabCut/docs/installation.html) |
[🌎 DeepLabCut Home Page](https://www.deeplabcut.org) |

[![License: LGPL-3.0](https://img.shields.io/badge/License-LGPL%203.0-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0)
[![PyPI](https://img.shields.io/pypi/v/napari-deeplabcut.svg?color=green)](https://pypi.org/project/napari-deeplabcut)
[![Python Version](https://img.shields.io/pypi/pyversions/napari-deeplabcut.svg?color=green)](https://python.org)
[![tests](https://github.com/DeepLabCut/napari-deeplabcut/actions/workflows/test_and_deploy.yml/badge.svg?branch=main)](https://github.com/DeepLabCut/napari-deeplabcut/actions/workflows/test_and_deploy.yml)
[![codecov](https://codecov.io/gh/DeepLabCut/napari-deeplabcut/branch/main/graph/badge.svg)](https://codecov.io/gh/DeepLabCut/napari-deeplabcut)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/napari-deeplabcut)](https://napari-hub.org/plugins/napari-deeplabcut)

A napari plugin for keypoint annotation. This fork, napari-freedlc, labels FreeDLC
workspace videos (below); upstream napari-deeplabcut is the one DeepLabCut ships.

---

## napari-freedlc

This repository is **napari-freedlc**, the fork of napari-deeplabcut used by
[FreeDLC](https://github.com/Gravios/FreeDLC); see FreeDLC's
[workspace guide](https://github.com/Gravios/FreeDLC/blob/main/docs/workspace_cli.md), and
[docs/freedlc.md](docs/freedlc.md) for how the two work together: the annotation
contract, the lock FreeDLC honours while a video is open, saving that keeps FreeDLC's
changes, labeling with FreeDLC's model from napari, and `tools/ndlc_diag.py` for a bug
report.
Differences from upstream:

- it opens a FreeDLC workspace video directly: open the video's folder,
  `<project>/sources/annotations/<video_id>/` (or its `frames/original/`, or its
  `labels.parquet`), and napari shows the original-resolution frames, the labels
  and, as a layer of their own, a model's proposed markers. Saving the labels writes
  `labels.parquet` in original pixels with a `labels.toml` saying so; saving the
  proposals layer accepts them into the labels and drops the frames labeled then
  from `proposals.parquet` (`core/workspace_annotations.py`). `fdlc annotate`
  extracts frames and opens the same folder;
- for a workspace video, **Label frame with fdlc** in Keypoint controls (`Shift+L`) runs
  FreeDLC's latest model on the frame on screen (`fdlc propose --relabel`, in the
  background; the model sees the processed frame and its markers are scaled back to
  the original pixels) and replaces the frame's markers in the labels layer with the
  model's, as one undo step. Only markers whose likelihood reaches **P ≥** (beside
  the button, 0.6 by default and kept between sessions; `--pcutoff`) are placed;
  lower it for a model unsure of new animals, 0 places every marker. Markers placed
  below 0.6 (only there because P was lowered) are drawn as rings until you move them
  (`core/unsure_markers.py`). If the model places nothing, the frame is left as it was
  and a message says so. Beside P, the model: the project's latest, or any model in
  its `models/` (`--model-id`; `fdlc models --import` brings one from another
  project). **Label all unlabeled frames** does the same for every frame with no
  marker yet, in one run and one undo step. Correct them and save
  (`ui/fdlc_panel.py`; FreeDLC is kept running between runs, shows progress and can be
  stopped -- see [docs/freedlc.md](docs/freedlc.md));
- it reads a workspace `project.toml` for the keypoint schema
  (`core/workspace_config.py`), including its `[display]` table. `project.toml` on
  its own names no video, so a layer opened from it alone is refused on save;
- it names dangling frame links instead of reporting "no images";
- a marker's color and size can be set per bodypart, from `bodypart_colors` and
  `bodypart_sizes` in the config, or the `[display.bodyparts]` table of a
  workspace's `project.toml`. Colors
  apply when markers are colored by bodypart; multi-animal layers color by
  individual, so there only the sizes apply;
- a colormap listing more than 32 colors (viridis, ...) is sampled across its
  range instead of taking its first entries, which were nearly identical;
- holding **N** shows the marker names;
- keypoint layers are labeled with one mouse scheme instead of napari's modes:
  Alt + left click adds, left click selects (or clears the selection), left drag
  selects with a box, right drag moves, middle click deletes and makes that keypoint
  the one to place next, the wheel picks the keypoint to label, Ctrl + wheel zooms,
  Ctrl + left drag pans (`ui/mouse_scheme.py`; see *Tools and shortcuts*). napari's
  add, select and transform modes are not used on keypoint layers, and their layer
  controls have no mode buttons;
- edits of the keypoint layers can be undone and redone (`Ctrl+Z`, `Ctrl+Shift+Z`,
  or *Edit > Undo* / *Redo*; `core/edit_history.py`, `ui/edit_menu.py`);
- for a workspace video, `Delete` removes the frame on screen from the annotation
  set: its extracted image is deleted, with any labels or proposals on it, after
  asking (`ui/frame_removal.py`). For frames extraction picked that show no animal;
- events go through a per-viewer bus of typed events (`napari_deeplabcut/events`):
  one adapter listens to napari, and widgets subscribe with lifetimes tied to
  themselves (see [ROADMAP.md](ROADMAP.md));
- the plugin's shortcuts can be rebound (**Customize shortcuts…** in Keypoint
  controls), saved as named layouts, and shared as `.toml` files (see below) --
  the mouse buttons and the wheel too, as in neurosuite-3's klusters;
- it requires `numpy>=2` (as FreeDLC does), napari 0.10, and Qt 6 (see below).

Install it from a clone. It installs under the same package name,
`napari-deeplabcut`, as version `0.4.0+freedlc`, which satisfies the
`napari-deeplabcut>=0.4.0` that `FreeDLC[gui]` asks for, so installing or
re-installing FreeDLC keeps it:

```bash
git clone https://github.com/Gravios/napari-freedlc.git
pip install -e ./napari-freedlc
```

Only an upgrade (`pip install -U ...`) would replace it with the newer PyPI
release (0.4.0); run the last line again if that happens.

**Qt 6 only.** The plugin runs on PySide6 (installed with it) or PyQt6, version
6.5 or later. If napari starts on a Qt 5 binding (PyQt5 is still the default of
`napari[all]`), the plugin does not load and says so: start napari with
`QT_API=pyside6` (FreeDLC's `fdlc annotate` does), or remove PyQt5:

```bash
pip uninstall pyqt5 pyqt5-qt5 pyqt5-sip
```

On Linux with X11, Qt 6.5+ needs the `xcb-cursor` system library; without it Qt
aborts with *Could not load the Qt platform plugin "xcb"*:

```bash
sudo apt install libxcb-cursor0
```

With both PySide6 and PyQt6 installed, the tests run on the binding `qtpy` picks
(set `QT_API` to choose).

The upstream instructions below install the PyPI release instead.

---

## Installation

The instructions in this section are upstream's: they install napari-deeplabcut from
PyPI (which `DeepLabCut[gui]` includes), not this fork; see above for napari-freedlc.

### Standard install

Using `pip` (e.g. in a `conda` environment):

```bash
pip install napari-deeplabcut
```

Using `uv`:

```bash
uv venv -p 3.12 # create a new virtual environment with Python 3.12
source .venv/bin/activate # activate the virtual environment. Use the relevant command for your OS/shell if different.
uv pip install napari-deeplabcut
```

> [!NOTE]
> A conda environment or uv venv is not strictly required. Please use your preferred package manager!

### Latest development version

Using `pip`:

```bash
pip install git+https://github.com/DeepLabCut/napari-deeplabcut.git
```

---

## Usage

napari-freedlc labels the videos of a [FreeDLC](https://github.com/Gravios/FreeDLC)
workspace project. Its labels are kept in the workspace, as parquet files
(`docs/freedlc.md`); DeepLabCut's h5 files and `labeled-data` folders are not read.
To bring a DeepLabCut project's labels in, convert the project with `fdlc migrate`.

### Opening

- **A workspace video**: `fdlc annotate <video_id> --project <project>` extracts frames
  if needed and opens it. In napari, open its folder,
  `<project>/sources/annotations/<video_id>/` (or its `frames/original/` folder, or its
  `labels.parquet`). This gives the frames, the labels layer and, when FreeDLC has run
  a model on the video, the proposals layer.
- **A FreeDLC `project.toml`**: with Keypoint controls open, it lists the project's
  videos (frames extracted and labeled for each) and opens the one you pick.
- **A keypoint schema** on its own (a DeepLabCut `config.yaml`, or a `project.toml`
  whose video you did not pick) gives an empty keypoint layer with the project's
  bodyparts, colours and skeleton. It has no video behind it, so it is view only: the
  layer status panel says so, and saving it is refused.
- **A video file**: its frames, for viewing and tracking; labels are not saved on it.

Keypoint controls open by themselves when a workspace video is opened, or from
**Plugins → napari-freedlc: Keypoint controls**.

---

## Tools and shortcuts

A keypoint layer is labeled without switching modes. The shipped mouse bindings
(each one rebindable, below):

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
| `Ctrl` + scroll wheel | zoom, about the cursor (napari scrolls frames with it on other layers; `D` or `Space` / `A` or `Ctrl` + `Space` step frames here) |

The marker under the cursor is highlighted, so it is clear which one a click, drag
or middle click will take. A trackpad pinch zooms as in napari, and so does a wheel
chord the scheme has no command for. On macOS either `Ctrl` or `Cmd` pans, and `Alt` is
`Option`. napari's mode keys (`2`/`3`/`4`/`5`) do nothing on keypoint layers: the
layer stays in this scheme, and its layer controls show no mode buttons. A workspace
video opens with its labels layer active (over its proposals), ready to label.

> [!NOTE]
> Some Linux desktops (Xfce, Cinnamon, MATE) move windows on `Alt` + drag and keep
> `Alt` + clicks from reaching napari. If `Alt` + click adds nothing, rebind
> *Add the current keypoint* (Customize shortcuts, Mouse) to another chord, or set
> the window manager's move modifier to `Super`.

Each edit of the keypoint layers -- an added keypoint, a drag, a deletion, a paste,
a deleted frame -- is a step of the viewer's history: `Ctrl+Z` undoes the last one,
whichever keypoint layer is active, `Ctrl+Shift+Z` redoes it, and both go to the
frame the edit was made on. *Edit > Undo* and *Redo* do the same, from any layer. Selecting is not an edit. The history keeps the last
200 steps.

`Delete` removes the frame on screen from a FreeDLC workspace video's annotation
set, for frames that are no use for labeling (no animal in view, say). After you
confirm, the frame's image is deleted from `frames/original/` (and
`frames/processed/`), its rows go from `labels.parquet` and `proposals.parquet`, and
the frame leaves the open layers; the video is not touched. Other frames' labels and
unsaved edits stay as they are. `Ctrl+Z` brings the frame back while napari is open;
after that it is gone. On other keypoint layers `Delete` deletes the selected points.

- `Ctrl+Z` / `Ctrl+Shift+Z`: undo / redo
- `Ctrl+C` / `Ctrl+V`: copy the selected markers / paste them onto the frame on screen,
  leaving out keypoints the frame already has (into the same or another keypoint layer)
- `Escape`: clear the selection

- `Ctrl+A`: select all markers of the layer (`Shift+A`: add the frame's markers to the selection)
- `M`: cycle through sequential, quick, and cycle annotation modes
- `E`: toggle edge coloring
- `F`: toggle between individual and body-part coloring modes
- `Shift+Right` / `Shift+Left`: the next / previous frame missing a keypoint (after or
  before the one shown, wrapping; partly labeled frames count)
- `Shift+L`: label the frame on screen with FreeDLC's model (**Label frame with fdlc**,
  for a FreeDLC workspace video; the model's markers replace the frame's markers)
- `V`: toggle visibility of the selected layer
- `Backspace`: delete selected point(s) (napari's `1` does nothing on keypoint layers)
- `Delete`: delete the frame on screen from a workspace video's annotation frames
  (elsewhere: the selected points)
- Double-click the current frame number to jump to a specific frame

These are the shipped keys. **Customize shortcuts…** (next to *View shortcuts* in
Keypoint controls) rebinds the plugin's own commands: click a field and press a key.
For the *Mouse* commands, press the mouse button in the field (holding the modifiers
you want), or turn the wheel there; a mouse command takes only its own kind of chord
(a button for the clicks and drags, the wheel for the wheel ones).
A key used twice is tinted red; one that replaces a napari shortcut on keypoint
layers (S is napari's select mode, A its select-all) is tinted amber. Only your
changes are stored, in Qt's settings, so commands you never touched follow new
defaults. *Save as…* keeps the current keys as a named layout, and *Export…* /
*Import…* move a layout between machines as a small TOML file:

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
`RightButton`, `MiddleButton` or `Wheel`.

The command ids appear as tooltips on the row labels. napari's own keys (`2`/`3`/`4`,
`V`, `Backspace`, ...) are set in napari's preferences, not here.

> [!TIP]
> Press the "View shortcuts" button in the dock widget for a reference.

Additional dock controls include:

- **Warn on overwrite**: enable or disable confirmation prompts when saving would overwrite existing annotations
- **Show trails**: display keypoint trails over time in the main viewer; they follow your edits (moves, additions, deletions, undo)
- **Show trajectories**: open a trajectory plot in a separate dock widget
- **Show color scheme**: display the active/configured color mapping reference
- **Show skeleton**: join the markers on the frame shown by the project's skeleton (a
  `skeleton` drawn only, in a Vectors layer), so swapped markers show as crossed lines
- **File > Reload video frames**: open a workspace video again with the frames
  `fdlc extract` added since (save the labels first); the frame on screen stays

---

## Saving layers

Select the labels layer and press `Ctrl+S` (**File → Save Selected Layer(s)...**).

- **The labels layer** is written into the video's `labels.parquet`, merged with what
  FreeDLC changed in the file since napari opened it: what you changed is written as
  you left it, the rest keeps what the file holds (`docs/freedlc.md`). If the save
  would move or delete markers that are in the file, it asks first; uncheck **Warn on
  overwrite** to skip the question.
- **The proposals layer**: saving it accepts its markers as the video's labels, and
  the frames that now hold labels leave `proposals.parquet`.
- **Any other layer** (a tracking result, a layer of another plugin) is saved with
  napari's own writers, to a file you pick.

---

## Contributing

Contributions are welcome.

Tests can be run locally with [tox].
Please note we use pre-commit hooks to run linters and formatters on changed files, so make sure to install the pre-commit dependencies:

```bash
pip install pre-commit
pre-commit install
```

### Development install

Clone the repository and install it in editable mode.

Using `pip`:

```bash
pip install -e .
```

If you need development dependencies as well, use the project’s `dev` extra:

```bash
pip install -e .[dev] # includes pre-commit
```

## License

Distributed under the terms of the [LGPL-3.0](https://www.gnu.org/licenses/lgpl-3.0).

## Issues

If you encounter any problems, please [file an issue](https://github.com/DeepLabCut/napari-deeplabcut/issues) with a detailed description and, if possible, a minimal reproducible example.

**Help → Generate napari-dlc log** shows the plugin's recent log for a report. To add timings (how long loading, refreshing and saving take), start napari with `NAPARI_DLC_LOG_TIMING=1` set and the plugin's log level at DEBUG.

## Acknowledgements

This [napari](https://github.com/napari/napari) plugin was originally generated with [Cookiecutter](https://github.com/audreyr/cookiecutter) using [@napari](https://github.com/napari)'s [cookiecutter-napari-plugin](https://github.com/napari/cookiecutter-napari-plugin) template.

We thank the Chan Zuckerberg Initiative (CZI) for funding the initial development of this work!

[tox]: https://tox.readthedocs.io/en/latest/
