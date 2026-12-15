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

A napari plugin for keypoint annotation and label refinement, also used within DeepLabCut.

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

If you installed `DeepLabCut[gui]`, this plugin is already included.

You can also install `napari-deeplabcut` as a standalone keypoint annotation plugin without using the full DeepLabCut GUI.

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

### Main documentation

Please see the [official plugin documentation](https://deeplabcut.github.io/DeepLabCut/docs/gui/napari/basic_usage.html) for detailed usage instructions.

### Standalone usage

Start napari:

```bash
napari
```

Then activate the plugin in:

> **Plugins → napari-deeplabcut: Keypoint controls**

Accepted files such as `config.yaml`, image folders, videos, and `.h5` annotation files can be loaded either by dragging them onto the canvas or through the **File** menu.

> [!TIP]
> The widget opens automatically when drag-and-dropping a compatible labeled-data folder.

### Recommended way to get started

The easiest way to start labeling from scratch is:

1. Open (or drag-and-drop) an image-only folder from your computer, or within a DeepLabCut project's `labeled-data` directory
  - This means that only the images are loaded, without any existing annotations
2. Open (or drag-and-drop) the `config.yaml` from your project

This creates:
- an **Image** layer with the images (or video frames), and
- an empty **Points** layer populated with the keypoint metadata from the config.

You may then start annotating in the points layer that was created.

> [!NOTE]
> If you load a folder from outside a DeepLabCut project and try to save a Points layer, you will be prompted to provide the config.yaml file
> used by the project. You may then move the labeled data folder into your project directory for downstream use.

[🎥 DEMO](https://youtu.be/hsA9IB5r73E)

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
- **Video tools**: extract the current frame and store crop coordinates for videos

---

## Saving layers

Use:

> **File → Save Selected Layer(s)...**

or the shortcut:

```text
Ctrl+S
```

### Keypoint save behavior

Keypoint annotations are automatically saved into the corresponding dataset folder as:

```text
CollectedData_<ScorerName>.h5
```

For convenience, the companion `.csv` file is written in the same folder.

### Important notes

- DeepLabCut uses the **H5** file as the authoritative annotation file.
- Before saving, make sure the **Points** layer you want to save is selected.
  - The plugin will not save if several Points layers are selected at the same time, to avoid ambiguity.
- Saving a `machinelabels...` layer does **not** write back to the machine labels file.
  Instead, refined annotations are written into the appropriate `CollectedData...` file.
- If saving would overwrite existing annotations, the plugin will prompt for confirmation.
  - While labeling, confirmation can be disabled by unchecking the "Warn on overwrite" option in the dock widget.
- Several plugin functions implicitly expect `config.yaml` to be present two folders up from the saved `CollectedData...` file, so make sure to keep the config in the project directory structure for best results. Fallback behaviors are present but may not cover all edge cases.
  - If you save a Points layer without a config file present in the expected location, you will be prompted to provide the path to the config file that matches the dataset you are working on. The plugin will then save the points and metadata into the correct folder based on the config path provided. Afterwards, it is recommended to move the dataset folder into the correct location within the project directory structure for best compatibility with other DeepLabCut functions. Please edit the `config.yaml` file if needed to update the paths to the videos and image folders.

---

## Video support

Videos can be opened directly in the GUI.

When a video is loaded, the plugin enables a small video action panel that can be used to:

- Extract the current frame into the dataset
- Optionally export existing machine labels for that frame
- Define and save crop coordinates to the DLC `config.yaml`

Keypoints in video-based workflows can be edited and saved in the same way as ordinary image-folder workflows.

---

## Workflow (outside of DLC GUI)

Suggested workflows depend on what is already present in the dataset folder.

Please note this describes the workflow when napari is launched as a standalone application, outside of the DeepLabCut GUI.

### 1) Labeling from scratch

Use this when the image folder does **not** yet contain a `CollectedData_<ScorerName>.h5` file.

1. Open a folder of extracted images
2. Open the corresponding DeepLabCut `config.yaml`
3. Select the created **Points** layer
4. Start labeling
5. Save the points layer with `Ctrl+S`

After saving, the folder should now contain:

```text
CollectedData_<ScorerName>.h5
CollectedData_<ScorerName>.csv
```

---

### 2) Resuming labeling

Use this when the folder already contains a `CollectedData_<ScorerName>.h5` file.

Open (or drag-and-drop) the folder in napari. The existing keypoint metadata and annotations will be loaded from the H5 file, so loading `config.yaml` is not needed nor recommended.

However, loading the config is still useful if:

- The project’s bodyparts changed
- You would like to refresh the configured color scheme from the project config

---

### 3) Refining machine labels

Use this when the folder contains a machine predictions file such as:

```text
machinelabels-iter<...>.h5
```

Open the folder in napari.

If both a `CollectedData...` file and a `machinelabels...` file are present:

- Edit the `machinelabels` layer to refine predictions
- Optionally use edge coloring (`E`) to highlight low-confidence labels
- Save the selected `machinelabels` layer to merge refinements into `CollectedData`

If the folder contains only `machinelabels...` and no `CollectedData...`, refined annotations will still be saved into a new `CollectedData...` target.

---

## Workflow flowchart

```mermaid
%%{init: {"flowchart": {"htmlLabels": false}} }%%
graph TD
  id1[What stage of labeling?]
  id2[deeplabcut.label_frames]
  id3[deeplabcut.refine_labels]
  id4[Add labels to, or modify in,
 `CollectedData...` layer and save that layer]
  id5[Modify labels in `machinelabels` layer and save
 which will create or update `CollectedData...`]
  id6[Have you refined some labels from the most recent iteration and saved already?]
  id7["All extracted frames are already saved in `CollectedData...`.
1. Hide or remove all `machinelabels` layers.
2. Continue working in `CollectedData`."]
  id8["1. Keep only the most recent `machinelabels` layer.
2. Select it and press `E` to show edges.
3. Refine labels in `machinelabels`.
4. Save to merge into `CollectedData`.
- If you revisit the dataset later, you can continue working in `CollectedData`."]

  id1 -->|I need to manually label new frames
 or fix existing labels|id2
  id1 -->|I need to refine outlier frames
 from analyzed videos|id3
  id2 --> id4
  id3 -->|I only have a `machinelabels...` file|id5
  id3 -->|I have both `machinelabels` and `CollectedData` files|id6
  id6 -->|yes|id7
  id6 -->|no, I just extracted outliers|id8
```

---

## Labeling multiple image folders

Only one dataset folder should be worked on at a time.

After finishing a folder:

1. Save the relevant **Points** layer
2. Remove the current layers from the viewer
3. Open the next folder

This keeps plugin operation and saving unambiguous.

---

## Defining crop coordinates

To store crop coordinates in a DLC project:

1. Open the video from the project’s `videos` folder
2. Enable cropping in the video tools
3. Draw a rectangle in the newly created crop layer (the tool is selected by default)
4. Click **Store crop coordinates** after checking the coordinates in the widget.

The crop coordinates are then written back to the project configuration.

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
