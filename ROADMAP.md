# Roadmap

Planned work for napari-freedlc's integration with FreeDLC's workspace project
layout. Items here are not yet implemented; they record intent and the design
constraints that shape them.

## Standalone workspace annotation (native read/write of `project.toml`)

**Goal.** Let a FreeDLC workspace project be annotated by opening its `project.toml`
directly in napari, with no `fdlc` command in the loop -- napari loads the
video's original-resolution frames, and on save writes the workspace's
`sources/annotations/<id>/labels.parquet` itself.

**Current state.** Two things exist today and are deliberately narrower:

- **`fdlc annotate` (the supported path).** FreeDLC stages a legacy
  `labeled-data/<id>/` view of a video's original-resolution frames plus a
  synthesized `config.yaml`, launches napari on that, and on close ingests the saved
  coordinates into `labels.parquet` as they were placed, in original pixels, with a
  `labels.toml` recording that space. Conversion to the processed frames happens
  when FreeDLC trains or evaluates. This is complete.
- **`project.toml` schema reader (`core/workspace_config.py`).** napari can open a
  workspace `project.toml` for its keypoint *schema* (bodyparts, skeleton, scorer).
  It does not load workspace frames or save to workspace paths; frames and saving
  still flow through the staging `fdlc annotate` builds.

**Why it is not done yet.** napari's discovery and writer are wired to the
`labeled-data/<dataset>/` path convention (`core/project_paths.py`): the save target
and dataset name are resolved from the literal `labeled-data` token in a path. The
workspace's `sources/annotations/<id>/frames/original/` tree has no such token, so
native read/write means teaching that machinery a second path convention.

The coordinate scale is no longer an obstacle. Labels are stored in the pixels of
the frames they were placed on (original), and `labels.toml` says so, so a native
writer stores what napari shows and needs no transform. Scaling to the processed
frames has exactly one home, FreeDLC's `Project.labels_scale_to`, applied at
training and evaluation time. A native reader must still honour `labels.toml`:
labels written by older FreeDLC versions may be in processed pixels, with the
scale recorded, and have to be scaled *up* for display.

**What it would require.**

- A workspace-aware reader: locate a video's original frames from a `project.toml`
  (or from an annotations folder), load them, and load `labels.parquet` when it
  exists -- converting to original pixels when `labels.toml` says `space =
  "processed"`.
- A workspace-aware writer: on save, write `labels.parquet` (original pixels, image
  names as in `frames/original/`) and a `labels.toml` with `space = "original"`,
  rather than a `labeled-data` CollectedData.
- Proposed markers: `fdlc extract --from-run` stages a model's predictions as a
  `machinelabels-iter0.h5` beside the staged CollectedData, which napari already
  loads as a machine layer and merges into the labels only when that layer is
  saved. A native path needs the same: proposals kept apart from the labels until
  they are accepted.

Until then, `fdlc annotate` is the supported path. Opening `project.toml` in napari
gives a schema-correct keypoint layer for viewing only: saving it is refused, with a
message pointing to `fdlc annotate`, since nothing would read an h5 written there.

## Event system

`napari_deeplabcut/events` holds the plugin's event system:

- typed events (`events/types.py`) stating what happened;
- a per-viewer `EventBus` on Qt signals with owner-scoped, filtered and debounced
  subscriptions, and a process-wide `app_bus()` for facts that belong to no viewer
  (`events/bus.py`);
- `NapariEventAdapter` (`events/adapter.py`), the one place that listens to napari's
  viewer (frame and frame range, theme, layers, active layer) and to the layers it is
  asked to watch (`LAYER_KINDS`: data, properties, size, selection, current
  properties, visibility, shown points, mode).

Every widget follows the viewer through the bus: Keypoint controls and their point
interaction observer, the lifecycle manager, the trajectory plot, the colour scheme
legend, the tracking controls, the crop panel, the keypoint dropdown, the shortcuts
dialog and the auto-opening of Keypoint controls. Keyboard shortcut changes are a
`KeybindingsChanged` event on the app bus.

Still connected to napari directly, on purpose: hooks that change or annotate the
layer itself rather than notify the UI (`core/layers.keep_bodypart_sizes`, the
manager's `query_next_frame`, and the change counters of `core/layer_versioning`).

Possible next steps:

- **Tracking worker**: its Qt signals could publish `Tracking*` events (the bus queues
  them onto the GUI thread), once a second consumer wants them; the tracking
  controls are the only one today.
