# Roadmap

Where napari-freedlc's integration with FreeDLC's workspace project layout and its
event system stand, and the next steps planned for them, with the design constraints
that shape them.

## Workspace annotation

A FreeDLC workspace video opens in napari directly: its annotation folder
(`sources/annotations/<id>/`, or its `frames/original/`, or its `labels.parquet`)
gives the original-resolution frames, the labels and the proposals, and saving writes
`labels.parquet` in original pixels with a `labels.toml` saying so
(`core/workspace_annotations.py`, `core/workspace_reader.py`). Labels an older
FreeDLC stored in processed pixels are scaled up for display, as `labels.toml`
records. Scaling to the processed frames stays with FreeDLC, at training and
evaluation time.

Opening `project.toml` gives the keypoint schema and, with Keypoint controls open,
lists the project's videos and opens the one picked (`ui/video_picker.py`); a schema
layer on its own is view only, and the layer status panel says so.

Labels are kept only in workspace videos: DeepLabCut's h5 files, `labeled-data`
folders, machine-label refinement and the crop panel were removed (ndlc-0014), and a
video file opens as a plain layer belonging to no project (ndlc-0025);
`fdlc migrate` converts a DeepLabCut project. A DeepLabCut `config.yaml` still opens
as a keypoint schema.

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
legend, the tracking controls, the keypoint dropdown, the layer status panel, the
video picker, the shortcuts dialog and the auto-opening of Keypoint controls. Keyboard shortcut changes are a
`KeybindingsChanged` event on the app bus.

Still connected to napari directly, on purpose: hooks that change or annotate the
layer itself rather than notify the UI (`core/layers.keep_bodypart_sizes`, the
manager's `query_next_frame`, and the change counters of `core/layer_versioning`).

Possible next steps:

- **Tracking worker**: its Qt signals could publish `Tracking*` events (the bus queues
  them onto the GUI thread), once a second consumer wants them; the tracking
  controls are the only one today.

## User experience

Possible next steps:

- **Over a forwarded display**: napari's OpenGL canvas over SSH X forwarding (through a
  jump host, say) can lag badly. A hint when the
  display is forwarded, pointing to a remote desktop or VirtualGL, would save the
  search.
- **Switching videos in one window**: opening another workspace video today adds its
  layers beside the open ones; a switch that saves, closes the current video's layers
  and opens the next would keep one video per window.
