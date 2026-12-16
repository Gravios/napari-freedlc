# Architecture: module layers

napari-freedlc's modules sit in five layers. A module imports from its own layer or the
layers below it, never above; `src/napari_deeplabcut/_tests/test_architecture.py` checks
every runtime import (those inside functions too; imports under `TYPE_CHECKING` do not
count).

| Layer | Modules | Holds |
| --- | --- | --- |
| top | the package root, `_widgets`, `widget_factory`, `_reader`, `_writer`, `tracking._widgets`, `config._autostart` | napari's entry points: the readers, the writer, the dock widgets |
| ui | `ui`, `tracking.ui`, `config.keybinds`, `config.input_prefs` | Qt panels and dialogs, key bindings, the mouse scheme |
| core | `core`, `tracking.core`, the rest of `config` | data, layers, files, saving; no Qt widgets |
| adapters | `napari_compat`, `utils` | napari internals, small helpers |
| events | `events` | the event bus and its napari adapter |

When a lower layer has to reach something above it:

- **to tell it something**, publish an event on the viewer's bus (`events/types.py`) and
  let the higher layer subscribe;
- **to have it do something at a set point**, let the higher layer hand in a callable. The
  lifecycle manager (core) installs a keypoint layer's key bindings and mouse scheme this
  way: Keypoint controls pass `install_layer_input` and `install_viewer_input` from
  `ui/layer_input.py` to `attach_points_layer_runtime`.

A few imports still sit inside functions because their two modules import each other
(`core.keypoints` and `core.layers`, `config.keybinds` and `config.input_prefs`,
`events.bus` and `events.adapter`, `core.workspace_config` and its neighbours);
`widget_factory` imports the widgets lazily on purpose.

## The layer lifecycle

`core/layer_lifecycle/manager.py` follows the viewer's layers as they come and go. It
routes the work to modules of its own package:

| Module | Does |
| --- | --- |
| `session_image.py` | which image layer is the session's, and its frames, root and project |
| `points_runtime.py` | setting up and wiring a managed keypoint layer (store, add wrapper, key bindings) |
| `merge.py` | offering an opened config.yaml or project.toml to the open keypoint layers |
| `frame_remap.py` | fitting a layer's frame numbers to the session's frames |
| `classify.py`, `catalog.py` | what a layer is; which layers the trajectory plot and tracking merges can use |
| `registry.py` | the managed layers and their stores |

## Keypoint controls

`_widgets.KeypointControls` lays out the dock widget and coordinates its parts; each part
lives in `ui/` and follows the bus or napari itself:

| Part | Module |
| --- | --- |
| colouring markers by bodypart or individual (`keypoints.coloring_of(layer)` for core) | `ui/points_coloring.py` |
| the trajectory plot, its checkbox and its selection sync | `ui/trajectory_dock.py` |
| the layer status panel: folder, label progress, point size | `ui/layer_status.py` |
| the SuperAnimal keypoint mapping button | `ui/superkeypoints.py` |
| asking how to apply an opened config | `ui/config_merge_dialog.py` |
| help buttons and menu entries | `ui/help_actions.py` |
| offering a workspace's videos when its project.toml opens; Switch video… | `ui/video_picker.py` |
| collapsing the side panels to strips of their buttons (title-bar buttons, View menu, Ctrl+B) | `ui/side_panels.py`, icons in `assets/strip/` |
| the active layer, the keypoint to place and the frame, in the status bar | `ui/status_info.py` |

The lifecycle manager reaches the widget only through bus events and the decision
provider it is handed; nothing in `core` calls the widget.

## Per-viewer state

`core/viewer_context.py` keeps one `ViewerContext` per viewer: its edit history, its
open workspace videos (each with the save baseline its labels layer merges against), its
layer lifecycle manager and its held-key timers. Each owner makes its part on first use.
What is per layer stays in weak tables beside the layer; what is per process is the
clipboard, the annotator locks this process holds, the application bus and the keyboard
preferences.

## Layer metadata

What a layer is and what the plugin knows about it live in the layer's `metadata` dict.
Only three places touch that dict directly; the architecture test checks it:

- `core/layer_record.py` -- the accessors everything else uses: `record_of` (the layer's
  role, workspace video, project, single or multi-animal), `keypoint_schema`,
  `frame_paths`, `project_of`, `root_of`, `marker_style` (colormaps, colour cycles,
  per-bodypart colours and sizes, dot size, skeleton), `conversion_tables`,
  `session_info`, `tracking_info`, and a `set_...` for each the plugin changes;
- `core/metadata.py` -- the Pydantic model of the same dict, used to validate and merge it;
- `napari_compat` -- napari's own controls.

The readers build a new layer's metadata as a dict and stamp its record
(`layer_record.stamp`); `utils/debug.py` lists the keys it finds for a diagnostics report.

## Errors and timing

- An `except Exception` logs what it caught, reports it (ui/errors.py, the bus's error
  handler) or re-raises; a handler that stays quiet names the errors it expects
  (`(TypeError, ValueError)`, ...). The architecture test checks every module but the
  debug recorder, a logging handler that must not log.
- A metadata read that can fail returns the model or a pydantic `ValidationError`;
  callers check `isinstance(result, ValidationError)`.
- Work is deferred to the Qt event loop through `utils/qt_timers.py` only: `later(msec,
  callback, owner=...)`, or the named, coalescing timers of `OwnedTimersMixin`. Timers that
  repeat or debounce belong to their owners.
- Tests of live widgets click with `_tests/hand.py`'s `hand_click` (press, let the event
  loop run, release), not `QTest.mouseClick`: a synthetic click hid the button bug that
  ndlc-0010 fixed.

## Measuring

`tools/ast_audit.py` measures the package from its syntax tree -- size, complexity, import
cycles, broad exception handlers, module-level state, `layer.metadata` keys, event wiring,
duplication and unused code -- and writes it to a JSON file:

```bash
python tools/ast_audit.py src/napari_deeplabcut audit.json
```
