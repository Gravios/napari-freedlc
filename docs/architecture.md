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

## Measuring

`tools/ast_audit.py` measures the package from its syntax tree -- size, complexity, import
cycles, broad exception handlers, module-level state, `layer.metadata` keys, event wiring,
duplication and unused code -- and writes it to a JSON file:

```bash
python tools/ast_audit.py src/napari_deeplabcut audit.json
```
