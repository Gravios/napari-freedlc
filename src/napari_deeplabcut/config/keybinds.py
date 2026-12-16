"""Central registry and installers for napari-deeplabcut keybindings (source of truth)."""

# src/napari_deeplabcut/config/keybinds.py
from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
from napari import Viewer
from napari.components._viewer_key_bindings import (
    increment_dims_left,
    increment_dims_right,
)
from napari.layers import Points
from qtpy.QtCore import QElapsedTimer, QTimer

from napari_deeplabcut.config.chords import is_pointer_chord
from napari_deeplabcut.config.input_prefs import Command, input_preferences
from napari_deeplabcut.core.clipboard import copy_selected, paste
from napari_deeplabcut.core.edit_history import history_of, step_history
from napari_deeplabcut.core.layer_record import keypoint_schema
from napari_deeplabcut.core.viewer_context import viewer_context
from napari_deeplabcut.ui.errors import reports_errors
from napari_deeplabcut.ui.frame_removal import remove_current_frame

from .settings import TRACKING_SHORTCUTS_ENABLED

_global_points_bindings_installed = False


@dataclass(frozen=True)
class BindingContext:
    controls: object
    store: object
    viewer: object | None = (
        None
        # only needed for viewer-scoped keybinds,
        # can be left out for points-layer-scoped keybinds
    )


@dataclass(frozen=True)
class ShortcutSpec:
    keys: tuple[str, ...]  # the shipped default keys, spelled the napari way ("Shift+Right")
    description: str
    group: str
    scope: str
    action: ShortcutAction | None = None  # optional enum for programmatic reference
    get_callback: Callable[[BindingContext], Callable] | None = None
    overwrite: bool = False
    when: str | None = None  # optional UI note, e.g. "Multi-animal layers only"
    id: str = ""  # stable command id for the input preferences, e.g. "navigation.next_frame"
    device: str = "key"  # "button" / "wheel": a mouse command, run by the mouse scheme (ui/mouse_scheme.py)


class ShortcutAction(Enum):
    CYCLE_LABEL_MODE = auto()
    CYCLE_COLOR_MODE = auto()
    NEXT_KEYPOINT = auto()
    PREV_KEYPOINT = auto()
    JUMP_UNLABELED_FRAME = auto()
    JUMP_UNLABELED_FRAME_BACK = auto()
    TOGGLE_EDGE_COLOR = auto()
    LABEL_FRAME_WITH_FDLC = auto()
    LABEL_ALL_WITH_FDLC = auto()
    TOGGLE_SIDE_PANELS = auto()
    NEXT_FRAME = auto()
    PREV_FRAME = auto()
    SHOW_NAMES_WHILE_HELD = auto()
    UNDO = auto()
    REDO = auto()
    CLEAR_SELECTION = auto()
    REMOVE_FRAME = auto()
    COPY = auto()
    PASTE = auto()


# ----------------------------------------
#  Functions with associated keybind callbacks
# ----------------------------------------
_FRAME_REPEAT_INITIAL_DELAY_MS = 400

_FRAME_REPEAT_STAGES = (
    # Milliseconds since repeating began, interval in milliseconds.
    (0, 180),
    (800, 100),
    (1_500, 40),
)


@dataclass
class _FrameRepeatState:
    delay_timer: QTimer
    repeat_timer: QTimer
    elapsed: QElapsedTimer


def _repeat_interval_for_elapsed(
    elapsed_ms: int,
) -> int:
    interval = _FRAME_REPEAT_STAGES[0][1]

    for threshold_ms, stage_interval in _FRAME_REPEAT_STAGES:
        if elapsed_ms < threshold_ms:
            break

        interval = stage_interval

    return interval


def _viewer_from_callback_arg(ctx: BindingContext, obj):
    """
    Get the viewer either from context or from the callback argument itself.
    Requires a napari action that uses viewer as the callback argument.
    """
    if ctx.viewer is not None:
        return ctx.viewer

    if isinstance(obj, Viewer):
        return obj

    return None


def _make_repeating_viewer_callback(
    ctx: BindingContext,
    action,
    repeat_id: str,
):
    """
    Move once immediately, then repeat with progressive acceleration while
    the key remains held.
    """

    def callback(obj):
        viewer = _viewer_from_callback_arg(
            ctx,
            obj,
        )
        if viewer is None:
            return

        held = viewer_context(viewer).frame_repeat  # this viewer's held keys (core/viewer_context.py)

        # Ignore duplicate press events while this key is already held.
        if repeat_id in held:
            return

        # A tap always moves exactly one frame.
        action(viewer)

        delay_timer = QTimer()
        delay_timer.setSingleShot(True)

        repeat_timer = QTimer()
        elapsed = QElapsedTimer()

        state = _FrameRepeatState(
            delay_timer=delay_timer,
            repeat_timer=repeat_timer,
            elapsed=elapsed,
        )
        held[repeat_id] = state

        def repeat_once():
            action(viewer)

            next_interval = _repeat_interval_for_elapsed(elapsed.elapsed())

            if repeat_timer.interval() != next_interval:
                repeat_timer.setInterval(next_interval)

        def begin_repeating():
            elapsed.start()

            initial_interval = _repeat_interval_for_elapsed(0)
            repeat_timer.setInterval(initial_interval)

            # Move when the initial hold delay expires, then continue.
            repeat_once()
            repeat_timer.start()

        delay_timer.timeout.connect(begin_repeating)
        repeat_timer.timeout.connect(repeat_once)

        delay_timer.start(_FRAME_REPEAT_INITIAL_DELAY_MS)

        try:
            yield
        finally:
            delay_timer.stop()
            repeat_timer.stop()

            delay_timer.deleteLater()
            repeat_timer.deleteLater()

            held.pop(repeat_id, None)

    return callback


def _prev_frame(ctx: BindingContext):
    return _make_repeating_viewer_callback(
        ctx,
        increment_dims_left,
        "prev_frame",
    )


def _next_frame(ctx: BindingContext):
    return _make_repeating_viewer_callback(
        ctx,
        increment_dims_right,
        "next_frame",
    )


def _keypoint_layers(viewer) -> list[Points]:
    """The keypoint layers in ``viewer``: Points layers with a keypoint schema."""
    return [layer for layer in viewer.layers if isinstance(layer, Points) and keypoint_schema(layer) is not None]


def _show_names_while_held(ctx: BindingContext):
    """Show every keypoint layer's marker names while the key is held, then restore them."""

    def callback(obj):
        viewer = _viewer_from_callback_arg(ctx, obj)
        if viewer is None:
            return
        layers = _keypoint_layers(viewer)
        before = [(layer, layer.text.visible) for layer in layers]
        for layer in layers:
            layer.text.visible = True
        yield  # napari resumes the generator when the key is released
        for layer, visible in before:
            layer.text.visible = visible

    return callback


def _cycle_label_mode(ctx: BindingContext):
    return ctx.controls.cycle_through_label_modes


def _cycle_color_mode(ctx: BindingContext):
    return ctx.controls.cycle_through_color_modes


def _next_keypoint(ctx: BindingContext):
    return ctx.store.next_keypoint


def _prev_keypoint(ctx: BindingContext):
    return ctx.store.prev_keypoint


def _jump_unlabeled_frame(ctx: BindingContext):
    return ctx.store._next_incomplete_frame


def _jump_unlabeled_frame_back(ctx: BindingContext):
    return ctx.store._previous_incomplete_frame


def _step_history(ctx: BindingContext, *, redo: bool):
    """Undo or redo the active keypoint layer's last edit (core/edit_history.py)."""

    def callback(layer):
        history = history_of(layer)
        if history is not None:
            step_history(history, redo=redo, viewer=ctx.viewer)

    return callback


def _undo(ctx: BindingContext):
    return _step_history(ctx, redo=False)


def _redo(ctx: BindingContext):
    return _step_history(ctx, redo=True)


def _clear_selection(ctx: BindingContext):
    def callback(layer):
        layer.selected_data = set()

    return callback


def _copy(ctx: BindingContext):
    """Copy the selected markers (core/clipboard.py)."""

    def callback(layer):

        count = copy_selected(layer)
        if ctx.viewer is not None and count:
            ctx.viewer.status = f"Copied {count} marker(s)"

    return callback


def _paste(ctx: BindingContext):
    """Paste the copied markers onto the frame on screen, leaving out keypoints it already has."""

    def callback(layer):

        viewer = ctx.viewer if ctx.viewer is not None else getattr(ctx.store, "viewer", None)
        if viewer is None:
            return
        count = paste(layer, viewer)
        coloring = getattr(ctx.controls, "coloring", None)
        if count and coloring is not None:
            coloring.schedule(layer)
        viewer.status = f"Pasted {count} marker(s)" if count else "Nothing to paste: the frame has these keypoints"

    return callback


def _remove_frame(ctx: BindingContext):
    """Delete the frame on screen from a workspace video's annotation set; elsewhere, the selected points."""

    def callback(layer):

        manager = getattr(ctx.controls, "layer_manager", None)
        removed = remove_current_frame(
            ctx.viewer,
            layer,
            parent=ctx.controls,
            on_frames_changed=getattr(manager, "image_frames_changed", None),
        )
        if not removed:
            layer.remove_selected()  # napari's Delete

    return callback


def _label_frame_with_fdlc(ctx: BindingContext):
    """Keypoint controls' Label frame with fdlc, for a FreeDLC workspace video's layers."""

    def callback(layer):
        panel = getattr(ctx.controls, "fdlc_panel", None)
        if panel is not None and not panel.isHidden():  # hidden: not a workspace video's layer
            panel.label_current_frame()

    return callback


def _label_unlabeled_with_fdlc(ctx: BindingContext):
    """Keypoint controls' Label all unlabeled frames, for a FreeDLC workspace video's layers."""

    def callback(layer):
        panel = getattr(ctx.controls, "fdlc_panel", None)
        if panel is not None and not panel.isHidden() and panel.all_button.isEnabled():
            panel.label_unlabeled_frames()

    return callback


def _toggle_side_panels(ctx: BindingContext):
    """Hide napari's side panels, or bring back what was hidden (ui/side_panels.py)."""

    def callback(obj):
        from napari_deeplabcut.ui.side_panels import side_panels_of

        viewer = _viewer_from_callback_arg(ctx, obj)
        panels = side_panels_of(viewer) if viewer is not None else None
        if panels is not None:
            panels.toggle_all()

    return callback


# ---- Single source of truth for displayed shortcuts ----

SHORTCUTS: tuple[ShortcutSpec, ...] = (
    ShortcutSpec(
        keys=("M",),
        id="annotation.cycle_label_mode",
        action=ShortcutAction.CYCLE_LABEL_MODE,
        get_callback=_cycle_label_mode,
        description="Change labeling mode",
        group="Annotation",
        scope="points-layer",
    ),
    ShortcutSpec(
        keys=("L",),
        id="annotation.label_frame_with_fdlc",
        action=ShortcutAction.LABEL_FRAME_WITH_FDLC,
        get_callback=_label_frame_with_fdlc,
        description="Label frame with fdlc (the model's markers replace the frame's)",
        group="Annotation",
        scope="points-layer",
        when="FreeDLC workspace videos",
    ),
    ShortcutSpec(
        keys=("Shift+L",),
        id="annotation.label_all_with_fdlc",
        action=ShortcutAction.LABEL_ALL_WITH_FDLC,
        get_callback=_label_unlabeled_with_fdlc,
        description="Label all unlabeled frames with fdlc",
        group="Annotation",
        scope="points-layer",
        when="FreeDLC workspace videos",
    ),
    ShortcutSpec(
        keys=("Ctrl+Z",),
        id="edit.undo",
        action=ShortcutAction.UNDO,
        get_callback=_undo,
        description="Undo the last edit of the layer",
        group="Annotation",
        scope="points-layer",
        overwrite=True,
    ),
    ShortcutSpec(
        keys=("Ctrl+Shift+Z",),
        id="edit.redo",
        action=ShortcutAction.REDO,
        get_callback=_redo,
        description="Redo",
        group="Annotation",
        scope="points-layer",
        overwrite=True,
    ),
    ShortcutSpec(
        keys=("Escape",),
        id="edit.clear_selection",
        action=ShortcutAction.CLEAR_SELECTION,
        get_callback=_clear_selection,
        description="Clear the selection",
        group="Annotation",
        scope="points-layer",
        overwrite=True,
    ),
    ShortcutSpec(
        keys=("Ctrl+C",),
        id="edit.copy",
        action=ShortcutAction.COPY,
        get_callback=_copy,
        description="Copy the selected markers",
        group="Annotation",
        scope="points-layer",
        overwrite=True,
    ),
    ShortcutSpec(
        keys=("Ctrl+V",),
        id="edit.paste",
        action=ShortcutAction.PASTE,
        get_callback=_paste,
        description="Paste the copied markers onto the frame on screen (keypoints it has are left out)",
        group="Annotation",
        scope="points-layer",
        overwrite=True,
    ),
    ShortcutSpec(
        keys=("Delete",),
        id="annotation.remove_frame",
        action=ShortcutAction.REMOVE_FRAME,
        get_callback=_remove_frame,
        description="Delete the frame on screen from the annotation frames",
        group="Annotation",
        scope="points-layer",
        overwrite=True,
        when="FreeDLC workspace videos (elsewhere: delete the selected points)",
    ),
    ShortcutSpec(
        keys=("F",),
        id="display.cycle_color_mode",
        action=ShortcutAction.CYCLE_COLOR_MODE,
        get_callback=_cycle_color_mode,
        description="Change color mode",
        group="Display",
        scope="points-layer",
        when="Only cycles beyond bodypart mode for multi-animal layers",
    ),
    ShortcutSpec(
        keys=("Down", "S"),
        id="navigation.next_keypoint",
        action=ShortcutAction.NEXT_KEYPOINT,
        get_callback=_next_keypoint,
        description="Select next keypoint",
        group="Navigation",
        scope="points-layer",
        overwrite=True,
    ),
    ShortcutSpec(
        keys=("Up", "W"),
        id="navigation.prev_keypoint",
        action=ShortcutAction.PREV_KEYPOINT,
        get_callback=_prev_keypoint,
        description="Select previous keypoint",
        group="Navigation",
        scope="points-layer",
        overwrite=True,
    ),
    ShortcutSpec(
        keys=("Shift+Right",),
        id="navigation.jump_unlabeled_frame",
        action=ShortcutAction.JUMP_UNLABELED_FRAME,
        get_callback=_jump_unlabeled_frame,
        description="Next frame missing a keypoint",
        group="Navigation",
        scope="points-layer",
    ),
    ShortcutSpec(
        keys=("Shift+Left",),
        id="navigation.jump_unlabeled_frame_back",
        action=ShortcutAction.JUMP_UNLABELED_FRAME_BACK,
        get_callback=_jump_unlabeled_frame_back,
        description="Previous frame missing a keypoint",
        group="Navigation",
        scope="points-layer",
    ),
    ShortcutSpec(
        keys=("E",),
        id="display.toggle_edge_color",
        action=ShortcutAction.TOGGLE_EDGE_COLOR,
        description="Toggle point edge color",
        group="Display",
        scope="global-points",
    ),
    ShortcutSpec(
        keys=("N",),
        id="display.show_names_while_held",
        action=ShortcutAction.SHOW_NAMES_WHILE_HELD,
        get_callback=_show_names_while_held,
        description="Show marker names while held",
        group="Display",
        scope="viewer",
        overwrite=True,
    ),
    ShortcutSpec(
        keys=("Ctrl+B",),
        id="display.toggle_side_panels",
        action=ShortcutAction.TOGGLE_SIDE_PANELS,
        get_callback=_toggle_side_panels,
        description="Hide the side panels, or bring them back",
        group="Display",
        scope="viewer",
        overwrite=True,
    ),
    ShortcutSpec(
        keys=("A", "Ctrl+Space"),
        id="navigation.prev_frame",
        action=ShortcutAction.PREV_FRAME,
        get_callback=_prev_frame,
        description="Previous frame (fast on hold)",
        group="Navigation",
        scope="viewer",
        overwrite=True,
    ),
    ShortcutSpec(
        keys=("D", "Space"),
        id="navigation.next_frame",
        action=ShortcutAction.NEXT_FRAME,
        get_callback=_next_frame,
        description="Next frame (fast on hold)",
        group="Navigation",
        scope="viewer",
        overwrite=True,
    ),
)

# --------------------------------
# Tracking shortcuts
# --------------------------------


@dataclass(frozen=True)
class TrackingKeybindConfig:
    command_id: str
    default_key: str
    tooltip: str

    @property
    def key(self) -> str:
        """The first key currently bound to this command ("" when unbound)."""

        keys = input_preferences().effective_keys(self.command_id)
        return keys[0] if keys else ""

    def get_display(self) -> str:
        txt = self.tooltip
        if TRACKING_SHORTCUTS_ENABLED and self.key:
            txt += f" ({self.key})"
        return txt


TRACK_FORWARD = TrackingKeybindConfig("tracking.forward", "G", "Track forward")  # L labels with fdlc
TRACK_FORWARD_END = TrackingKeybindConfig("tracking.forward_end", "K", "Track forward to end")
TRACK_BACKWARD = TrackingKeybindConfig("tracking.backward", "H", "Track backward")
TRACK_BACKWARD_END = TrackingKeybindConfig("tracking.backward_end", "J", "Track backward to start")
MOVE_FORWARD_FRAME = TrackingKeybindConfig("tracking.next_frame", "I", "Move forward one frame")
MOVE_BACKWARD_FRAME = TrackingKeybindConfig("tracking.prev_frame", "U", "Move backward one frame")
TRACKING_KEYBINDS = (
    TRACK_FORWARD,
    TRACK_FORWARD_END,
    TRACK_BACKWARD,
    TRACK_BACKWARD_END,
    MOVE_FORWARD_FRAME,
    MOVE_BACKWARD_FRAME,
)


TRACKING_SHORTCUTS: tuple[ShortcutSpec, ...] = tuple(
    ShortcutSpec(
        keys=(config.default_key,),
        description=config.tooltip,
        group="Tracking",
        scope="tracking-points-layer",
        when="Tracking widget is open",
        id=config.command_id,
    )
    for config in TRACKING_KEYBINDS
)

# ----- Keybind registry functions ------


#: The mouse scheme's commands (ui/mouse_scheme.py): rebindable like the keys, to other
#: buttons, wheel chords or modifiers (config/chords.py). A button command begins on the
#: press; whether it acts on the click or the drag is the command's own.
#: On macOS Qt reports Cmd as Ctrl and the Ctrl key as Meta: the Ctrl chords have a Meta twin.
MOUSE_SHORTCUTS: tuple[ShortcutSpec, ...] = (
    ShortcutSpec(
        keys=("Alt+LeftButton",),
        id="mouse.add",
        description="Add the current keypoint where clicked (on top of a marker too)",
        group="Mouse",
        scope="mouse",
        device="button",
    ),
    ShortcutSpec(
        keys=("LeftButton",),
        id="mouse.select",
        description="Click: select the marker, or clear the selection; drag: select with a box",
        group="Mouse",
        scope="mouse",
        device="button",
    ),
    ShortcutSpec(
        keys=("Shift+LeftButton",),
        id="mouse.select_toggle",
        description="Click: add the marker to the selection or take it out; drag: add a box",
        group="Mouse",
        scope="mouse",
        device="button",
    ),
    ShortcutSpec(
        keys=("RightButton",),
        id="mouse.move",
        description="Drag a marker, or the selection it is in",
        group="Mouse",
        scope="mouse",
        device="button",
    ),
    ShortcutSpec(
        keys=("MiddleButton",),
        id="mouse.delete",
        description="Delete the marker clicked and make its keypoint the one to place next",
        group="Mouse",
        scope="mouse",
        device="button",
    ),
    ShortcutSpec(
        keys=("Ctrl+LeftButton", "Meta+LeftButton"),
        id="mouse.pan",
        description="Pan (drag)",
        group="Mouse",
        scope="mouse",
        device="button",
    ),
    ShortcutSpec(
        keys=("Wheel",),
        id="wheel.keypoint",
        description="The keypoint to label: down for the next, up for the previous",
        group="Mouse",
        scope="mouse",
        device="wheel",
    ),
    ShortcutSpec(
        keys=("Ctrl+Wheel", "Meta+Wheel"),
        id="wheel.zoom",
        description="Zoom about the cursor",
        group="Mouse",
        scope="mouse",
        device="wheel",
    ),
)


def _declared_shortcuts() -> tuple[ShortcutSpec, ...]:
    return SHORTCUTS + MOUSE_SHORTCUTS + (TRACKING_SHORTCUTS if TRACKING_SHORTCUTS_ENABLED else ())


def all_commands():
    """The rebindable commands, one per declared shortcut (see :mod:`.input_prefs`)."""

    return [
        Command(
            id=spec.id,
            label=spec.description,
            group=spec.group,
            scope=spec.scope,
            default_keys=spec.keys,
            when=spec.when,
            device=spec.device,
        )
        for spec in _declared_shortcuts()
    ]


def iter_shortcuts() -> Iterable[ShortcutSpec]:
    """The declared shortcuts, with the keys currently bound to them (the user's or the defaults)."""
    from dataclasses import replace

    prefs = input_preferences()
    for spec in _declared_shortcuts():
        keys = prefs.effective_keys(spec.id)
        yield spec if keys == spec.keys else replace(spec, keys=keys)


def _bind_each_key(layer: Points, keys: tuple[str, ...], callback, *, overwrite: bool = False) -> None:
    for key in keys:
        layer.bind_key(key, callback, overwrite=overwrite)


def install_points_layer_keybindings(layer: Points, controls, store, viewer=None) -> None:

    prefs = input_preferences()
    ctx = BindingContext(controls=controls, store=store, viewer=viewer)

    for spec in SHORTCUTS:
        if spec.get_callback is None:
            continue

        if spec.scope == "points-layer" or (spec.scope == "viewer" and viewer is not None):
            prefs.bind(layer, spec.id, _reporting(spec, spec.get_callback(ctx)))

    # napari deletes the selected points on 1 too (beside Backspace): easy to hit while
    # labeling, and Backspace, Delete and the middle button cover it on keypoint layers
    layer.bind_key("1", _nothing, overwrite=True)


def _reporting(spec: ShortcutSpec, callback: Callable) -> Callable:
    """``callback`` with its errors shown (ui/errors.py), named by the shortcut's description."""

    return reports_errors(f"Shortcut: {spec.description}")(callback)


def _nothing(layer) -> None:
    """A key that does nothing on keypoint layers (it shadows napari's)."""


def install_viewer_keybindings(viewer, controls=None, store=None) -> None:
    # Still needed so A/D work without a Points layer

    prefs = input_preferences()
    ctx = BindingContext(controls=controls, store=store, viewer=viewer)

    for spec in SHORTCUTS:
        if spec.scope != "viewer" or spec.get_callback is None:
            continue
        prefs.bind(viewer, spec.id, _reporting(spec, spec.get_callback(ctx)))


def dropdown_skip_keys() -> set[int]:
    """Qt key codes the keypoint dropdown must not use for type-ahead search.

    A QComboBox with focus jumps to the first item starting with a typed letter, so a
    plain letter bound to a plugin command (S for next keypoint, say) would select a
    bodypart instead. Every key bound without modifiers is passed on instead.
    """
    from qtpy.QtGui import QKeySequence

    codes: set[int] = set()
    for keys in input_preferences().effective_bindings().values():
        for key in keys:
            if "+" in key.strip("+") or is_pointer_chord(key):  # has modifiers, or is no key
                continue
            sequence = QKeySequence(key)
            if sequence.count() == 0:
                continue
            codes.add(int(sequence[0].key().value))  # QKeyCombination -> Qt.Key
    return codes


# ------- Global keybinds that apply to all points layers, e.g. toggling edge color -------


# border widths a toggle hid, per layer, so showing the borders again puts them back
_hidden_border_widths: weakref.WeakKeyDictionary[Points, np.ndarray] = weakref.WeakKeyDictionary()


def toggle_edge_color(layer):
    """Hide or show the point borders (the edge colour) of a Points layer.

    Hiding remembers the widths and showing restores them; points added in between get
    the widest of them. A layer that has never shown borders gets 2 px, or a tenth of
    the point size when its widths are relative. Points added later follow the toggle.
    """
    # napari also applies current_border_width to the selected points, so set it first
    widths = np.asarray(layer.border_width, dtype=float)
    if np.any(widths > 0):
        _hidden_border_widths[layer] = widths.copy()
        layer.current_border_width = 0
        layer.border_width = np.zeros_like(widths)
        return
    default = 0.1 if layer.border_width_is_relative else 2.0
    saved = _hidden_border_widths.pop(layer, None)
    if saved is not None and saved.shape == widths.shape:
        shown = saved
    elif saved is not None and saved.size:
        shown = np.full_like(widths, saved.max())
    else:
        shown = np.full_like(widths, default)
    layer.current_border_width = float(shown.max()) if shown.size else default
    layer.border_width = shown


def install_global_points_keybindings() -> None:
    global _global_points_bindings_installed
    if _global_points_bindings_installed:
        return

    prefs = input_preferences()
    for spec in SHORTCUTS:
        if spec.scope == "global-points" and spec.action == ShortcutAction.TOGGLE_EDGE_COLOR:
            prefs.bind(Points, spec.id, toggle_edge_color)

    _global_points_bindings_installed = True
