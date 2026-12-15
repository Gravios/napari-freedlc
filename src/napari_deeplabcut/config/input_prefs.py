"""User-configurable key bindings: commands, overrides, layouts, and live rebinding.

Modelled on the input preferences of neurosuite-3's klusters:

- Every shortcut of :mod:`.keybinds` is a **command** with a stable id
  (``navigation.next_frame``) and the keys it ships with. As in klusters, the
  mouse buttons and the wheel are rebindable the same way: a mouse command ships
  with button or wheel *chords* (``"Alt+LeftButton"``, ``"Ctrl+Wheel"``; see
  :mod:`.chords`) and takes only chords of its own device.
- The user's changes are stored as **overrides**: only the commands they rebound,
  as the keys they chose (an empty tuple unbinds a command). A command left alone
  follows its shipped default, so a default changed in a later release reaches
  everyone who never touched it.
- A **layout** is a named set of overrides that can be saved, applied, and shared
  as a small TOML file (``export_layout`` / ``import_layout``).
- Every key the plugin binds goes through :meth:`InputPreferences.bind`, which
  records it, so applying new preferences re-binds live: the old keys are released
  (restoring whatever napari had bound there before) and the new ones bound.

Overrides and layouts persist in QSettings, next to the plugin's other settings.
"""

from __future__ import annotations

import functools
import json
import logging
import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from napari_deeplabcut.config.chords import canonical_chord, is_pointer_chord
from napari_deeplabcut.events import KeybindingsChanged, app_bus

from .chords import chord_device

logger = logging.getLogger(__name__)

__all__ = [
    "Command",
    "Layout",
    "InputPreferences",
    "canonical_key",
    "input_preferences",
    "export_layout",
    "import_layout",
]

_OVERRIDES_KEY = "napari_deeplabcut/input/overrides"
_LAYOUTS_KEY = "napari_deeplabcut/input/layouts"
#: keys a command may hold; the dialog shows this many slots
MAX_KEYS_PER_COMMAND = 2


def canonical_key(key: str) -> str:
    """The stored spelling of a key or chord.

    A key is spelled the napari way (``"Shift-Right"`` and ``"Shift+Right"`` ->
    ``"Shift+Right"``); a mouse or wheel chord as :func:`.chords.canonical_chord` does.

    Raises:
        ValueError: if ``key`` is neither a key napari can bind nor a chord.
    """

    if is_pointer_chord(key):
        return canonical_chord(key)
    from napari.utils.key_bindings import KeyCode, coerce_keybinding

    try:
        binding = coerce_keybinding(key)
    except Exception as err:  # napari raises several types for unparseable keys
        raise ValueError(f"not a key napari can bind: {key!r}") from err
    # napari is lenient: "Shift+Nonsense" parses as "Shift+" (an unknown key). Only one
    # combination ("Ctrl+K Ctrl+S" is two) with a real, non-modifier key is bindable.
    modifiers = {KeyCode.Shift, KeyCode.Ctrl, KeyCode.Alt, KeyCode.Meta}
    parts = getattr(binding, "parts", [])
    if len(parts) != 1 or parts[0].key in (None, KeyCode.UNKNOWN) or parts[0].key in modifiers:
        raise ValueError(f"not a key napari can bind: {key!r}")
    return str(binding)


def _canonical_keys(keys: Iterable[str]) -> tuple[str, ...]:
    out: list[str] = []
    for key in keys:
        text = canonical_key(key)
        if text not in out:
            out.append(text)
    return tuple(out)


@dataclass(frozen=True)
class Command:
    """One rebindable shortcut."""

    id: str
    label: str
    group: str
    scope: str
    default_keys: tuple[str, ...]
    when: str | None = None
    device: str = "key"  # "key", or "button" / "wheel" for a mouse command (dispatched by the mouse scheme)


@dataclass
class Layout:
    """A named set of overrides (command id -> keys), the diff from the shipped defaults."""

    name: str
    bindings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    description: str = ""


@dataclass
class _Binding:
    provider: weakref.ref
    command_id: str
    callback: Callable
    keys: list[str] = field(default_factory=list)
    previous: dict[str, Callable | None] = field(default_factory=dict)


class _QSettingsStore:
    """Where overrides and layouts persist: QSettings, as JSON text."""

    def read(self, key: str) -> str | None:
        from qtpy.QtCore import QSettings

        value = QSettings().value(key, None)
        return None if value is None else str(value)

    def write(self, key: str, value: str) -> None:
        from qtpy.QtCore import QSettings

        QSettings().setValue(key, value)


class InputPreferences:
    """The commands, the user's overrides and layouts, and the keys bound from them."""

    def __init__(self, commands: Iterable[Command], store=None):
        self._commands: dict[str, Command] = {}
        for command in commands:
            if command.id in self._commands:
                raise ValueError(f"duplicate command id {command.id!r}")
            self._commands[command.id] = command
        self._store = store if store is not None else _QSettingsStore()
        self._overrides: dict[str, tuple[str, ...]] = {}
        self._layouts: dict[str, Layout] = {}
        self._bindings: list[_Binding] = []
        self._load()

    # ------------------------------------------------------------------ commands
    def commands(self) -> list[Command]:
        return list(self._commands.values())

    def command(self, command_id: str) -> Command:
        return self._commands[command_id]

    def effective_keys(self, command_id: str) -> tuple[str, ...]:
        """The keys bound to ``command_id``: the user's override, else the shipped default."""
        if command_id in self._overrides:
            return self._overrides[command_id]
        return self._commands[command_id].default_keys

    def effective_bindings(self) -> dict[str, tuple[str, ...]]:
        return {command_id: self.effective_keys(command_id) for command_id in self._commands}

    # ----------------------------------------------------------------- overrides
    def overrides(self) -> dict[str, tuple[str, ...]]:
        return dict(self._overrides)

    def diff_from_defaults(self, bindings: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
        """The entries of ``bindings`` (command id -> keys) that differ from the defaults.

        Unknown command ids and keys napari cannot bind are dropped, keys are spelled
        the napari way, and at most :data:`MAX_KEYS_PER_COMMAND` are kept per command.
        """
        out: dict[str, tuple[str, ...]] = {}
        for command_id, keys in bindings.items():
            command = self._commands.get(command_id)
            if command is None:
                logger.info("Ignoring a binding for unknown command %r", command_id)
                continue
            clean: list[str] = []
            for key in keys:
                try:
                    text = canonical_key(key)
                except ValueError:
                    logger.warning("Ignoring key %r of %s: napari cannot bind it", key, command_id)
                    continue
                if chord_device(text) != command.device:
                    logger.warning("Ignoring %r of %s: it takes a %s", key, command_id, command.device)
                    continue
                if text not in clean:
                    clean.append(text)
            clean_keys = tuple(clean[:MAX_KEYS_PER_COMMAND])
            if clean_keys != command.default_keys:
                out[command_id] = clean_keys
        return out

    def set_bindings(self, bindings: Mapping[str, Iterable[str]]) -> None:
        """Make ``bindings`` the effective keys (commands not mentioned go back to default),
        persist the result, and re-bind every installed key."""
        self._overrides = self.diff_from_defaults(bindings)
        self._save_overrides()
        self.rebind_all()

    def reset_all(self) -> None:
        self.set_bindings({})

    # ------------------------------------------------------------------- layouts
    def layouts(self) -> dict[str, Layout]:
        return dict(self._layouts)

    def save_layout(self, layout: Layout) -> None:
        if not layout.name.strip():
            raise ValueError("a layout needs a name")
        self._layouts[layout.name] = Layout(
            name=layout.name, bindings=self.diff_from_defaults(layout.bindings), description=layout.description
        )
        self._save_layouts()

    def delete_layout(self, name: str) -> None:
        if self._layouts.pop(name, None) is not None:
            self._save_layouts()

    def rename_layout(self, old: str, new: str) -> None:
        if not new.strip():
            raise ValueError("a layout needs a name")
        if new in self._layouts and new != old:
            raise ValueError(f"a layout named {new!r} exists")
        layout = self._layouts.pop(old)
        layout.name = new
        self._layouts[new] = layout
        self._save_layouts()

    # ----------------------------------------------------------------- conflicts
    def conflicts(self, bindings: Mapping[str, Iterable[str]] | None = None) -> dict[str, list[str]]:
        """Keys bound to more than one command (key -> command ids), for ``bindings`` or the current keys.

        Every plugin command can be live at once (a keypoint layer selected, the tracking
        widget open), so any key used twice is a real clash: only one command gets it.
        """
        bindings = self.effective_bindings() if bindings is None else bindings
        users: dict[str, list[str]] = {}
        for command_id, keys in bindings.items():
            for key in keys:
                try:
                    text = canonical_key(key)
                except ValueError:
                    continue
                if command_id not in users.setdefault(text, []):
                    users[text].append(command_id)
        return {key: ids for key, ids in users.items() if len(ids) > 1}

    def resolve_pointer(self, chord: str | None) -> str | None:
        """The mouse command a button or wheel chord triggers now, or None."""
        if not chord:
            return None
        for command in self._commands.values():
            if command.device != "key" and chord in self.effective_keys(command.id):
                return command.id
        return None

    @staticmethod
    def napari_uses(key: str) -> list[str]:
        """What napari itself does with ``key`` on a keypoint layer (viewer and Points actions).

        Binding a plugin command to such a key replaces that napari action while a
        keypoint layer is selected.
        """
        try:
            text = canonical_key(key)
        except ValueError:
            return []
        if chord_device(text) != "key":
            return []  # the mouse scheme owns the pointer on keypoint layers
        return [description for keys, description in _napari_shortcuts() if text in keys]

    # ----------------------------------------------------------- live bindings
    def bind(self, provider, command_id: str, callback: Callable) -> None:
        """Bind ``command_id``'s keys on ``provider`` (a layer, the viewer, or a layer class).

        The binding is recorded, so :meth:`rebind_all` can move it when the
        preferences change. Binding the same command on the same provider again
        replaces the earlier binding.
        """
        for record in list(self._bindings):
            if record.command_id == command_id and record.provider() is provider:
                self._release(record)
                self._bindings.remove(record)
        record = _Binding(provider=weakref.ref(provider), command_id=command_id, callback=callback)
        self._attach(record)
        self._bindings.append(record)

    def rebind_all(self) -> None:
        """Re-bind every recorded binding to the current keys, then publish :class:`KeybindingsChanged`.

        The event goes on the process-wide :func:`~napari_deeplabcut.events.app_bus`; dialogs
        and tooltips that list keys subscribe to it.
        """
        # imported here: the events need Qt, which this module keeps out of its import (as napari)

        self._bindings = [record for record in self._bindings if record.provider() is not None]
        for record in reversed(self._bindings):  # release last-bound first, so restores unwind
            self._release(record)
        for record in self._bindings:
            self._attach(record)
        app_bus().publish(KeybindingsChanged())

    def _attach(self, record: _Binding) -> None:
        provider = record.provider()
        if provider is None or self._commands[record.command_id].device != "key":
            return
        keymap = _keymap_of(provider)
        record.keys, record.previous = [], {}
        for key in self.effective_keys(record.command_id):
            if keymap is not None:
                from napari.utils.key_bindings import coerce_keybinding

                record.previous[key] = keymap.get(coerce_keybinding(key))
            try:
                provider.bind_key(key, record.callback, overwrite=True)
            except Exception:
                logger.warning("Could not bind %s to %s", key, record.command_id, exc_info=True)
                continue
            record.keys.append(key)

    @staticmethod
    def _release(record: _Binding) -> None:
        provider = record.provider()
        if provider is None:
            return
        for key in record.keys:
            previous = record.previous.get(key)
            try:
                if previous is not None:
                    provider.bind_key(key, previous, overwrite=True)  # what napari had there before
                else:
                    provider.bind_key(key, None)
            except Exception:
                logger.debug("Could not release %s of %s", key, record.command_id, exc_info=True)
        record.keys, record.previous = [], {}

    # ---------------------------------------------------------------- persistence
    def _load(self) -> None:
        overrides = _read_json(self._store, _OVERRIDES_KEY)
        if isinstance(overrides, dict):
            self._overrides = self.diff_from_defaults(
                {k: v for k, v in overrides.items() if isinstance(v, list | tuple)}
            )
        layouts = _read_json(self._store, _LAYOUTS_KEY)
        if isinstance(layouts, dict):
            for name, entry in layouts.items():
                if not isinstance(entry, dict) or not str(name).strip():
                    continue
                bindings = entry.get("bindings", {})
                if not isinstance(bindings, dict):
                    continue
                self._layouts[str(name)] = Layout(
                    name=str(name),
                    bindings=self.diff_from_defaults(
                        {k: v for k, v in bindings.items() if isinstance(v, list | tuple)}
                    ),
                    description=str(entry.get("description", "")),
                )

    def _save_overrides(self) -> None:
        self._store.write(_OVERRIDES_KEY, json.dumps({k: list(v) for k, v in sorted(self._overrides.items())}))

    def _save_layouts(self) -> None:
        payload = {
            name: {"description": layout.description, "bindings": {k: list(v) for k, v in layout.bindings.items()}}
            for name, layout in sorted(self._layouts.items())
        }
        self._store.write(_LAYOUTS_KEY, json.dumps(payload))


def _read_json(store, key: str):
    text = store.read(key)
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        logger.warning("Ignoring unreadable input preferences under %s", key)
        return None


def _keymap_of(provider) -> dict | None:
    """The keymap ``provider.bind_key`` writes to: a class's ``class_keymap``, an instance's ``keymap``."""
    keymap = getattr(provider, "class_keymap" if isinstance(provider, type) else "keymap", None)
    return keymap if isinstance(keymap, dict) else None


@functools.lru_cache(maxsize=1)
def _napari_shortcuts() -> list[tuple[set[str], str]]:
    """napari's own shortcuts that are live on a keypoint layer: viewer and Points actions."""
    try:
        import napari.components  # noqa: F401 -- registers the viewer actions
        import napari.layers  # noqa: F401 -- registers the layer actions
        from napari.settings import get_settings
        from napari.utils.action_manager import action_manager
    except Exception:
        return []
    shortcuts = get_settings().shortcuts.shortcuts
    out = []
    for name, action in getattr(action_manager, "_actions", {}).items():
        provider = getattr(getattr(action, "keymapprovider", None), "__name__", "")
        if provider not in {"ViewerModel", "Points", "Layer"}:
            continue
        keys = set()
        for key in shortcuts.get(name, []):
            try:
                keys.add(canonical_key(str(key)))
            except ValueError:
                continue
        if keys:
            description = getattr(action, "description", None) or name
            out.append((keys, f"napari: {description}"))
    return out


# ------------------------------------------------------------------------ layout files
def export_layout(layout: Layout, path: str | Path) -> None:
    """Write ``layout`` as a small TOML file another machine can import."""
    lines = [
        "# napari-freedlc keymap layout",
        f"name = {json.dumps(layout.name)}",
        f"description = {json.dumps(layout.description)}",
        "",
        "[bindings]",
    ]
    for command_id, keys in sorted(layout.bindings.items()):
        lines.append(f"{json.dumps(command_id)} = [{', '.join(json.dumps(k) for k in keys)}]")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def import_layout(path: str | Path) -> Layout:
    """Read a layout written by :func:`export_layout`.

    Raises:
        ValueError: if the file is not such a layout.
    """
    try:
        import tomllib
    except ImportError:  # Python 3.10
        import tomli as tomllib

    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as err:
        raise ValueError(f"{path}: not a keymap layout ({err})") from err
    name = data.get("name")
    bindings = data.get("bindings", {})
    if not isinstance(name, str) or not name.strip() or not isinstance(bindings, dict):
        raise ValueError(f"{path}: a keymap layout needs a `name` and a `[bindings]` table")
    clean = {
        str(k): tuple(str(key) for key in v)
        for k, v in bindings.items()
        if isinstance(v, list) and all(isinstance(key, str) for key in v)
    }
    return Layout(name=name.strip(), bindings=clean, description=str(data.get("description", "")))


# ------------------------------------------------------------------------ the instance
_instance: InputPreferences | None = None


def input_preferences() -> InputPreferences:
    """The process-wide preferences, built from the shortcut table on first use."""
    global _instance
    if _instance is None:
        from .keybinds import all_commands

        _instance = InputPreferences(all_commands())
    return _instance
