"""The package's module layers: a module imports from its own layer or the layers below.

Layers, top first (``docs/architecture.md``):

* **top** -- the plugin's entry points: the package root, ``_widgets``, ``widget_factory``,
  ``_reader``, ``_writer``, ``tracking._widgets``, ``config._autostart``;
* **ui** -- Qt panels and dialogs, input: ``ui``, ``tracking.ui``, ``config.keybinds``,
  ``config.input_prefs``;
* **core** -- data, layers, files, no widgets: ``core``, ``tracking.core``, the rest of ``config``;
* **adapters** -- ``napari_compat``, ``utils``;
* **events** -- the event bus and napari adapter.

Anything a lower layer must tell a higher one goes out as an event, or is handed in by
the higher layer (``ui/layer_input.py``). Runtime imports count, those inside functions
too; imports under ``TYPE_CHECKING`` do not.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
NAME = PACKAGE.name

LAYERS: list[tuple[str, list[str]]] = [
    (
        "top",
        [
            "",
            "_widgets",
            "widget_factory",
            "_reader",
            "_writer",
            "tracking._widgets",
            "config._autostart",
        ],
    ),
    ("ui", ["ui", "tracking.ui", "config.keybinds", "config.input_prefs"]),
    ("core", ["core", "tracking.core", "tracking", "config"]),
    ("adapters", ["napari_compat", "utils"]),
    ("events", ["events"]),
]


def _modules() -> dict[str, Path]:
    found = {}
    for path in PACKAGE.rglob("*.py"):
        if "_tests" in path.parts or "__pycache__" in path.parts:
            continue
        parts = list(path.relative_to(PACKAGE.parent).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        found[".".join(parts)] = path
    return found


def _layer(module: str) -> int:
    rel = module[len(NAME) + 1 :] if module != NAME else ""
    best, length = None, -1
    for rank, (_name, prefixes) in enumerate(LAYERS):
        for prefix in prefixes:
            hit = rel == prefix or (prefix and rel.startswith(prefix + ".")) or (prefix == "" and rel == "")
            if hit and len(prefix) > length:
                best, length = rank, len(prefix)
    if best is None:
        raise AssertionError(f"{module} is in no layer: add it to LAYERS in {Path(__file__).name}")
    return best


def _runtime_imports(module: str, path: Path, modules: dict[str, Path]):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child._parent = node  # type: ignore[attr-defined]

    def owner(target: str) -> str | None:
        while target and target not in modules:
            target = target.rpartition(".")[0]
        return target or None

    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        up, type_checking = node, False
        while hasattr(up, "_parent"):
            up = up._parent
            if isinstance(up, ast.If) and "TYPE_CHECKING" in ast.unparse(up.test):
                type_checking = True
        if type_checking:
            continue
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        else:
            if node.level:
                base = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
                base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                stem = ".".join(base + ([node.module] if node.module else []))
            else:
                stem = node.module or ""
            targets = [f"{stem}.{alias.name}" for alias in node.names] + [stem]
        for target in {owner(t) for t in targets} - {None, module}:
            if target.startswith(NAME):
                yield target, node.lineno


def test_every_module_imports_only_from_its_layer_or_below():
    modules = _modules()
    upward = []
    for module, path in sorted(modules.items()):
        mine = _layer(module)
        for target, line in sorted(set(_runtime_imports(module, path, modules))):
            if _layer(target) < mine:
                upward.append(f"{module}:{line} ({LAYERS[mine][0]}) imports {target} ({LAYERS[_layer(target)][0]})")
    assert not upward, "imports up the layers:\n" + "\n".join(upward)


@pytest.mark.parametrize("module", ["core", "tracking.core"])
def test_the_core_layer_imports_no_qt_widgets(module):
    # core may use QtCore (timers, signals); widgets belong to ui
    modules = _modules()
    offenders = []
    for name, path in modules.items():
        if not (name == f"{NAME}.{module}" or name.startswith(f"{NAME}.{module}.")):
            continue
        if "QtWidgets" in path.read_text(encoding="utf-8"):
            offenders.append(name)
    assert not offenders, f"Qt widgets imported in the core layer: {offenders}"


# ---------------------------------------------------------------------------- layer metadata
#: Modules that may read or write ``layer.metadata`` itself: the accessors
#: (core/layer_record.py), the Pydantic model of the same dict (core/metadata.py), and
#: napari's quarantine, and the diagnostics report (utils/debug.py, below core, lists the
#: keys it finds). Everything else goes through ``core.layer_record``.
METADATA_MODULES = ("core.layer_record", "core.metadata", "napari_compat", "utils.debug")

#: ``x.metadata`` that is not a layer's: napari's event emitter, and the tracker's own inputs.
NOT_LAYER_METADATA = {"layer.events", "inputs"}


def _metadata_accesses(path: Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Attribute) and node.attr == "metadata":
            owner = ast.unparse(node.value)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "metadata"
        ):
            owner = ast.unparse(node.args[0])
        else:
            continue
        if owner not in NOT_LAYER_METADATA:
            found.append(f"{path.name}:{node.lineno} {owner}.metadata")
    return found


def test_only_the_accessors_touch_layer_metadata():
    offending = []
    for module, path in sorted(_modules().items()):
        short = module.removeprefix(NAME + ".")
        if any(short == m or short.startswith(m + ".") for m in METADATA_MODULES):
            continue
        offending += _metadata_accesses(path)
    assert not offending, "use core.layer_record's accessors:\n" + "\n".join(offending)


# ---------------------------------------------------------------------------- errors and timing
def _silent_broad_handlers(path: Path) -> list[str]:
    """``except Exception`` (or bare) handlers that neither log nor raise."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if node.type is not None and ast.unparse(node.type) not in ("Exception", "BaseException"):
            continue
        body = ast.Module(body=node.body, type_ignores=[])
        logs = any(  # logged, or reported to the user (ui/errors.py) or the bus's error handler
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Call)
            and any(word in ast.unparse(s.value.func) for word in ("log", "report"))
            for s in node.body
        )
        raises = any(isinstance(s, ast.Raise) for s in ast.walk(body))
        if not logs and not raises:
            found.append(f"{path.name}:{node.lineno}")
    return found


#: the debug recorder is a logging handler: logging from it would recurse
QUIET_MODULES = ("utils.debug",)


def test_no_broad_exception_is_caught_silently():
    """A broad handler logs or reports what it caught (or re-raises); quiet ones name what they expect."""
    offending = []
    for module, path in sorted(_modules().items()):
        if module.removeprefix(NAME + ".") in QUIET_MODULES:
            continue
        offending += _silent_broad_handlers(path)
    assert not offending, "narrow these handlers or log what they catch:\n" + "\n".join(offending)


def test_work_is_deferred_through_one_scheduler():
    """Only utils/qt_timers.py calls QTimer.singleShot; everything else uses ``later`` or OwnedTimersMixin."""
    offending = []
    for module, path in sorted(_modules().items()):
        if module.endswith("utils.qt_timers"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "singleShot":
                offending.append(f"{path.name}:{node.lineno}")
    assert not offending, "use utils.qt_timers.later:\n" + "\n".join(offending)
