# ruff: noqa: E501, B007 -- a measuring script
"""AST audit of a Python package: complexity, structure, coupling, risky patterns.

python ast_audit.py <package dir> <out.json>
"""

from __future__ import annotations

import ast
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
pkg = root.name
out_path = Path(sys.argv[2])

files = sorted(p for p in root.rglob("*.py") if "_tests" not in p.parts and "__pycache__" not in p.parts)
test_files = sorted(p for p in root.rglob("*.py") if "_tests" in p.parts and "__pycache__" not in p.parts)


def modname(p: Path) -> str:
    rel = p.relative_to(root.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def resolve(mod: str, level: int, name: str | None, is_pkg: bool) -> str:
    if level == 0:
        return name or ""
    base = mod.split(".")
    if not is_pkg:
        base = base[:-1]
    base = base[: len(base) - (level - 1)] if level > 1 else base
    return ".".join(base + ([name] if name else []))


# ------------------------------------------------------------------ complexity
class Complexity(ast.NodeVisitor):
    def __init__(self):
        self.cc = 1
        self.depth = 0
        self.max_depth = 0

    def _branch(self, node, extra=1):
        self.cc += extra
        self.depth += 1
        self.max_depth = max(self.max_depth, self.depth)
        self.generic_visit(node)
        self.depth -= 1

    def visit_If(self, n):
        self._branch(n)

    def visit_For(self, n):
        self._branch(n)

    visit_AsyncFor = visit_For

    def visit_While(self, n):
        self._branch(n)

    def visit_Try(self, n):
        self._branch(n, len(n.handlers) + (1 if n.orelse else 0))

    visit_TryStar = visit_Try

    def visit_With(self, n):
        self.depth += 1
        self.max_depth = max(self.max_depth, self.depth)
        self.generic_visit(n)
        self.depth -= 1

    def visit_BoolOp(self, n):
        self.cc += len(n.values) - 1
        self.generic_visit(n)

    def visit_IfExp(self, n):
        self.cc += 1
        self.generic_visit(n)

    def visit_comprehension(self, n):
        self.cc += 1 + len(n.ifs)
        self.generic_visit(n)

    def visit_Match(self, n):
        self.cc += len(n.cases)
        self.generic_visit(n)

    # nested defs are measured on their own
    def visit_FunctionDef(self, n):
        pass

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, n):
        pass


def complexity(fn) -> tuple[int, int]:
    c = Complexity()
    for stmt in fn.body:
        c.visit(stmt)
    return c.cc, c.max_depth


def norm_hash(fn) -> str:
    """Hash of a function body with names normalised (finds copy-paste)."""

    class N(ast.NodeTransformer):
        def visit_Name(self, n):
            return ast.copy_location(ast.Name(id="_", ctx=n.ctx), n)

        def visit_arg(self, n):
            return ast.copy_location(ast.arg(arg="_"), n)

        def visit_Constant(self, n):
            if isinstance(n.value, str):
                return ast.copy_location(ast.Constant(value="s"), n)
            return n

    body = [
        N().visit(ast.parse(ast.unparse(s)))
        for s in fn.body
        if not (isinstance(s, ast.Expr) and isinstance(getattr(s, "value", None), ast.Constant))
    ]
    text = "\n".join(ast.dump(b) for b in body)
    return hashlib.sha1(text.encode()).hexdigest() if len(text) > 400 else ""


functions, classes, imports, deferred_imports = [], [], collections.defaultdict(set), collections.defaultdict(list)
private_access = collections.Counter()
private_where = collections.defaultdict(set)
broad_except = []
getattr_calls = collections.Counter()
module_state = []
global_stmts = []
monkeypatch = []
defined = {}
names_used = collections.Counter()
attrs_used = collections.Counter()
todo = []
commented_code = collections.Counter()
metadata_keys = collections.defaultdict(set)
event_styles = collections.Counter()
event_where = collections.defaultdict(collections.Counter)
qt_direct = []
timers = collections.Counter()
bodies = collections.defaultdict(list)
module_docs = {}
loc = {}

CODE_RE = re.compile(
    r"^\s*#\s*(?:[a-zA-Z_][\w\.]*\s*(?:=|\()|if |for |return |self\.|from |import |def |class |QTimer)"
)

for p in files:
    mod = modname(p)
    src = p.read_text(encoding="utf-8")
    loc[mod] = sum(1 for line in src.splitlines() if line.strip() and not line.strip().startswith("#"))
    for i, line in enumerate(src.splitlines(), 1):
        if re.search(r"\b(TODO|FIXME|XXX|HACK)\b", line):
            todo.append((mod, i, line.strip()[:140]))
        if CODE_RE.match(line):
            commented_code[mod] += 1
    tree = ast.parse(src)
    module_docs[mod] = (ast.get_docstring(tree) or "").split("\n")[0][:160]
    is_pkg = p.name == "__init__.py"

    # parent links
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child._parent = node

    def enclosing_function(node):
        while hasattr(node, "_parent"):
            node = node._parent
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node
        return None

    for node in ast.walk(tree):
        # imports
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            targets = []
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            else:
                base = resolve(mod, node.level, node.module, is_pkg)
                targets = [base] + [f"{base}.{a.name}" for a in node.names]
            fn = enclosing_function(node)
            in_type_checking = False
            q = node
            while hasattr(q, "_parent"):
                q = q._parent
                if isinstance(q, ast.If) and "TYPE_CHECKING" in ast.unparse(q.test):
                    in_type_checking = True
            for t in targets:
                if t.startswith(pkg):
                    imports[mod].add(t)
                    if fn is not None:
                        deferred_imports[mod].append((fn.name, t))
                if t.split(".")[0] in ("PySide6", "PyQt6", "PyQt5", "PySide2"):
                    qt_direct.append((mod, t))
        # functions
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cc, depth = complexity(node)
            length = (node.end_lineno or node.lineno) - node.lineno + 1
            parent = getattr(node, "_parent", None)
            owner = parent.name if isinstance(parent, ast.ClassDef) else None
            nested = enclosing_function(node) is not None
            functions.append(
                dict(
                    mod=mod,
                    name=node.name,
                    cls=owner,
                    line=node.lineno,
                    length=length,
                    cc=cc,
                    depth=depth,
                    args=len(node.args.args) + len(node.args.kwonlyargs),
                    nested=nested,
                    doc=bool(ast.get_docstring(node)),
                )
            )
            if not nested:
                defined.setdefault(node.name, []).append((mod, owner))
            h = norm_hash(node)
            if h:
                bodies[h].append(f"{mod}:{owner + '.' if owner else ''}{node.name}")
        if isinstance(node, ast.ClassDef):
            methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            classes.append(
                dict(
                    mod=mod,
                    name=node.name,
                    line=node.lineno,
                    length=(node.end_lineno or node.lineno) - node.lineno + 1,
                    methods=len(methods),
                    bases=[ast.unparse(b) for b in node.bases],
                )
            )
            defined.setdefault(node.name, []).append((mod, None))
        # names and attributes used
        if isinstance(node, ast.Name):
            names_used[node.id] += 1
        if isinstance(node, ast.Attribute):
            attrs_used[node.attr] += 1
            a = node.attr
            if a.startswith("_") and not a.startswith("__"):
                base = node.value
                base_txt = ast.unparse(base)
                if base_txt not in ("self", "cls") and not base_txt.startswith("self._"):
                    private_access[a] += 1
                    private_where[a].add(mod)
        # broad excepts
        if isinstance(node, ast.ExceptHandler):
            t = ast.unparse(node.type) if node.type else "<bare>"
            if t in ("<bare>", "Exception", "BaseException") or "Exception" in t.split(","):
                body = node.body
                swallow = all(
                    isinstance(s, (ast.Pass, ast.Continue))
                    or (isinstance(s, ast.Return) and s.value is None)
                    or (isinstance(s, ast.Return) and isinstance(s.value, ast.Constant))
                    for s in body
                )
                logs = any("log" in ast.unparse(s).lower() for s in body)
                broad_except.append((mod, node.lineno, t, "swallow" if swallow else ("log" if logs else "handle")))
        # getattr / hasattr defensiveness
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("getattr", "hasattr", "setattr")
        ):
            getattr_calls[(mod, node.func.id)] += 1
        # metadata keys
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            if "metadata" in ast.unparse(node.value):
                metadata_keys[node.slice.value].add(mod)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "setdefault", "pop")
        ):
            if (
                "metadata" in ast.unparse(node.func.value)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                metadata_keys[node.args[0].value].add(mod)
        # event paradigms
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            f = ast.unparse(node.func)
            if f.endswith(".connect"):
                kind = "napari events.X.connect" if ".events." in f else "Qt signal .connect"
                event_styles[kind] += 1
                event_where[kind][mod] += 1
            elif f.endswith(".subscribe") and "bus" in f.lower():
                event_styles["plugin bus.subscribe"] += 1
                event_where["plugin bus.subscribe"][mod] += 1
            elif f.endswith(".publish"):
                event_styles["plugin bus.publish"] += 1
                event_where["plugin bus.publish"][mod] += 1
            elif f.endswith("callbacks.append"):
                event_styles["napari mouse/key callbacks"] += 1
                event_where["napari mouse/key callbacks"][mod] += 1
            elif f.endswith("bind_key"):
                event_styles["napari bind_key"] += 1
                event_where["napari bind_key"][mod] += 1
            if f in ("QTimer.singleShot",) or f.endswith(".singleShot"):
                timers[mod] += 1
        # module-level state and globals
        if isinstance(node, ast.Global):
            global_stmts.append((mod, node.lineno, node.names))
        # monkeypatching other objects' attributes (assignment to X.attr where X is not self/cls/local-ish)
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Attribute):
                    base = ast.unparse(t.value)
                    fn = enclosing_function(node)
                    if base not in ("self", "cls") and not base.startswith("self.") and base[:1].isupper():
                        monkeypatch.append((mod, node.lineno, f"{base}.{t.attr}"))
    for stmt in tree.body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            value = stmt.value
            if value is not None and isinstance(value, (ast.Dict, ast.List, ast.Set, ast.Call)):
                tgt = stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target
                name = ast.unparse(tgt)
                call = ast.unparse(value.func) if isinstance(value, ast.Call) else type(value).__name__
                if isinstance(value, ast.Call) and not re.search(
                    r"dict|list|set|defaultdict|Counter|WeakSet|WeakKeyDictionary|WeakValueDictionary|OrderedDict|deque",
                    call,
                ):
                    continue
                if name.isupper():
                    continue  # constants
                module_state.append((mod, stmt.lineno, name, call))

# ------------------------------------------------------------------ import graph
mods = set(loc)


def owner_module(target: str) -> str | None:
    t = target
    while t and t not in mods:
        t = t.rpartition(".")[0]
    return t or None


graph = collections.defaultdict(set)
for m, ts in imports.items():
    for t in ts:
        o = owner_module(t)
        if o and o != m:
            graph[m].add(o)

deferred_graph = collections.defaultdict(set)
for m, lst in deferred_imports.items():
    for _fn, t in lst:
        o = owner_module(t)
        if o and o != m:
            deferred_graph[m].add(o)

# strongly connected components (Tarjan) on the full graph
index, low, onstack, stack, sccs, counter = {}, {}, set(), [], [], [0]
sys.setrecursionlimit(10000)


def strong(v):
    index[v] = low[v] = counter[0]
    counter[0] += 1
    stack.append(v)
    onstack.add(v)
    for w in graph.get(v, ()):
        if w not in index:
            strong(w)
            low[v] = min(low[v], low[w])
        elif w in onstack:
            low[v] = min(low[v], index[w])
    if low[v] == index[v]:
        comp = []
        while True:
            w = stack.pop()
            onstack.discard(w)
            comp.append(w)
            if w == v:
                break
        if len(comp) > 1:
            sccs.append(sorted(comp))


for v in sorted(mods):
    if v not in index:
        strong(v)


def layer(m: str) -> str:
    parts = m.split(".")
    return parts[1] if len(parts) > 1 else "<root>"


layer_edges = collections.Counter()
layer_examples = collections.defaultdict(set)
for m, ts in graph.items():
    for t in ts:
        a, b = layer(m), layer(t)
        if a != b:
            layer_edges[(a, b)] += 1
            layer_examples[(a, b)].add(f"{m} -> {t}")

fan_in = collections.Counter()
for m, ts in graph.items():
    for t in ts:
        fan_in[t] += 1
fan_out = {m: len(ts) for m, ts in graph.items()}

# ------------------------------------------------------------------ dead code
test_text = "\n".join(p.read_text(encoding="utf-8") for p in test_files)
src_text = {modname(p): p.read_text(encoding="utf-8") for p in files}
all_src = "\n".join(src_text.values())
dead, test_only = [], []
for name, where in defined.items():
    if name.startswith("__") or name in ("main",):
        continue
    if name.startswith(("visit_", "test_")):
        continue
    pattern = re.compile(r"\b" + re.escape(name) + r"\b")
    n_src = len(pattern.findall(all_src))
    defs = len(where)
    if n_src <= defs:  # only its own definition(s)
        n_test = len(pattern.findall(test_text))
        # napari / Qt callback names are called by the framework
        if re.match(
            r"^(on_|_on_|event|eventFilter|paintEvent|closeEvent|keyPressEvent|mouse|resizeEvent|showEvent|hideEvent|changeEvent|focus|napari_|_get_|get_reader|get_writer|write_|read_)",
            name,
        ):
            continue
        (test_only if n_test else dead).append((name, where[0][0], where[0][1]))

dups = {h: v for h, v in bodies.items() if len(v) > 1}

result = dict(
    files=len(files),
    test_files=len(test_files),
    loc=loc,
    total_loc=sum(loc.values()),
    functions=functions,
    classes=classes,
    sccs=sccs,
    deferred_imports={
        m: sorted(set(f"{fn} -> {owner_module(t)}" for fn, t in v if owner_module(t)))
        for m, v in deferred_imports.items()
    },
    layer_edges={f"{a} -> {b}": n for (a, b), n in layer_edges.most_common()},
    layer_examples={f"{a} -> {b}": sorted(v)[:6] for (a, b), v in layer_examples.items()},
    fan_in=fan_in.most_common(25),
    fan_out=sorted(fan_out.items(), key=lambda kv: -kv[1])[:25],
    private_access=private_access.most_common(60),
    private_where={k: sorted(v) for k, v in private_where.items()},
    broad_except=broad_except,
    getattr_calls={f"{m}:{f}": n for (m, f), n in getattr_calls.most_common(40)},
    module_state=module_state,
    global_stmts=global_stmts,
    monkeypatch=monkeypatch,
    dead=sorted(dead),
    test_only=sorted(test_only),
    todo=todo,
    commented_code=commented_code.most_common(25),
    metadata_keys={k: sorted(v) for k, v in sorted(metadata_keys.items(), key=lambda kv: -len(kv[1]))},
    event_styles=dict(event_styles),
    event_where={k: v.most_common(12) for k, v in event_where.items()},
    qt_direct=qt_direct,
    timers=timers.most_common(20),
    dups=list(dups.values()),
    module_docs=module_docs,
)
out_path.write_text(json.dumps(result, indent=1, default=str))
print("written", out_path)
