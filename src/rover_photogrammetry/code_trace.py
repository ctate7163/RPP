"""
rover_photogrammetry.code_trace - which code a station step actually ran, and a key of exactly that code (1.1.4.dev22).

A station step (mesh, depthmaps, ods) was keyed on one hash of every ``rover_photogrammetry.ibr`` source (:func:`rover_photogrammetry.ibr.single_sites.code_hash`), so any
change - a comment, the sway videos, a check of finished pictures - made every mesh and panorama again (two to three
hours a Mastcam-Z station).  Now a step's process records the code it runs, and the step is keyed on that code only.

**What is recorded.**  With ``RPP_CODE_TRACE_DIR`` set, :func:`start` (called when ``rpp`` is imported, so a step's
process and each of its worker processes) switches on Python's low-overhead monitoring (``sys.monitoring``, Python
3.12 and later; nothing is recorded on older ones): the first time each code object of the ``rpp`` package starts -
a function, a method, a module's or a class's body, a lambda or comprehension - one line is appended to
``<dir>/<pid>.txt``: its file (relative to the package) and its qualified name.
The code object is then never seen again (``DISABLE``), so the cost is one call per code object, not per call.

**What the key covers** (:func:`trace_key`), from the CURRENT sources, for the recorded files:

- each recorded function or method: its syntax tree (``ast.dump`` - comments, blank lines and line numbers do not
  count; docstrings are dropped).  A nested function, lambda or comprehension counts through the function around it;
  a function that is gone counts as changed;
- every import statement of every recorded module (an import changed can bring other code);
- the module-level and class-level assignments to any name that a recorded function mentions (in its body, its
  defaults or its decorators), then to any name those assignments mention, and so on across the recorded modules (a
  constant changed counts, through other constants too; one nothing reads does not), and every other module-level
  statement (``if``, ``try``, calls);
- the data files :func:`rover_photogrammetry.ibr.single_sites.code_hash` covers.

A change outside that - an unused constant, a function the step never ran, a comment - leaves the key, and the
step is not made again.  Files keyed by their own stamps are left out as before
(:data:`rover_photogrammetry.ibr.single_sites.NOT_IN_CODE_KEY`), and the package's ``__init__.py`` (the version number) and this module.
"""
from __future__ import annotations

import ast
import hashlib
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

ENV = "RPP_CODE_TRACE_DIR"
PACKAGE = Path(__file__).resolve().parent                       # .../rover_photogrammetry


# 1.2.2: two help texts of the station commands said who had asked for the default.  They are in the key of every station, so the key
# reads them as they were
_WHO = ", Christian 10 Nov: "
_OLD_TEXTS = (("(default since 0.96.1: the rover and its deck", "(default since 0.96.1" + _WHO + "the rover and its deck"),
              ("(default 1: the half-resolution frames", "(default 1" + _WHO + "the half-resolution frames"))


def under_the_old_name(text: str) -> str:
    """1.2.2: the package was called ``rpp`` until 1.2.0.  A key of code reads the sources as they were under that name, so the
    new name makes no station again."""
    text = text.replace("rover_photogrammetry", "rpp")
    for new, old in _OLD_TEXTS:
        text = text.replace(new, old)
    return text


_STATE: Dict[str, object] = {}


def _rel(filename: str) -> Optional[str]:
    try:
        p = Path(filename).resolve()
        return p.relative_to(PACKAGE).as_posix()
    except (ValueError, OSError):
        return None


def start() -> bool:
    """Record the package's code objects as they first run, when ``RPP_CODE_TRACE_DIR`` is set; True if recording."""
    from . import env
    d = env.get(ENV)
    mon = getattr(sys, "monitoring", None)
    if not d or mon is None or _STATE.get("on"):
        return bool(_STATE.get("on"))
    tool = None
    for t in (5, 4, 3, 2):
        try:
            mon.use_tool_id(t, "rover_photogrammetry.code_trace")
            tool = t
            break
        except ValueError:
            continue
    if tool is None:
        return False
    Path(d).mkdir(parents=True, exist_ok=True)
    fh = open(Path(d) / f"{os.getpid()}.txt", "a", encoding="utf-8", buffering=1)
    seen_files: Dict[str, Optional[str]] = {}

    def on_start(code, offset):                                  # noqa: ARG001 - the monitoring API's signature
        fn = code.co_filename
        if fn in seen_files:
            rel = seen_files[fn]
        else:
            rel = _rel(fn) if os.path.isabs(fn) else None
            seen_files[fn] = rel
        if rel is not None:
            fh.write(f"{rel}\t{code.co_qualname}\n")
        return mon.DISABLE

    mon.register_callback(tool, mon.events.PY_START, on_start)
    mon.set_events(tool, mon.events.PY_START)
    _STATE.update(on=True, tool=tool, fh=fh)
    return True


def collect(d) -> Dict[str, Dict[str, List[str]]]:
    """The records of every process of a step: {"files": {relpath: [qualnames]}}."""
    files: Dict[str, Set[str]] = {}
    for f in sorted(Path(d).glob("*.txt")):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            files.setdefault(parts[0], set()).add(parts[1])
    return {"files": {k: sorted(v) for k, v in sorted(files.items())}}


def _strip_doc(node):
    body = getattr(node, "body", None)
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        node = type(node)(**{k: getattr(node, k) for k in node._fields})
        node.body = body[1:] or [ast.Pass()]
    return node


def _targets(st) -> Set[str]:
    out: Set[str] = set()
    tg = st.targets if isinstance(st, ast.Assign) else [st.target]
    for t in tg:
        for n in ast.walk(t):
            if isinstance(n, ast.Name):
                out.add(n.id)
    return out


def _outer(q: str) -> str:
    """``f.<locals>.g`` -> ``f``; ``C.m.<locals>.<lambda>`` -> ``C.m``."""
    return q.split(".<locals>", 1)[0]


def _index(tree) -> Dict[str, ast.AST]:
    """{qualname: def node} for the module's functions, classes and methods (nested classes too)."""
    out: Dict[str, ast.AST] = {}

    def walk(body, pre):
        for st in body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[pre + st.name] = st
            elif isinstance(st, ast.ClassDef):
                out[pre + st.name] = st
                walk(st.body, pre + st.name + ".")
    walk(tree.body, "")
    return out


_REFS: Dict[int, tuple] = {}


def _refs(node) -> Set[str]:
    """Every name and attribute a piece of syntax mentions (defaults and decorators included); cached by node."""
    c = _REFS.get(id(node))
    if c is not None and c[0] is node:
        return c[1]
    out = _refs_walk(node)
    _REFS[id(node)] = (node, out)
    return out


def _refs_walk(node) -> Set[str]:
    out: Set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
    return out


def _module_stmts(tree, used_classes: Set[str]):
    """The module-level (and used classes' class-level) statements: [(kind, targets, node)] - kind "always" (imports,
    class headers, every other statement) or "assign" (counts when one of its targets is read); not the defs (they
    count by themselves) nor the docstring."""
    out = []

    def take(body, in_class):
        for i, st in enumerate(body):
            if i == 0 and isinstance(st, ast.Expr) and isinstance(getattr(st, "value", None), ast.Constant):
                continue
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(st, ast.ClassDef):
                if st.name in used_classes:
                    hdr = ast.ClassDef(name=st.name, bases=st.bases, keywords=st.keywords, body=[ast.Pass()],
                                       decorator_list=st.decorator_list, type_params=getattr(st, "type_params", []))
                    out.append(("always", set(), hdr))
                    take(st.body, True)
                continue
            if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                out.append(("assign", _targets(st), st))
                continue
            out.append(("always", set(), st))
    take(tree.body, False)
    return out


_PARSED: Dict[tuple, object] = {}
_STMTS: Dict[tuple, tuple] = {}
_DUMPS: Dict[int, tuple] = {}


def _dump_refs(node):
    """(ast.dump without the docstring, names mentioned) of a def, cached by the node (the parsed trees are cached)."""
    k = id(node)
    if k not in _DUMPS or _DUMPS[k][0] is not node:
        n = _strip_doc(node)
        _DUMPS[k] = (node, ast.dump(n), _refs(n))
    return _DUMPS[k][1], _DUMPS[k][2]


def _dump(node) -> str:
    return _dump_refs(node)[0] if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else _dump_cached(node)


_SDUMPS: Dict[int, tuple] = {}


def _dump_cached(node) -> str:
    k = id(node)
    if k not in _SDUMPS or _SDUMPS[k][0] is not node:
        _SDUMPS[k] = (node, ast.dump(node))
    return _SDUMPS[k][1]


def _parse(p: Path):
    """(tree, index) of a source file, cached by its size and time (a runner keys many stations' records); its bytes
    when it does not parse."""
    st = p.stat()
    k = (str(p), st.st_size, st.st_mtime_ns)
    if k not in _PARSED:
        b = p.read_bytes()
        try:
            tree = ast.parse(b)
            _PARSED[k] = (tree, _index(tree))
        except SyntaxError:
            _PARSED[k] = b
    return _PARSED[k]


# 1.2.2: functions whose text changed and whose work did not: the two of the command line that forward to the studies' commands.
# Every station step passes through them, so their new text would make every station again for nothing.  A key takes the text
# they had: {(file, function): its earlier source}.
KEYED_AS = {
    ("cli.py", "_study_parsers"): '''def _study_parsers(sub) -> None:
    """0.96.0: the study commands - ``calib``, ``zcam-states`` (:mod:`rpp_studies.calibration.cli`) and ``maps``
    (:mod:`rpp_studies.sites.cli`) - are defined by the studies and only forwarded here; without the studies
    installed the commands say so."""
    for mod, names in (("rpp_studies.calibration.cli", ("calib", "zcam-states")), ("rpp_studies.sites.cli", ("maps",))):
        try:
            __import__(mod, fromlist=["add_parsers"]).add_parsers(sub)
        except ImportError:                                            # the studies come with a source checkout
            for n in names:
                q = sub.add_parser(n, help="a research study: needs a source checkout (src/rpp_studies)")
                q.add_argument("_rest", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)   # so the command reaches its message
                q.set_defaults(_missing_study=mod)
''',
    ("cli.py", "_study_command"): '''def _study_command(name: str):
    """The command function of a study command, imported when the command runs."""
    mod = {"calib": "rpp_studies.calibration.cli", "zcam-states": "rpp_studies.calibration.cli",
           "maps": "rpp_studies.sites.cli"}[name]

    def run(a):
        if getattr(a, "_missing_study", None):
            print(f"ERROR: {name} needs {a._missing_study}: the studies come with a source checkout "
                  f"(git clone https://github.com/ctate7163/rpp, then pip install -e .)", file=sys.stderr)
            return 2
        return __import__(mod, fromlist=["COMMANDS"]).COMMANDS[name](a)
    return run
''',
}


# 1.2.2: three stamps are hashes of whole files, notes included.  The notes were rewritten and the code was not (its syntax tree is the same),
# so the stamps of the new files count as those the products carry.  A change of the code gives another stamp, which stands in no line
# here; so does a change of a note alone: then its new stamp takes the place of the left one below
SAME_CODE = {
    "01d98d5a38678b06": "427539270f02bfad",          # sfm/dense.py (rover_photogrammetry.cli.fusion_code)
    "80452ef2ad7f1970": "83e2f5e7c6a247af",          # ibr/station_mesh.py (model_code)
    "a7cc166a324d2689": "e129fe11af6ecac9",          # ibr/rover_fit.py, rover_model.py, rover_deck.py and data/rover (rover_fit.model_stamp)
    "2da55b8ac7abda14": "f93b8a8643d40635",          # ... on Windows, which sorts the files of data/rover in another order
}


def same_code(stamp: str) -> str:
    """The stamp the products of this code carry: ``stamp`` itself, or the earlier one it counts as (:data:`SAME_CODE`)."""
    return SAME_CODE.get(stamp, stamp)


def _as_keyed(rel: str, q: str, node):
    src = KEYED_AS.get((rel, q))
    return ast.parse(src).body[0] if src else node


def trace_key(trace: Dict[str, object], exclude: Iterable[str] = (), data_files: Iterable[Path] = (),
              root: Optional[Path] = None) -> str:
    """The key of the code a recorded step ran, from the current sources (see the module).  ``exclude``: package
    paths (relative, posix) left out; ``data_files``: files whose bytes count."""
    files: Dict[str, List[str]] = trace.get("files") or {}       # type: ignore[assignment]
    skip = set(exclude) | {"__init__.py", "code_trace.py"}
    h = hashlib.sha1()
    mods = {}
    names: Set[str] = set()
    for rel in sorted(files):
        if rel in skip or not rel.endswith(".py"):
            continue
        p = (root or PACKAGE) / rel
        if not p.is_file():
            mods[rel] = None
            continue
        parsed = _parse(p)
        if isinstance(parsed, bytes):
            mods[rel] = parsed
            continue
        tree, idx = parsed
        quals = {_outer(q) for q in files[rel] if q != "<module>"}
        used_classes = {q.split(".")[0] for q in quals if isinstance(idx.get(q.split(".")[0]), ast.ClassDef)}
        funcs = []
        for q in sorted(quals):
            node = idx.get(q)
            if node is None:
                funcs.append(f"{q}:missing")
            elif not isinstance(node, ast.ClassDef):
                node = _strip_doc(_as_keyed(rel, q, node))
                funcs.append(f"{q}:" + under_the_old_name(ast.dump(node)))
                names |= _refs(node)
        mk = (id(tree), frozenset(used_classes))
        if mk not in _STMTS or _STMTS[mk][0] is not tree:
            _STMTS[mk] = (tree, _module_stmts(tree, used_classes))
        mods[rel] = (funcs, _STMTS[mk][1])
    # the module-level assignments that count: those to a name read, then those to a name they read, and so on
    taken = set()
    grew = True
    while grew:
        grew = False
        for rel, m in mods.items():
            if not isinstance(m, tuple):
                continue
            for k, (kind, tg, st) in enumerate(m[1]):
                if (rel, k) in taken:
                    continue
                if kind == "always" or tg & names:
                    taken.add((rel, k))
                    new_ = _refs(st.value if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and st.value is not None else st) - names
                    if new_:
                        names |= new_
                        grew = True
    for rel in sorted(mods):
        m = mods[rel]
        h.update(b"\0F" + rel.encode())
        if m is None:
            h.update(b"missing")
        elif isinstance(m, bytes):
            h.update(m)
        else:
            for f_ in m[0]:
                h.update(b"\0Q" + f_.encode())
            for k, (kind, tg, st) in enumerate(m[1]):
                if (rel, k) in taken:
                    h.update(b"\0M" + under_the_old_name(_dump(st)).encode())
    for f in sorted(Path(x) for x in data_files):
        h.update(b"\0D" + f.name.encode() + (f.read_bytes() if f.is_file() else b"-"))
    return h.hexdigest()[:16]
