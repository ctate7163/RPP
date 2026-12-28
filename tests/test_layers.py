"""The two layers of the package, and the only places where the core reaches further.

    core              src/rover_photogrammetry, without the two folders below        PDS products to an aligned block
    station products  src/rover_photogrammetry/ibr and src/rover_photogrammetry/viewer                experimental, in the same package (the "stations" extra)

Station products may use the core.  The other way round is allowed only in the files listed here, each with its reason.
The authors' studies (``rpp_studies``: research on the data and on methods, and the code that makes the camera models and the mask) are a
package of their own that is not public.  RPP never imports it and never starts it: what happens there cannot change what RPP does.  A new
import against the rule fails this test; so does a listed one that is gone (then take it off the list).  docs/architecture.md says the
same in words."""
import ast
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
PKG = "rover_photogrammetry"

ALLOWED = {
    ("core", "stations"): {
        "cli.py": "forwards the station commands (mesh, depthmaps, ods, single-sites) when they are called",
        "notebook.py": "%rpp view serves the viewer from the notebook's own process",
        "sfm/dense.py": "the dense cloud around one station: station code kept under sfm",
        "sfm/depth_filter.py": "as dense.py",
        "sfm/fusion_compare.py": "as dense.py",
    },
    ("core", "studies"): {},
    ("stations", "studies"): {},
}
LAZY_ONLY = ("cli.py", "notebook.py")      # never at import time


def layer_of(name):
    if name.startswith("rpp_studies"):
        return "studies"
    parts = name.replace("/", ".").split(".")
    if parts[0] != PKG:
        return None
    return "stations" if parts[1:2] in (["ibr"], ["viewer"]) else "core"


def imports(tree, package):
    """(module name, at import time?) of every import in a file of ``package`` (its dotted parts)."""
    def walk(node, inside):
        for n in ast.iter_child_nodes(node):
            deeper = inside or isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if isinstance(n, ast.Import):
                for a in n.names:
                    yield a.name, not inside
            elif isinstance(n, ast.ImportFrom):
                base = package[:len(package) - n.level + 1] if n.level else []
                if n.level and not n.module:
                    for a in n.names:
                        yield ".".join(base + [a.name]), not inside
                else:
                    yield ".".join(base + [n.module or ""]), not inside
            yield from walk(n, deeper)
    yield from walk(tree, False)


def crossings():
    found, eager = {}, []
    for f in sorted((SRC / PKG).rglob("*.py")):
        rel = f.relative_to(SRC / PKG).as_posix()
        text = f.read_text(encoding="utf-8")
        package = f.relative_to(SRC).as_posix().split("/")[:-1]
        for mod, at_import in imports(ast.parse(text), package):
            pair = (layer_of(f"{PKG}/{rel}"), layer_of(mod))
            if pair in ALLOWED:
                found.setdefault(pair, set()).add(rel)
                if at_import and rel in LAZY_ONLY:
                    eager.append(f"{rel} imports {mod} at import time")
    return found, eager


def test_a_lower_layer_reaches_up_only_where_listed():
    found, eager = crossings()
    for pair, allowed in ALLOWED.items():
        assert found.get(pair, set()) == set(allowed), (pair, sorted(found.get(pair, set()) ^ set(allowed)))
    assert not eager, eager


def test_only_the_package_is_in_this_repository():
    assert sorted(p.name for p in SRC.iterdir() if p.is_dir() and not p.name.endswith((".egg-info", "__pycache__"))) == [PKG]


def _text_in_code(tree):
    """The string constants of a file that are no docstring."""
    doc = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
           and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc]


def test_no_code_names_the_studies():
    """1.2.2: an import by name (``__import__("rpp_studies...")``) or a command in a string gets past a look at the import lines."""
    named = {f.relative_to(SRC / PKG).as_posix() for f in (SRC / PKG).rglob("*.py")
             if any("rpp_studies" in n.value for n in _text_in_code(ast.parse(f.read_text(encoding="utf-8"))))}
    assert named <= {"code_trace.py", "phase.py"}            # the earlier text of two functions, for the keys of finished stations; where a value was measured


def test_rpp_starts_no_command_that_it_does_not_have():
    """1.2.2: publishing a station started ``rpp maps``, a command of the studies.  Without them every upload ended that step with an error."""
    from rover_photogrammetry.cli import build_parser
    have = set(next(a for a in build_parser()._actions if isinstance(getattr(a, "choices", None), dict)).choices)
    assert not have & {"calib", "zcam-states", "maps"}
    started = {}
    for f in sorted((SRC / PKG).rglob("*.py")):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.List):
                words = [e.value if isinstance(e, ast.Constant) else None for e in n.elts]
                if PKG in words and words.index(PKG) and words[words.index(PKG) - 1] == "-m":
                    after = words[words.index(PKG) + 1:]
                    if after and isinstance(after[0], str) and not after[0].startswith("-"):
                        started[f"{f.name}:{n.lineno}"] = after[0]
    assert not {k: c for k, c in started.items() if c not in have}


def test_a_fault_in_the_studies_never_reaches_rpp(tmp_path):
    """A package ``rpp_studies`` that breaks as soon as it is imported, installed beside RPP: every command works, and nobody touches it."""
    p, mark = tmp_path / "rpp_studies", tmp_path / "imported"
    (p / "calibration").mkdir(parents=True)
    (p / "sites").mkdir()
    for f in (p / "__init__.py", p / "calibration" / "__init__.py", p / "calibration" / "cli.py", p / "sites" / "__init__.py", p / "sites" / "cli.py"):
        f.write_text(f"open({str(mark)!r}, 'w').close()\nraise RuntimeError('a study that does not work')\n", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(SRC), str(tmp_path)] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]))
    for words in (["--help"], ["version"], ["run", "--help"], ["cmods", "list"], ["doctor"]):
        r = subprocess.run([sys.executable, "-m", PKG, *words], env=env, capture_output=True, text=True)
        assert "a study that does not work" not in r.stdout + r.stderr and "Traceback" not in r.stderr, (words, r.stderr[-800:])
        assert r.returncode == 0 or words == ["doctor"], (words, r.returncode, r.stderr[-800:])
    assert not mark.exists()


def test_every_data_file_of_the_package_has_a_layer_and_a_maker():
    """docs/architecture.md says of each file in ``rover_photogrammetry/data`` which layer reads it and who makes it."""
    page = (SRC.parent / "docs" / "architecture.md").read_text(encoding="utf-8")
    table = page[page.index("/data/` | Layer that reads it |"):page.index("**What a model file may say.**")]
    have = {f.name + ("/" if f.is_dir() else "") for f in (SRC / PKG / "data").iterdir() if f.name != "__pycache__"}
    named = {w for line in table.splitlines()[2:] if line for w in line.split("|")[1].split("`")[1::2]}
    assert have == named, sorted(have ^ named)
