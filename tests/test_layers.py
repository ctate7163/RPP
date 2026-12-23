"""1.2.0: the three layers of the source tree, and the only places where a lower one reaches up.

    core              src/rpp, without the two folders below        the installed package: PDS products to an aligned block
    station products  src/rpp/ibr and src/rpp/viewer                experimental, in the same package (the "stations" extra)
    studies           src/rpp_studies                               research code of a source checkout; not in the wheel

Studies may use station products and the core; station products may use the core.  The other way round is allowed
only in the files listed here, each with its reason.  A new import against the rule fails this test; so does a listed
one that is gone (then take it off the list).  docs/architecture.md says the same in words."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

ALLOWED = {
    ("core", "stations"): {
        "rpp/cli.py": "forwards the station commands (mesh, depthmaps, ods, single-sites) when they are called",
        "rpp/notebook.py": "%rpp view serves the viewer from the notebook's own process",
        "rpp/sfm/dense.py": "the dense cloud around one station: station code kept under sfm (to move with the split)",
        "rpp/sfm/depth_filter.py": "as dense.py",
        "rpp/sfm/fusion_compare.py": "as dense.py",
    },
    ("core", "studies"): {
        "rpp/cli.py": "forwards the study commands (calib, zcam-states, maps) when they are called",
        "rpp/pipeline.py": "the deck adjustment of a calibration study, only with the setting deck_in_ba",
    },
    ("stations", "studies"): {},
}
LAZY_ONLY = ("rpp/cli.py", "rpp/notebook.py", "rpp/pipeline.py")      # never at import time


def layer_of(name):
    if name.startswith("rpp_studies"):
        return "studies"
    if name.startswith(("rpp.ibr", "rpp.viewer", "rpp/ibr/", "rpp/viewer/")):
        return "stations"
    return "core" if name == "rpp" or name.startswith(("rpp.", "rpp/")) else None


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
    for f in sorted(SRC.rglob("*.py")):
        rel = f.relative_to(SRC).as_posix()
        if "/f4_deck_v1/" in rel:                         # a byte copy of the freeze-4 deck code, with its own shim
            continue
        for mod, at_import in imports(ast.parse(f.read_text(encoding="utf-8")), rel.split("/")[:-1]):
            pair = (layer_of(rel), layer_of(mod))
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


def test_the_studies_are_not_in_the_installed_package():
    try:
        import tomllib
    except ImportError:                                   # Python 3.10
        import tomli as tomllib
    pp = tomllib.loads((SRC.parent / "pyproject.toml").read_text(encoding="utf-8"))
    find = pp["tool"]["setuptools"]["packages"]["find"]
    assert find.get("include") == ["rpp", "rpp.*"], find
