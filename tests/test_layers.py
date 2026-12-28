"""The two layers of the package, and the only places where the core reaches further.

    core              src/rover_photogrammetry, without the two folders below        PDS products to an aligned block
    station products  src/rover_photogrammetry/ibr and src/rover_photogrammetry/viewer                experimental, in the same package (the "stations" extra)

Station products may use the core.  The other way round is allowed only in the files listed here, each with its reason.
The authors' studies (``rpp_studies``: the code that makes the camera models and the mask) are a package of their own that is
not public; RPP imports it in two files, only when it is called for, and works without it.  A new import against the rule
fails this test; so does a listed one that is gone (then take it off the list).  docs/architecture.md says the same in
words."""
import ast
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
    ("core", "studies"): {
        "cli.py": "the study commands (calib, zcam-states, maps), where the studies are installed",
        "pipeline.py": "the deck adjustment of the calibration study, only with the setting deck_in_ba",
    },
    ("stations", "studies"): {},
}
LAZY_ONLY = ("cli.py", "notebook.py", "pipeline.py")      # never at import time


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
        mods = list(imports(ast.parse(text), package))
        if rel == "cli.py":                                  # it imports the studies' modules by name, from a table
            from rover_photogrammetry.cli import STUDY_COMMANDS
            mods += [(m, False) for m in STUDY_COMMANDS.values()]
        for mod, at_import in mods:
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


def test_the_commands_of_the_studies_are_there_only_with_the_studies():
    import importlib.util
    from rover_photogrammetry.cli import STUDY_COMMANDS, build_parser
    sub = next(a for a in build_parser()._actions if hasattr(a, "choices") and isinstance(a.choices, dict))
    try:
        there = importlib.util.find_spec("rpp_studies.calibration.cli") is not None
    except ImportError:
        there = False
    assert set(STUDY_COMMANDS) <= set(sub.choices) if there else not set(STUDY_COMMANDS) & set(sub.choices)


def test_every_data_file_of_the_package_has_a_layer_and_a_maker():
    """docs/architecture.md says of each file in ``rover_photogrammetry/data`` which layer reads it and who makes it."""
    page = (SRC.parent / "docs" / "architecture.md").read_text(encoding="utf-8")
    table = page[page.index("/data/` | Layer that reads it |"):page.index("**What a model file may say.**")]
    have = {f.name + ("/" if f.is_dir() else "") for f in (SRC / PKG / "data").iterdir() if f.name != "__pycache__"}
    named = {w for line in table.splitlines()[2:] if line for w in line.split("|")[1].split("`")[1::2]}
    assert have == named, sorted(have ^ named)
