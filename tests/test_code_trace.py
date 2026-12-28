"""1.1.4.dev22: a station step is keyed on the code it ran (rover_photogrammetry.code_trace)."""
import os
import subprocess
import sys
import textwrap

import pytest

from rover_photogrammetry import code_trace as CT

SRC = '''\
"""doc"""
import math
A = 2
B = A * 3          # read through B
UNUSED = 5

def f(x, k=B):
    """f's doc"""
    return g(x) * k

def g(x):
    return math.sqrt(x)

def other():
    return UNUSED

class C:
    Z = 1
    def m(self):
        return self.Z
'''


def _key(tmp, src, files):
    (tmp / "m.py").write_text(src, encoding="utf-8")
    return CT.trace_key({"files": files}, root=tmp)


def test_key_follows_only_the_code_that_ran(tmp_path):
    files = {"m.py": ["<module>", "f", "g", "C", "C.m"]}
    k0 = _key(tmp_path, SRC, files)
    same = [SRC.replace("# read through B", "# a comment changed"),
            SRC.replace('"""f\'s doc"""', '"""another doc"""'),
            SRC.replace("return UNUSED", "return UNUSED + 1"),       # a function that did not run
            SRC.replace("UNUSED = 5", "UNUSED = 6"),                  # a constant nothing that ran reads
            SRC.replace("\ndef g(x):", "\n\ndef g(x):")]               # blank lines
    for s in same:
        assert _key(tmp_path, s, files) == k0, s
    changed = [SRC.replace("A = 2", "A = 3"),                          # read through B (f's default)
               SRC.replace("math.sqrt(x)", "math.sqrt(x) + 0"),
               SRC.replace("Z = 1", "Z = 2"),                          # a class constant of a class that ran
               SRC.replace("import math", "import cmath as math"),
               SRC.replace("def g(x):", "def g(x, y=0):")]
    for s in changed:
        assert _key(tmp_path, s, files) != k0, s
    assert _key(tmp_path, SRC.replace("def g(x):", "def h(x):"), files) != k0   # a function that ran is gone


def test_a_step_and_its_spawned_workers_record_their_code(tmp_path):
    code = textwrap.dedent("""
        import multiprocessing as mp
        import rover_photogrammetry.ibr.parallel as P
        from rover_photogrammetry.code_trace import _outer
        if __name__ == "__main__":
            with mp.get_context("spawn").Pool(1) as pool:
                print(pool.map(_outer, ["a.<locals>.b"]))
    """)
    script = tmp_path / "s.py"
    script.write_text(code, encoding="utf-8")
    d = tmp_path / "trace"
    env = dict(os.environ, **{CT.ENV: str(d)})
    r = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    if sys.version_info < (3, 12):
        pytest.skip("no sys.monitoring")
    pids = list(d.glob("*.txt"))
    assert len(pids) >= 2                                              # the step and its worker
    tr = CT.collect(d)
    assert "ibr/parallel.py" in tr["files"] and "<module>" in tr["files"]["ibr/parallel.py"]
    assert any("_outer" in q for f in pids for q in f.read_text().splitlines() if "code_trace.py" in q)


def test_the_terrain_part_copies_the_scape_texture_byte_for_byte(tmp_path):
    """1.1.4.dev22 (#3): the terrain part's .jpg and _16.png copied from the scape's are the bytes encoding gives."""
    from types import SimpleNamespace
    import numpy as np
    from rover_photogrammetry.ibr import station_mesh as SM
    rng = np.random.default_rng(1)
    tex = rng.random((64, 96, 3)).astype(np.float32)
    white = np.zeros((64, 96), bool); white[:5] = True
    part = {"V": rng.random((4, 3)), "F": np.array([[0, 1, 2], [1, 2, 3]]), "uv": rng.random((4, 2)).astype(np.float32),
            "texture": tex, "white": white, "record": {"x": 1}}
    st = SimpleNamespace(pivot=np.zeros(3), east=np.array([1.0, 0, 0]), up=np.array([0, 0, 1.0]), north=np.array([0, 1.0, 0]))
    to8 = lambda t: np.clip(t * 255, 0, 255).astype(np.uint8)          # noqa: E731
    to16 = lambda t: np.clip(t * 65535, 0, 65535).astype(np.uint16)    # noqa: E731
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    SM.write_part(a, "S", "scape", part, st, to8, to16)
    SM.write_part(a, "S", "terrain", dict(part, shell=None), st, to8, to16, texture_of="scape")    # copied
    SM.write_part(b, "S", "terrain", dict(part, shell=None), st, to8, to16)                        # encoded
    for suf in (".jpg", SM.TEXTURE16_SUFFIX, ".npz"):
        n = f"S_{SM.PART['terrain']}{suf}"
        if suf != ".npz":
            assert (a / n).read_bytes() == (b / n).read_bytes(), n
    import json
    ra, rb = (json.loads((d / f"S_{SM.PART['terrain']}.json").read_text()) for d in (a, b))
    assert ra == rb
