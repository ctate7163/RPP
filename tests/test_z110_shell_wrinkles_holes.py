"""z110: the shell's two fixes for Full 3D (Christian, 7 Dec 2026: "the black surfaces and vertical wrinkles (not
wiggles) are priority") and the 12 render workers of the station runner."""
import json
import numpy as np

import rover_photogrammetry.ibr.shell as SH
import rover_photogrammetry.ibr.single_sites as S


def test_slope_limited_raises_never_lowers_and_wraps():
    x = np.full(360, 12.0)
    x[100] = 30.0                     # a hill: 18 deg in one step
    x[359] = 25.0                     # next to the wrap
    y = SH.slope_limited(x, 1.0)
    assert np.all(y >= x)
    d = np.abs(np.diff(np.r_[y, y[0]]))
    assert d.max() <= 1.0 + 1e-9
    assert y[100] == 30.0 and y[95] == 25.0 and y[0] == 24.0 and y[5] == 19.0


def test_knee_table_has_no_jump_steeper_than_the_limit():
    n = 1440
    rng = np.full((90, 360), np.nan)                          # no land in the depth image
    az = (np.arange(720) + 0.5) / 2.0
    sky = np.where((az > 8) & (az < 12), 40.0, 5.0)          # Bell Island's hill at az 10: 35 deg in a step
    tk = SH.knee_table(rng, 0.0, 0.0, sky, n=n)
    el = np.degrees(tk) - 90.0
    step = 360.0 / n
    assert el.max() > 30.0                                   # the hill keeps its place below the circle
    assert np.abs(np.diff(np.r_[el, el[0]])).max() <= SH.DISC_KNEE_MAX_SLOPE * step + 1e-6


def _sheet_with_hole(n=21, hole=((8, 12), (8, 12))):
    """A flat grid sheet 10 m across with a square hole in its middle (cells' triangles removed)."""
    xs = np.linspace(-5, 5, n)
    X, Z = np.meshgrid(xs, xs)
    V = np.c_[X.ravel(), np.full(X.size, -2.0), Z.ravel()].astype(np.float32)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            if hole[0][0] <= i < hole[0][1] and hole[1][0] <= j < hole[1][1]:
                continue
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            F += [(a, c, b), (b, c, d)]
    return V, np.array(F), np.zeros((len(V), 2), np.float32)


def test_close_holes_fills_an_inner_hole_and_leaves_the_rim():
    V, F, uv = _sheet_with_hole()
    V2, F2, uv2, rec = SH.close_holes(V, F, uv, lambda X: np.full((len(X), 2), 0.5, np.float32))
    assert rec["loops"] == 2 and rec["closed"] == 1 and rec["left_open"]["at_the_rim"] == 1
    assert rec["m2"] == 4.0                                  # 4 cells of 0.5 m each way: 2 m x 2 m
    assert len(V2) == len(V) + 17 and len(uv2) == len(V2)     # 16 rim vertices and the centroid
    assert np.allclose(uv2[len(V):], 0.5)
    # the fill faces the same way as the sheet
    n_old = np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]])
    f = F2[-1]
    n_new = np.cross(V2[f[1]] - V2[f[0]], V2[f[2]] - V2[f[0]])
    assert np.sign(n_old[1]) == np.sign(n_new[1])
    # closed: only the outer rim is left
    _, _, _, rec2 = SH.close_holes(V2, F2, uv2, lambda X: np.zeros((len(X), 2), np.float32))
    assert rec2["loops"] == 1 and rec2["closed"] == 0


def test_a_long_opening_stays_open():
    V, F, uv = _sheet_with_hole(n=41, hole=((5, 35), (5, 35)))   # 7.5 m square: 30 m of rim
    _, _, _, rec = SH.close_holes(V, F, uv, lambda X: np.zeros((len(X), 2), np.float32))
    assert rec["closed"] == 0 and rec["left_open"]["long"] == 1


def test_station_steps_run_with_12_render_workers(monkeypatch):
    monkeypatch.setenv("RPP_IBR_WORKERS", "8")
    assert S.RPV_WORKERS == 12
    assert S._step_env()["RPP_IBR_WORKERS"] == "12"
    monkeypatch.setattr(S, "RPV_WORKERS", 0)
    assert S._step_env() is None


def test_the_shell_and_runner_stay_outside_the_station_code_key():
    assert "shell.py" in S.NOT_IN_CODE_KEY and "single_sites.py" in S.NOT_IN_CODE_KEY


def test_ktx2_on_in_the_station_runs_etc1s_only_and_stale_copies_redone(tmp_path, monkeypatch):
    """z113 turned the KTX2 copies off; z115 (Christian, 8 Dec 2026: "let's build KTX2 models and display them by
    default in the headset viewer") turns them on, ETC1S only, and finishes a station again when its 3D file is newer
    than its KTX2 record (a remade model), but not when the record is newer (failures are not retried every pass)."""
    import os
    import time
    from rover_photogrammetry.ibr import ktx2
    assert S.KTX2_IN_PASS is True and S.KTX2_PASS_MODES == "etc1s"
    monkeypatch.setattr(os, "environ", dict(os.environ))                     # _ktx2_modes_default writes os.environ
    monkeypatch.setenv("RPP_KTX2", "1")
    monkeypatch.setattr(ktx2, "encoder", lambda: (["basisu"], "test"))
    glb = tmp_path / "X_station_scape.glb"
    glb.write_bytes(b"x")
    assert S.ktx2_wanted({"out": str(tmp_path)}) is True                     # no record
    rec = tmp_path / ktx2.RECORD
    rec.write_text(json.dumps({"version": ktx2.KTX2_VERSION}))
    old = time.time() - 3600
    os.utime(glb, (old, old))
    assert S.ktx2_wanted({"out": str(tmp_path)}) is False                    # record newer than the model
    os.utime(rec, (old - 60, old - 60))
    assert S.ktx2_wanted({"out": str(tmp_path)}) is True                     # model made again since
    monkeypatch.delenv("RPP_KTX2_MODES", raising=False)
    S._ktx2_modes_default()
    assert ktx2.modes() == ["etc1s"]
    monkeypatch.setenv("RPP_KTX2_MODES", "uastc,etc1s")
    S._ktx2_modes_default()
    assert ktx2.modes() == ["uastc", "etc1s"]


def test_viewer_takes_the_jpeg_textures_by_default_and_the_compressed_ones_when_asked():
    from pathlib import Path
    h = (Path(S.__file__).resolve().parents[1] / "viewer" / "index.html").read_text(encoding="utf-8")
    assert "const KTX2_HEADSET_DEFAULT = null;" in h             # 26 Dec 2026: the JPEGs in the headset too (UASTC from 12 Dec on)
    assert "if (m === 'uastc' || m === 'etc1s') return m;" in h
    assert "KTX2_MODE === 'uastc' ? ['uastc', 'etc1s']" in h
    assert "rs.rover_layout === 'xatlas'" in h and "ROVER_MIP_Q" in h        # 1.1.4.dev9: mipmaps on a rover laid out in charts
    # 1.1.4.dev10: the file's own 4096 px rover picture first; the 8192 one after it, where there is memory
    assert "function roverUpgrade(" in h and "roverFullMemOk" in h and "'full:' + fullUrl" not in h
    assert "return DEVICE === 'headset' ? KTX2_HEADSET_DEFAULT : null;" in h
    assert h.index("const DEVICE = ") < h.index("const KTX2_MODE = ")
