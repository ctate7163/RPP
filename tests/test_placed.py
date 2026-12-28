"""rover_photogrammetry.ibr.placed: the Mastcam-Z frames the alignment dropped, placed at their station (Christian, 25 Dec 2026)."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rover_photogrammetry.ibr import placed as pl


class Cam:
    """A pinhole camera with the calls of ``pycolmap.Camera`` that the module makes."""
    width, height, f = 1648, 1200, 4700.0

    def mean_focal_length(self):
        return self.f

    def img_from_cam(self, v):
        v = np.asarray(v, float)
        return v[:, :2] / v[:, 2:] * self.f + [824.0, 600.0]

    def cam_from_img(self, uv):
        return (np.asarray(uv, float) - [824.0, 600.0]) / self.f


class Img:
    has_pose = True

    def __init__(self, name, cam, R, C):
        self.name, self.camera_id, self.R, self.C, self.points2D = name, cam, R, C, []

    def cam_from_world(self):
        return NS(rotation=NS(matrix=lambda: self.R))

    def projection_center(self):
        return self.C


def look(az, el=0.0):
    a, e = np.radians(az), np.radians(el)
    f = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
    r = np.array([np.cos(a), -np.sin(a), 0.0])
    return np.array([r, np.cross(f, r), f])


NAME = "Z{}0_1155_07694{:05d}_818RAD_N0522644ZCAM09193_0340LMA01.png"
RIG = pl._so3([0.001, 0.05, -0.002])


def station(lost=(3,), n=6, step=12.0):
    """(project, model, own names, {name: (R, C)} of every frame): a row of pairs; the project's camera ids are not the
    model's, as in the panorama's model."""
    rows, images, truth, own = [], {}, {}, []
    turn, off = pl._so3([0.001, -0.002, 0.0015]), np.array([0.05, -0.02, 0.01])
    for i in range(n):
        for eye in "LR":
            R = look(i * step) if eye == "L" else RIG @ look(i * step)
            C = np.array([0.0, 0.0, 2.0]) + (0.24 * look(i * step)[0] if eye == "R" else 0)
            name = NAME.format(eye, i)
            truth[name] = (R, C)
            rows.append(dict(name=name, station="S052D2644", sol=1155, sequence="ZCAM09193", camera_group=f"Z{eye}034", camera_id=40 if eye == "L" else 41,
                             focus_count=2000.0, prior_C=(C - off).tolist(), prior_R_w2c=(R @ turn.T).tolist()))
            if i not in lost:
                images[len(images) + 1] = Img(name, 7 if eye == "L" else 8, R, C)
                own.append(name)
    return NS(images=rows, root="."), NS(images=images, cameras={7: Cam(), 8: Cam()}, points3D={}), own, truth


def matcher(truth, n=200, tier=0, wrong=0.0, shift=None, seed=1):
    """Stands for ``_matches``: points on the frame, seen where the truth puts them."""
    rng = np.random.default_rng(seed)

    def f(rec, feats, name, camera, R0, C, neighbors, scene=None):
        R = truth[name][0] if shift is None else pl._so3(shift) @ truth[name][0]
        uv = rng.uniform([20, 20], [1628, 1180], (n, 2))
        D = pl._rays(camera, uv + rng.normal(0, 0.4, uv.shape)) @ R
        k = int(wrong * n)
        D[:k] = pl._rays(camera, rng.uniform([20, 20], [1628, 1180], (k, 2))) @ R
        return uv, D, np.full(n, tier), np.array([neighbors[0].name] * n, object)
    return f


def off_px(p, truth):
    return np.radians(pl._angle_deg(p.R @ truth[p.name][0].T)) * Cam.f


def test_a_dropped_pair_is_placed_at_the_station(monkeypatch):
    proj, rec, own, truth = station()
    lost = pl.dropped(proj, rec, own)
    assert lost == [NAME.format("L", 3), NAME.format("R", 3)]
    monkeypatch.setattr(pl, "_matches", matcher(truth, wrong=0.3))
    out, r = pl.place(proj, rec, own, lost)
    assert sorted(p.name for p in out) == sorted(lost) == sorted(r["placed"])
    for p in out:
        assert off_px(p, truth) < 0.3 and np.linalg.norm(p.C - truth[p.name][1]) < 1e-6
        assert p.camera_id == (7 if p.name[1] == "L" else 8)     # the model's own number, not the project's 40 or 41
        assert r["frames"][p.name]["by"] == "both eyes" and r["frames"][p.name]["distances"] == "tie points"
    json.dumps(r, default=float)


def test_the_registered_eye_places_the_other(monkeypatch):
    proj, rec, own, truth = station(lost=())
    n = NAME.format("R", 2)
    rec.images = {k: v for k, v in rec.images.items() if v.name != n}
    own.remove(n)
    monkeypatch.setattr(pl, "_matches", lambda *a, **k: (np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, object)))
    out, r = pl.place(proj, rec, own, [n])
    assert [p.name for p in out] == [n] and off_px(out[0], truth) < 0.05 and r["frames"][n]["by"] == "its other eye"
    monkeypatch.setattr(pl, "_matches", matcher(truth, shift=[0.0, 0.01, 0.0]))          # its own picture says otherwise
    out, r = pl.place(proj, rec, own, [n])
    assert not out and "its other eye" in r["frames"][n]["left_out"]


@pytest.mark.parametrize("how, why", [(dict(n=10), "matches < 40"), (dict(wrong=0.7), "agree"),
                                      (dict(shift=[0.0, np.radians(0.6), 0.0]), "from its prior")])
def test_a_doubtful_view_is_left_out(monkeypatch, how, why):
    proj, rec, own, truth = station()
    monkeypatch.setattr(pl, "_matches", matcher(truth, **how))
    out, r = pl.place(proj, rec, own, pl.dropped(proj, rec, own))
    assert not out and all(why in f["left_out"] for f in r["frames"].values())


def test_a_placed_view_helps_the_next(monkeypatch):
    proj, rec, own, truth = station(lost=(3, 4))
    seen, good = [], matcher(truth)

    def m(rec_, feats, name, camera, R0, C, neighbors, scene=None):
        seen.append((name, {x.name for x in neighbors}))
        if "0769400004" in name and not any("0769400003" in x.name for x in neighbors):
            return np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, object)
        return good(rec_, feats, name, camera, R0, C, neighbors)
    monkeypatch.setattr(pl, "_matches", m)
    want = [NAME.format(e, i) for i in (4, 3) for e in "LR"]
    out, r = pl.place(proj, rec, own, want)
    assert sorted(p.name for p in out) == sorted(want)


def test_the_surest_distances_come_first(monkeypatch):
    proj, rec, own, truth = station()
    # the far ones, wrong by 19 px, are four times as many
    a, b = matcher(truth, n=100), matcher(truth, n=400, tier=3, shift=[0.0, 0.004, 0.0])

    def m(*args, **k):
        x, y = a(*args), b(*args)
        return tuple(np.concatenate([p, q]) for p, q in zip(x, y))
    monkeypatch.setattr(pl, "_matches", m)
    out, r = pl.place(proj, rec, own, pl.dropped(proj, rec, own))
    assert len(out) == 2 and all(off_px(p, truth) < 2 for p in out) and r["frames"][out[0].name]["distances"] == "tie points"


def test_the_model_with_the_placed_frames():
    proj, rec, own, truth = station()
    p = pl.PlacedImage("x.png", 7, np.eye(3), np.arange(3))
    both = pl.WithPlaced(rec, [p])
    assert len(both.images) == len(rec.images) + 1 and both.cameras is rec.cameras and both.points3D is rec.points3D
    assert [i.name for i in both.images.values()][-1] == "x.png"


def test_only_the_named_stations_take_the_new_command():
    argv = ["ods", "block", "--station", "52_2644", "--station-mesh"]
    assert pl.ods_argv(argv, "Sol0009", {}) == argv
    got = pl.ods_argv(argv, "Sol1155_Z48", {})
    assert got[0] == "ods-placed" and got[1:5] == argv[1:5] and "Z0_1155_0769468462" in got and str(pl.VERSION) in got
    assert pl.ods_argv(argv, "Sol1155_Z48", {"place_frames": []}) == argv
    assert pl.ods_argv(argv, "Sol0009", {"place_frames": ["Z0_0009_0667755063"]})[0] == "ods-placed"
    auto = pl.ods_argv(argv, "Sol0009", {"place_frames": "auto"})
    assert auto[0] == "ods-placed" and "--place" not in auto
    from rover_photogrammetry.ibr.single_sites import NOT_IN_CODE_KEY
    assert "placed.py" in NOT_IN_CODE_KEY


def test_the_command_reads_the_arguments_of_ods(monkeypatch, tmp_path):
    from rover_photogrammetry import cli as whole
    from rover_photogrammetry.ibr import cli
    proj, rec, own, truth = station()
    st = NS(label="Sol1155_S052D2644", images=list(own))
    got = {}
    monkeypatch.setattr(cli, "_project", lambda w: got.update(work=w) or proj)
    monkeypatch.setattr(cli, "_model", lambda p: rec)
    monkeypatch.setattr(cli, "_station", lambda p, r, a: (st, tmp_path))
    monkeypatch.setattr(cli, "_own_frames", lambda p, s, a: list(own))
    monkeypatch.setattr(cli, "_scene", lambda out, rover_again=False: None)
    monkeypatch.setattr(cli, "cmd_ods", lambda a: got.update(images=cli._own_frames(proj, st, a), rec=cli._model(proj), bits=a.bits) or 0)
    monkeypatch.setattr(pl, "_matches", matcher(truth))
    a = whole.build_parser().parse_args(["ods-placed", "BLOCK", "--station", "52_2644", "--mask-rover", "--bits", "16", "--place-version", "1",
                                         "--place", "Z0_1155_0769400003", "--station-mesh"])
    before = cli._model
    assert whole.COMMANDS["ods-placed"](a) == 0
    assert got["work"] == "BLOCK" and got["bits"] == 16 and set(got["images"]) == set(own) | {NAME.format("L", 3), NAME.format("R", 3)}
    assert len(got["rec"].images) == len(rec.images) + 2 and cli._model is before
    assert len(json.loads((tmp_path / pl.RECORD).read_text())["placed"]) == 2
