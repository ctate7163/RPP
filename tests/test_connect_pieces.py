"""Ties between the pieces of a block (rover_photogrammetry.sfm.connect): two groups of stops 100 m apart that share only far hills."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pycolmap = pytest.importorskip("pycolmap")

STOPS = {"S001D0000": (0.0, 0.0), "S001D0010": (8.0, 3.0), "S002D0000": (100.0, 20.0), "S002D0010": (108.0, 14.0)}
A, B = ["S001D0000", "S001D0010"], ["S002D0000", "S002D0010"]


def _turn(axis_deg):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.radians(axis_deg)).as_matrix()


def _block(tmp_path, turn=(0.0, 0.0, 0.0), shift=(0.0, 0.0, 0.0), hills="common", seed=0):
    """The images of four stops (five left frames each, a 360), the ground around every stop and hills 0.4 to 3 km away:
    ``hills`` "common", None, or "other" (the second pair of stops sees different ones, as in another light).
    The second pair of stops stands in the model turned by ``turn`` [deg] and moved by ``shift`` [m] from the truth.
    Every landmark has a descriptor, the same in all images but for noise."""
    rng = np.random.default_rng(seed)
    cam = pycolmap.Camera(model="PINHOLE", width=2560, height=1920, params=[1500.0, 1500.0, 1280.0, 960.0])
    X, D = [], []
    for x, y in STOPS.values():
        r, a = rng.uniform(2.5, 9.0, 1500), rng.uniform(0, 2 * np.pi, 1500)
        X.append(np.c_[x + r * np.cos(a), y + r * np.sin(a), rng.normal(0, 0.03, 1500)])
    if hills:
        r, a = np.exp(rng.uniform(np.log(400), np.log(3000), 1200)), rng.uniform(0, 2 * np.pi, 1200)
        X.append(np.c_[r * np.cos(a), r * np.sin(a), 2.0 + r * np.radians(rng.uniform(-1.0, 4.0, 1200))])
    X = np.concatenate(X)
    D = np.abs(rng.normal(size=(len(X), 128)))
    D_other = np.where(np.arange(len(X))[:, None] < 6000, D, np.abs(rng.normal(size=D.shape))) if hills == "other" else D
    center = np.mean([[*STOPS[s], 2.0] for s in B], axis=0)
    images, rows, i = {}, [], 0
    db = pycolmap.Database.open(str(tmp_path / "database.db"))
    db.write_camera(cam)
    for stop, (x, y) in STOPS.items():
        C = np.array([x, y, 2.0])
        for k in range(5):
            i += 1
            az, el = 2 * np.pi * k / 5 + 0.1, np.radians(-12.0)
            z = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
            h = np.cross(z, [0, 0, 1.0])
            h /= np.linalg.norm(h)
            R = np.stack([h, np.cross(z, h), z])
            p = (X - C) @ R.T
            near = np.linalg.norm(X[:, :2] - C[:2], axis=1)
            uv = p[:, :2] / np.where(p[:, 2:] > 0, p[:, 2:], np.nan) * 1500.0 + [1280.0, 960.0]
            ok = (p[:, 2] > 0) & (uv > 0).all(axis=1) & (uv < [2560, 1920]).all(axis=1) & ((near < 12) | (near > 200))
            j = np.flatnonzero(ok & (rng.random(len(X)) < 0.8))
            xy = uv[j] + rng.normal(0, 0.3, (len(j), 2))
            d = (D_other if stop in B else D)[j] + rng.normal(0, 0.25, (len(j), 128))
            other = np.c_[rng.uniform(0, 2560, 600), rng.uniform(0, 1920, 600)]         # features that nothing matches
            xy, d = np.concatenate([xy, other]), np.concatenate([np.abs(d), np.abs(rng.normal(size=(600, 128)))])
            d = np.clip(d / np.linalg.norm(d, axis=1, keepdims=True) * 512, 0, 255).astype(np.uint8)
            im = pycolmap.Image(name=f"NL_{stop}_{k}.png", camera_id=1, image_id=i)
            db.write_image(im, use_image_id=True)
            db.write_keypoints(i, xy.astype(np.float32))
            db.write_descriptors(i, pycolmap.FeatureDescriptors(pycolmap.FeatureExtractorType.SIFT, d))
            if stop in B:
                T = _turn(turn)
                R, C_ = R @ T.T, center + T @ (C - center) + shift
            else:
                C_ = C
            images[i] = SimpleNamespace(
                has_pose=True, camera_id=1, landmarks=j, num_points2D=lambda n=len(xy): n,
                cam_from_world=lambda R=R, C=C_: SimpleNamespace(rotation=SimpleNamespace(matrix=lambda: R), translation=-R @ C))
            rows.append({"image_id": i, "name": im.name, "station": stop, "instrument": "NL", "downsample_scale": 1.0})
    db.close()
    rec = SimpleNamespace(images=images, cameras={1: cam})
    (tmp_path / "features.json").write_text("{}")
    return rec, SimpleNamespace(images=rows, database=tmp_path / "database.db", root=tmp_path,
                                features_db=tmp_path / "features.db")


def _right(rec, database):
    """(right, all) matches of the database's verified pairs, by the landmarks behind the keypoints."""
    db = pycolmap.Database.open(str(database))
    ids, geo = db.read_two_view_geometries()
    good = n = 0
    for pid, g in zip(ids, geo):
        a, b = pycolmap.pair_id_to_image_pair(pid)
        la, lb = rec.images[a].landmarks, rec.images[b].landmarks
        for k, l in np.asarray(g.inlier_matches, int):
            n += 1
            good += k < len(la) and l < len(lb) and la[k] == lb[l]
    db.close()
    return good, n


def test_two_pieces_are_tied_through_the_hills(tmp_path):
    """The piece stands 0.35 deg and 0.4 m off, as the freeze-4 blocks' pieces do; its turn comes out to a few hundredths
    of a degree, and nearly all the ties are right."""
    from rover_photogrammetry.sfm.connect import connect
    turn = np.array([0.2, -0.1, 0.27])
    rec, proj = _block(tmp_path, turn=turn, shift=(0.3, -0.2, 0.1))
    out = connect(rec, proj, [A, B])
    assert len(out["joined"]) == 1 and not out["left"] and out["links"] >= 200 and 0 < out["tried"] <= 4 * 12
    assert np.abs(np.array(out["joined"][0]["turn_deg"]) + turn).max() < 0.05
    good, n = _right(rec, proj.database)
    assert n == out["links"] and good > 0.97 * n
    db = pycolmap.Database.open(str(proj.database))                      # the matcher skips a pair that has matches
    assert db.num_matched_image_pairs() > 0 and db.num_matches() == n
    db.close()


@pytest.mark.parametrize("hills", [None, "other"])
def test_nothing_is_tied_that_does_not_see_the_same_land(tmp_path, hills):
    from rover_photogrammetry.sfm.connect import connect
    rec, proj = _block(tmp_path, hills=hills)
    out = connect(rec, proj, [A, B], max_ratio=0.95)                     # so that wrong matches come through to be counted
    assert hills is None or out["left"][0]["matches"] > 300
    assert out["links"] == 0 and not out["joined"] and out["left"][0]["piece"] == B
    assert _right(rec, proj.database) == (0, 0)


def test_matches_that_a_pair_has_already_win(tmp_path):
    from rover_photogrammetry.sfm.connect import _write
    rec, proj = _block(tmp_path)
    db = pycolmap.Database.open(str(proj.database))
    assert _write(db, 1, 11, np.array([[0, 5], [1, 6]])) == 2
    assert _write(db, 11, 1, np.array([[7, 0], [6, 3], [8, 2]])) == 1      # 0 and 6 are taken; (2, 8) is new
    assert np.asarray(db.read_two_view_geometry(1, 11).inlier_matches).tolist() == [[0, 5], [1, 6], [2, 8]]
    db.close()


def test_a_later_run_starts_with_the_ties(tmp_path):
    """A fresh database of the same features gets them back under its own image numbers; other features do not."""
    import shutil
    from rover_photogrammetry.sfm.connect import connect, restore_ties
    rec, proj = _block(tmp_path)
    fresh = tmp_path / "fresh.db"
    shutil.copy(proj.database, fresh)
    out = connect(rec, proj, [A, B])
    assert restore_ties(proj, fresh) == out["links"] > 0 and _right(rec, fresh) == _right(rec, proj.database)
    assert restore_ties(proj, fresh) == 0                                 # nothing twice
    proj.images = proj.images[:3]                                         # images that left the block take their ties along
    assert restore_ties(proj, fresh) == 0
    (tmp_path / "features.json").write_text("{ }")
    rec, proj = SimpleNamespace(), SimpleNamespace(**vars(proj))
    assert restore_ties(proj, fresh) == 0


def test_near_stops_use_the_ground_and_far_stops_the_horizon(tmp_path):
    from rover_photogrammetry.sfm.connect import CONNECT_DEFAULTS, candidate_pairs, views_of
    rec, proj = _block(tmp_path)
    v = views_of(rec, proj, ("N",))
    pairs = candidate_pairs(v, B, CONNECT_DEFAULTS)
    assert pairs and all(far and v[i].station in A and v[j].station in B for i, j, far, _ in pairs)
    pairs = candidate_pairs(v, ["S001D0010"], dict(CONNECT_DEFAULTS, partners=1))
    assert {far for _, _, far, _ in pairs} == {False, True}
    assert all((v[i].station == "S001D0000") != far for i, j, far, _ in pairs)
    for kind in (False, True):                                            # no image more than three times with one stop
        assert np.bincount([i for p in pairs if p[2] is kind for i in p[:2]]).max() <= 3


def test_pairs_are_chosen_by_the_features_that_they_can_share(tmp_path):
    """A stop with hardly a feature on the horizon leaves its place to one that is farther away; so does a poor image."""
    from rover_photogrammetry.sfm.connect import CONNECT_DEFAULTS, candidate_pairs, views_of
    rec, proj = _block(tmp_path)
    v = views_of(rec, proj, ("N",))
    o = dict(CONNECT_DEFAULTS, partners=1)
    first = [p for p in candidate_pairs(v, B, o) if v[p[1]].station == B[0]]
    stop = {v[i].station for i, *_ in first}
    other = {v[i].station for i, j, *_ in candidate_pairs(v, B, o, lambda i, far: 20 if v[i].station in stop else 9000)
             if v[j].station == B[0]}
    assert len(stop) == len(other) == 1 and stop != other and stop | other == set(A)
    best = next(iter(first))[0]
    again = [p[0] for p in candidate_pairs(v, B, dict(o, per_pair=1), lambda i, far: 20 if i == best else 9000)]
    assert again and best not in again
    assert not candidate_pairs(v, B, o, lambda i, far: 0)


class _Project(SimpleNamespace):
    def save(self):
        self.saved = True


def test_the_pipeline_adjusts_a_block_in_pieces_once_more(tmp_path, monkeypatch):
    from rover_photogrammetry import pipeline as PL
    from rover_photogrammetry.sfm import connect as CN
    runs, ON = [], PL.Settings(connect_pieces=True)
    monkeypatch.setattr(PL, "reconstruct_project", lambda proj, s: (runs.append(1), ("again", {"station_components": [A + B]}))[1])
    ties = {"links": 80, "tried": 9, "joined": [{"piece": B}], "left": [], "seconds": 1.0}
    monkeypatch.setattr(CN, "connect", lambda rec, proj: dict(ties, pieces=[A, B]))
    proj = _Project(root=tmp_path, settings={})
    whole, broken = {"station_components": [A + B]}, {"station_components": [A, B]}
    assert PL.connect_pieces(proj, "rec", whole, ON) == ("rec", whole) and not runs
    assert PL.connect_pieces(proj, "rec", broken, PL.Settings()) == ("rec", broken) and not runs
    assert PL.connect_pieces(proj, "rec", broken, ON) == ("again", whole) and runs == [1]
    assert proj.settings["connect"]["pieces_after"] == [A + B] and proj.saved
    assert json.loads((tmp_path / "connect.json").read_text())["pieces"] == [A, B]
    ties["links"] = 0                                                     # nothing found: the block stays as it came
    assert PL.connect_pieces(proj, "rec", broken, ON) == ("rec", broken) and runs == [1]
    monkeypatch.setattr(CN, "connect", lambda *a: 1 / 0)                  # a failure here costs no block
    assert PL.connect_pieces(proj, "rec", broken, ON) == ("rec", broken) and runs == [1]
    assert "ZeroDivisionError" in proj.settings["connect"]["error"]
    # finished blocks keep their keys; switched on, a block is aligned again
    assert "connect_pieces" not in PL.Settings().key_dict() and PL.run_key(ON) != PL.run_key(PL.Settings())


@pytest.mark.parametrize("tied", [False, True])
def test_a_run_that_stopped_after_its_first_adjustment_ties_its_pieces_too(tmp_path, monkeypatch, tied):
    """``align`` goes on from the adjustment on disk; the pieces are tied there unless ``connect.json`` is of that run."""
    import os
    from rover_photogrammetry import pipeline as PL
    root, calls = tmp_path / "block" / "colmap", []
    (tmp_path / "block" / "processed").mkdir(parents=True)
    root.mkdir()
    for k, name in enumerate([PL.RUN_SETTINGS] + ["connect.json"] * tied):
        (root / name).write_text("{}")
        os.utime(root / name, (1000.0 + k, 1000.0 + k))
    monkeypatch.setattr(PL, "resolve_site", lambda work, s: (SimpleNamespace(name="block", sols_text="1", zooms=[], sol_ranges=[]), s))
    monkeypatch.setattr(PL, "load_images", lambda work, s, zooms: [])
    monkeypatch.setattr(PL, "_adjusted_on_disk", lambda *a: (SimpleNamespace(root=root), "rec", {"station_components": [A, B]}))
    monkeypatch.setattr(PL, "connect_pieces", lambda proj, rec, summary, s: (calls.append(1), ("again", {"whole": 1}))[1])
    monkeypatch.setattr(PL, "health", lambda proj, rec: ({"rec": rec}, {}))
    monkeypatch.setattr(PL, "finish", lambda *a: {})
    report = PL.align(tmp_path / "block", PL.Settings())
    assert (report["rec"], len(calls)) == (("rec", 0) if tied else ("again", 1)) and report["resumed"]


def _stereo_block(tmp_path, turn, shift):
    """Two pairs of stops 100 m apart, a stereo 360 each, as a project with a database that holds no match between the
    pairs; the second pair starts turned by ``turn`` [deg] and moved by ``shift`` [m]."""
    from helpers import _build_rec, _synthetic, _write_database
    proj, _, _, cams, (R_rel, t_rel), noise, rng = _synthetic(tmp_path)
    T, center = _turn(turn), np.mean([[*STOPS[s], 2.0] for s in B], axis=0)
    images, truth, k = [], {}, 0
    like = proj.images[0]
    for stop, (x, y) in STOPS.items():
        for az in np.arange(0, 360, 72):
            k += 1
            a, e = np.radians(az), np.radians(-12.0)
            fwd = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
            right = np.array([np.cos(a), -np.sin(a), 0.0])
            RL = np.stack([right, np.cross(fwd, right), fwd])
            CL = np.array([x, y, 2.0]) + rng.normal(0, 0.02, 3)
            RR = R_rel @ RL
            for eye, R, C in (("L", RL, CL), ("R", RR, CL - RR.T @ t_rel)):
                name = f"N{eye}F_{k:04d}.png"
                truth[name] = (R, C)
                P_R, P_C = (R @ T.T, center + T @ (C - center) + shift) if stop in B else (R, C)
                images.append(dict(like, name=name, stem=name[:-4], instrument=f"N{eye}", eye=eye, sclk_key=f"{k:010d}_000",
                                   station=stop, drive=int(stop[-4:]), site=int(stop[1:4]), downsample_scale=0.5,
                                   native_size=[2560, 1920], prior_C=np.asarray(P_C).tolist(), prior_R_w2c=P_R.tolist()))
    proj.images[:] = images
    P = []
    for x, y in STOPS.values():
        r, a = rng.uniform(2.5, 9.0, 500), rng.uniform(0, 2 * np.pi, 500)
        P.append(np.c_[x + r * np.cos(a), y + r * np.sin(a), rng.normal(0, 0.1, 500)])
    r, a = np.exp(rng.uniform(np.log(400), np.log(3000), 600)), rng.uniform(0, 2 * np.pi, 600)
    P.append(np.c_[r * np.cos(a), r * np.sin(a), 2.0 + r * np.radians(rng.uniform(-1.0, 4.0, 600))])
    rec, _ = _build_rec(proj, truth, np.concatenate(P), cams, (R_rel, t_rel), noise, rng, perturb=False)
    group = {r["image_id"]: r["station"] in B for r in proj.images}
    _write_database(rec, proj.database, descriptors=True, keep_pair=lambda a, b: group[a] == group[b])
    for f in rec.frames.values():
        iid = next(iter(f.data_ids)).id
        if group[iid]:
            w = f.rig_from_world
            R, C = w.rotation.matrix(), -w.rotation.matrix().T @ np.asarray(w.translation)
            R, C = R @ T.T, center + T @ (C - center) + shift
            f.rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(R), -R @ C)
    proj.images_dir.mkdir(parents=True, exist_ok=True)
    proj.settings["prior_sigma_m"] = [0.5, 0.5, 0.5]
    return proj, rec, truth


def _turn_between(rec, proj, truth):
    """How far [deg] the second pair of stops stands turned against the first, compared with the truth."""
    from scipy.spatial.transform import Rotation
    off = {True: [], False: []}
    for r in proj.images:
        R = rec.images[r["image_id"]].cam_from_world().rotation.matrix()
        off[r["station"] in B].append(Rotation.from_matrix(R.T @ truth[r["name"]][0]).as_rotvec())
    return np.degrees(np.linalg.norm(np.median(off[True], axis=0) - np.median(off[False], axis=0)))


def test_a_block_in_two_pieces_comes_out_whole_and_straight(tmp_path, monkeypatch):
    """The whole way: adjusted from matches that never cross the gap the block is in two pieces, turned against each
    other as the labels were; the ties and a second adjustment make it one and take the turn out."""
    pytest.importorskip("pyceres")
    import copy
    from rover_photogrammetry import pipeline as PL
    from rover_photogrammetry.sfm import reconstruction as R
    from rover_photogrammetry.sfm.export import station_components
    from rover_photogrammetry.sfm.project import station_labels
    proj, start, truth = _stereo_block(tmp_path, turn=(0.15, -0.2, 0.25), shift=np.array([0.3, -0.2, 0.1]))
    monkeypatch.setattr(R, "initial_reconstruction", lambda project: copy.deepcopy(start))

    def run():
        return R.reconstruct(proj, sigma_px=0.3, schedule=((24.0, 10.0, 8.0), (8.0, 3.0, 4.0)), max_iterations=15,
                             verbose=False, navcam_intrinsics="hold", staged=True, zcam_focus_line=False)

    def adjust(project, settings):
        rec, labels = run(), station_labels(project.images)               # the summary names stations as "Sol0001 S001D0000"
        return rec, {"station_components": [[labels[s] for s in p] for p in station_components(rec, project)]}

    monkeypatch.setattr(PL, "reconstruct_project", adjust)
    rec, summary = adjust(proj, None)
    assert sorted(station_components(rec, proj)) == [A, B] and summary["station_components"][0] != A
    before = _turn_between(rec, proj, truth)
    rec, summary = PL.connect_pieces(proj, rec, summary, PL.Settings(connect_pieces=True))
    out = proj.settings["connect"]
    assert out["links"] > 100 and [r["piece"] for r in out["joined"]] == [B] and not out["left"] and not out["error"]
    assert station_components(rec, proj) == [A + B] and len(summary["station_components"]) == 1
    assert before > 0.25 and _turn_between(rec, proj, truth) < 0.05
