"""
Ties between the pieces of a block: stops that share no tie point with the rest, joined through the land both see.

A block of more than ``max_exhaustive_images`` images is matched from a list of pairs (:mod:`rover_photogrammetry.sfm.pairs`), and that
list ends at 60 m between the cameras.  A stop farther than that from every other one is never tried, and only its
waypoint and its label attitude hold it (63 of the 70 loose stops of the freeze-4 blocks, 27 Dec 2026).  Two such stops
share no ground, but the same hills stand on both horizons.  :func:`connect` takes the adjusted block and, for every
piece but the largest,

1. picks the image pairs, piece against the stops around it, that look the same way and have the most features to share
   (:func:`candidate_pairs`);
2. matches them; between stops over ``far_m`` apart only with the features whose rays meet the ground beyond ``near_m``.
   The ground at the wheels holds most features of a frame and none of the matches (between 87 and 121 m at Hippo Pools
   this kept 21 right matches a pair, all features together 8);
3. finds the one turn and shift of the piece that brings the most matches onto the epipolar planes of the poses
   (:func:`fit_piece`).  A piece is rigid, so its pairs vote together, and their number is held against chance.  The
   check of single pairs is no evidence here: COLMAP's passed each of 121 pairs that looked in different directions;
4. writes the matches that agree into the project database, as verified pairs, and into ``ties.npz``, from which a later
   run with the same features takes them (:func:`restore_ties`), whatever its cameras.

The caller then adjusts the block again (:func:`rover_photogrammetry.pipeline.connect_pieces`).  Land a kilometre away fixes how a piece
is turned; where it stands is still known about as well as its waypoint.  A block in one piece is left as it is.

Tried on Hippo Pools of freeze 4 (its own tie points thinned, the real features of 38 frames): 1,317 matches over 216 image
pairs, 40 by chance, tie the piece of six stops, which stood 0.27 deg off.  Matches that were kept out of a second
adjustment lay a median 0.157 deg off their epipolar planes before it and 0.011 deg after it.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("rover_photogrammetry.sfm")

CONNECT_DEFAULTS: Dict[str, Any] = {
    "families": ("N",),
    "far_m": 60.0,               # stops farther apart are matched on far land only (the limit of prior_overlap_pairs)
    "near_m": 10.0,              # far land: rays that meet flat ground beyond this distance
    "nearest": 10,               # stops of other pieces looked at for each stop of a piece ...
    "partners": 4,               # ... and matched: so many within far_m and beyond it, those that share the most features
    "per_pair": 12,              # image pairs for two stops
    "min_overlap": 0.3,          # share of the horizon (far) or of the ground (near) of one image that the other sees
    "max_ratio": 0.8,            # stricter than the pipeline's 0.9: at Hippo Pools 5 % of the links by chance, not 25 %
    "tol_px": 2.0,               # distance from the epipolar plane, native pixels of the coarser image
    "turn_deg": 0.6,             # 1 sigma: 95 % of the Navcam frames of 15 blocks turned less than 0.57 deg from their
    "shift_m": 0.7,              # labels in the adjustment and moved less than 0.67 m
    "min_links": 50,             # links beyond chance that join a piece; two stations count as tied from 50 points on
    "min_sigmas": 6.0,           # ... and by how much they must stand out from chance
    "max_features": 16384}       # of an image, the coarsest ones
CAMERA_HEIGHT_M = {"F": 0.8, "R": 0.8, "N": 1.95}
FAR_RANGES_M = (100.0, 300.0, 1000.0)
HORIZON_DEG = 8.0
TIES = "ties.npz"


@dataclass
class View:
    """One registered image."""
    iid: int
    station: str
    eye: str
    R: np.ndarray                                          # world to camera
    C: np.ndarray
    cam: Any                                               # pycolmap.Camera, full-resolution pixels
    scale: float                                           # native pixels = full-resolution pixels x scale
    height: float

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Unit rays of pixels in the world."""
        d = np.asarray(self.cam.cam_ray_from_img(np.asarray(uv, float).reshape(-1, 2)), float).reshape(-1, 3)
        return d / np.linalg.norm(d, axis=1, keepdims=True) @ self.R

    def sees(self, X: np.ndarray) -> np.ndarray:
        p = (X - self.C) @ self.R.T
        ok = p[:, 2] > 0.05
        uv = np.full((len(X), 2), np.nan)
        if ok.any():
            uv[ok] = np.asarray(self.cam.img_from_cam(p[ok]), float).reshape(-1, 2)
        with np.errstate(invalid="ignore"):
            return (ok & (uv[:, 0] >= 0) & (uv[:, 0] < self.cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < self.cam.height))

    @property
    def pixel(self) -> float:
        """The angle of a native pixel [rad]."""
        return 1.0 / (float(self.cam.params[0]) * max(self.scale, 1e-6))


def views_of(rec, project, families: Sequence[str]) -> Dict[int, View]:
    out = {}
    for r in project.images:
        i = r.get("image_id")
        fam = str(r["instrument"])[:1]
        if i is None or fam not in families or i not in rec.images or not rec.images[i].has_pose:
            continue
        im = rec.images[i]
        T = im.cam_from_world()
        R = T.rotation.matrix()
        out[int(i)] = View(int(i), str(r["station"]), str(r["instrument"])[1:2], R, -R.T @ np.asarray(T.translation),
                           rec.cameras[im.camera_id], float(r.get("downsample_scale") or 1.0),
                           CAMERA_HEIGHT_M.get(fam, 1.95))
    return out


def _grid(v: View, n: Tuple[int, int] = (16, 12)) -> np.ndarray:
    u, w = np.meshgrid((np.arange(n[0]) + 0.5) * v.cam.width / n[0], (np.arange(n[1]) + 0.5) * v.cam.height / n[1])
    d = v.rays(np.stack([u.ravel(), w.ravel()], axis=1))
    return d[np.isfinite(d).all(axis=1)]


def _overlap(a: View, b: View, ga: np.ndarray, far: bool, reach: float = 40.0) -> float:
    """Share of the horizon of ``a`` (land at 100, 300 or 1000 m, the best of them) or of its ground that ``b`` sees."""
    if far:
        d = ga[np.abs(np.degrees(np.arcsin(np.clip(ga[:, 2], -1, 1)))) < HORIZON_DEG]
        return max(float(b.sees(a.C + r * d).mean()) for r in FAR_RANGES_M) if len(d) >= 3 else 0.0
    d = ga[ga[:, 2] < -a.height / reach]
    return float(b.sees(a.C + d * (-a.height / d[:, 2:3])).mean()) if len(d) >= 3 else 0.0


def candidate_pairs(views: Dict[int, View], piece: Sequence[str], o: Dict[str, Any], count: Any = None
                    ) -> List[Tuple[int, int, bool, float]]:
    """(image outside the piece, image of the piece, far?, overlap): up to ``per_pair`` pairs of every stop of the piece
    with ``partners`` near and ``partners`` far ones of the ``nearest`` stops outside it.  Pairs and stops are ranked by
    the features that two images can share: the overlap times the smaller of their ``count(image, far)`` (default: 1
    each).  A small frame, or one that holds little but sky, may see the same land and yet has nothing to match.  Left
    eyes only (a stop without one: its right): the stereo pairs are tied already."""
    by_stop: Dict[str, List[View]] = {}
    for v in views.values():
        by_stop.setdefault(v.station, []).append(v)
    by_stop = {s: [v for v in vs if v.eye == "L"] or vs for s, vs in by_stop.items()}
    at = {s: np.mean([v.C for v in vs], axis=0) for s, vs in by_stop.items()}
    grids: Dict[int, np.ndarray] = {}
    out = []
    for s in sorted(set(piece) & set(by_stop)):
        others = sorted((float(np.linalg.norm(at[t][:2] - at[s][:2])), t) for t in by_stop if t not in piece)
        found = []
        for dist, t in others[:int(o["nearest"])]:
            far = dist > float(o["far_m"])
            scored = []
            for a in by_stop[t]:
                for b in by_stop[s]:
                    for v in (a, b):
                        if v.iid not in grids:
                            grids[v.iid] = _grid(v)
                    ov = 0.5 * (_overlap(a, b, grids[a.iid], far) + _overlap(b, a, grids[b.iid], far))
                    if ov >= float(o["min_overlap"]):
                        share = ov * (min(count(a.iid, far), count(b.iid, far)) if count else 1.0)
                        if share > 0:
                            scored.append((share, a.iid, b.iid, ov))
            used: Dict[int, int] = {}
            best, total = [], 0.0
            for share, i, j, ov in sorted(scored, key=lambda x: (-x[0], x[1], x[2])):   # an image at most three times,
                if used.get(i, 0) >= 3 or used.get(j, 0) >= 3:                            # so the pairs spread over the
                    continue                                                              # directions
                used[i], used[j] = used.get(i, 0) + 1, used.get(j, 0) + 1
                best.append((i, j, far, ov))
                total += share
                if len(best) >= int(o["per_pair"]):
                    break
            if best:
                found.append((far, -total, dist, best))
        for kind in (False, True):                              # near stops fix where a piece stands, far ones how it is turned
            for _, _, _, best in sorted((f for f in found if f[0] is kind), key=lambda f: f[1:3])[:int(o["partners"])]:
                out += best
    return out


def nearest(a: np.ndarray, b: np.ndarray, max_ratio: float, chunk: int = 1024) -> np.ndarray:
    """(k, l): mutual nearest neighbors of unit descriptors that pass the ratio test (angles, as COLMAP)."""
    if len(a) < 2 or len(b) < 2:
        return np.zeros((0, 2), int)
    best, first, second = np.empty(len(a), int), np.empty(len(a), np.float32), np.empty(len(a), np.float32)
    back, back_v = np.zeros(len(b), int), np.full(len(b), -np.inf, np.float32)
    step = max(1, min(int(chunk), (1 << 25) // len(b)))
    for s in range(0, len(a), step):
        m = a[s:s + step] @ b.T
        r = np.arange(len(m))
        k = m.argmax(axis=1)
        best[s:s + step], first[s:s + step] = k, m[r, k]
        c = m.argmax(axis=0)
        v = m[c, np.arange(len(b))]
        better = v > back_v
        back[better], back_v[better] = c[better] + s, v[better]
        m[r, k] = -1.0
        second[s:s + step] = m.max(axis=1)
    ang = np.arccos(np.clip(first, -1, 1)), np.arccos(np.clip(second, -1, 1))
    k = np.flatnonzero((ang[0] < max_ratio * ang[1]) & (back[best] == np.arange(len(a))))
    return np.stack([k, best[k]], axis=1)


def _moved(p: np.ndarray, m: Dict[str, np.ndarray], center: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(the piece's rays, the baselines) with the piece turned by p[:3] [rad] about ``center`` and moved by p[3:] [m]."""
    w = np.asarray(p[:3], float)
    u2 = m["u2"] + np.cross(w, m["u2"])
    return (u2 / np.linalg.norm(u2, axis=1, keepdims=True),
            m["C2"] + np.cross(w, m["C2"] - center) + p[3:] - m["C1"])


def _off_plane(p: np.ndarray, m: Dict[str, np.ndarray], center: np.ndarray) -> np.ndarray:
    """Angle [rad] of the piece's rays out of the epipolar planes."""
    u2, base = _moved(p, m, center)
    n = np.cross(m["u1"], base)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return np.einsum("ij,ij->i", n, u2)


def _in_front(p: np.ndarray, m: Dict[str, np.ndarray], center: np.ndarray) -> np.ndarray:
    """The two rays meet in front of both cameras, or are parallel within the tolerance.  Half of the wrong matches that
    lie on an epipolar plane fail this, and hardly a right one."""
    u2, base = _moved(p, m, center)
    c = np.einsum("ij,ij->i", m["u1"], u2)
    a, b = np.einsum("ij,ij->i", m["u1"], base), np.einsum("ij,ij->i", u2, base)
    return ((a - c * b > 0) & (c * a - b > 0)) | (np.arccos(np.clip(c, -1, 1)) < m["tol"])


def fit_piece(m: Dict[str, np.ndarray], turn_deg: float, shift_m: float, trials: int = 3000, seed: int = 0
              ) -> Dict[str, Any]:
    """
    The turn and shift of a piece on which the most matches agree.  ``m``: ``u1``, ``C1`` (ray and center, the block),
    ``u2``, ``C2`` (the piece), ``tol`` [rad].  Three matches and the expected size of the correction make one trial;
    the best is refined on what agrees with it.  ``chance`` is what random matches would give: counted 3 to 9 tolerances
    off the planes, where no right match lies.
    """
    center = m["C2"].mean(axis=0)
    size = np.r_[np.full(3, np.radians(turn_deg)), np.full(3, shift_m)]
    tol = m["tol"]
    e0 = _off_plane(np.zeros(6), m, center)
    A = np.stack([(_off_plane(size * (np.arange(6) == k), m, center) - e0) for k in range(6)], axis=1)   # per sigma
    reach = 3.0 * np.linalg.norm(A, axis=1) + tol                          # nothing farther off can be a right match
    near = np.flatnonzero(np.abs(e0) < reach)
    empty = {"p": np.zeros(6), "inlier": np.zeros(len(tol), bool), "n": 0, "chance": 0.0, "sigmas": 0.0}
    if len(near) < 6:
        return empty
    rng = np.random.default_rng(seed)
    pick = near[rng.integers(0, len(near), (trials, 3))]
    B = A[pick] / tol[pick][..., None]                                      # (trials, 3, 6)
    r = -e0[pick] / tol[pick]
    H = np.einsum("tki,tkj->tij", B, B) + np.eye(6)
    q = np.linalg.solve(H, np.einsum("tki,tk->ti", B, r)[..., None])[..., 0]
    ok = (np.abs(q) < 3.0).all(axis=1)
    q = np.concatenate([np.zeros((1, 6)), q[ok]])
    An, en, tn = A[near], e0[near], tol[near]
    votes = np.concatenate([(np.abs(en[:, None] + An @ q[s:s + 256].T) < tn[:, None]).sum(axis=0)
                            for s in range(0, len(q), 256)])
    x = q[votes.argmax()] * size
    for wide in (3.0, 2.0, 1.5, 1.0, 1.0):
        e = _off_plane(x, m, center)
        s = np.abs(e) < wide * tol
        if s.sum() < 6:
            return empty
        J = np.stack([(_off_plane(x + 0.05 * size * (np.arange(6) == k), m, center) - e) / 0.05 for k in range(6)], axis=1)
        w = 1.0 / (tol[s] / 3.0) ** 2 / (1.0 + (3.0 * e[s] / tol[s]) ** 2)
        step = np.linalg.solve((J[s] * w[:, None]).T @ J[s] + np.eye(6), -(J[s] * w[:, None]).T @ e[s] - x / size)
        x = x + step * size
    e, front = np.abs(_off_plane(x, m, center)) / tol, _in_front(x, m, center)
    n, chance = int(((e < 1) & front).sum()), float(((e > 3) & (e < 9) & front).sum()) / 6.0
    return {"p": x, "inlier": (e < 1) & front, "n": n, "chance": chance,
            "sigmas": (n - chance) / np.sqrt(max(chance, 1.0))}


class _Features:
    """Rays and descriptors of the images, read once."""

    def __init__(self, rec, views: Dict[int, View], database: Path, o: Dict[str, Any]):
        import pycolmap
        self.rec, self.views, self.o = rec, views, o
        self.db = pycolmap.Database.open(str(database))
        self.used: Dict[Tuple[int, bool], Tuple[np.ndarray, np.ndarray]] = {}
        self.kept: Dict[Tuple[int, bool], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _use(self, i: int, far: bool) -> Tuple[np.ndarray, np.ndarray]:
        """(keypoint numbers, world rays) of image i, of its far land or of all of it: the ``max_features`` coarsest."""
        if (i, far) not in self.used:
            v = self.views[i]
            kp = np.asarray(self.db.read_keypoints(i), float)
            if len(kp) != self.rec.images[i].num_points2D():
                raise ValueError(f"image {i}: {len(kp)} keypoints in the database, "
                                 f"{self.rec.images[i].num_points2D()} in the model")
            u = v.rays(kp[:, :2]) if len(kp) else np.zeros((0, 3))
            ok = np.isfinite(u).all(axis=1)
            if far:
                ok &= u[:, 2] > -v.height / np.hypot(v.height, float(self.o["near_m"]))
            k = np.flatnonzero(ok)
            cap = int(self.o["max_features"])
            if len(k) > cap:
                size = (np.sqrt(np.abs(kp[:, 2] * kp[:, 5] - kp[:, 3] * kp[:, 4])) if kp.shape[1] >= 6
                        else kp[:, 2] if kp.shape[1] >= 3 else np.arange(len(kp)))
                k = np.sort(k[np.argsort(-size[k], kind="stable")[:cap]])
            self.used[(i, far)] = k, u[k]
        return self.used[(i, far)]

    def count(self, i: int, far: bool) -> int:
        return len(self._use(i, far)[0])

    def __call__(self, i: int, far: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(keypoint numbers, world rays, unit descriptors) of image i."""
        if (i, far) not in self.kept:
            k, u = self._use(i, far)
            d = self.db.read_descriptors(i)
            d = np.asarray(getattr(d, "data", d))
            if len(d) != self.rec.images[i].num_points2D():
                raise ValueError(f"image {i}: {len(d)} descriptors for {self.rec.images[i].num_points2D()} keypoints")
            d = d[k].astype(np.float32)
            self.kept[(i, far)] = k, u, d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        return self.kept[(i, far)]


def _write(db, i: int, j: int, m: np.ndarray) -> int:
    """Add matches (k of image i, l of image j) to a verified pair; what the pair holds already wins."""
    import pycolmap
    if i > j:
        i, j, m = j, i, m[:, ::-1]
    old = np.zeros((0, 2), int)
    if db.exists_two_view_geometry(i, j):
        old = np.asarray(db.read_two_view_geometry(i, j).inlier_matches, int).reshape(-1, 2)
        db.delete_two_view_geometry(i, j)
    if len(old):
        m = m[~np.isin(m[:, 0], old[:, 0]) & ~np.isin(m[:, 1], old[:, 1])]
    both = np.concatenate([old, m]).astype(np.uint32)
    if not db.exists_matches(i, j):
        db.write_matches(i, j, both)
    g = pycolmap.TwoViewGeometry()
    g.config = 2                                                             # calibrated
    g.inlier_matches = both
    db.write_two_view_geometry(i, j, g)
    return len(m)


def _write_all(project, database: Path, pair: np.ndarray, kl: np.ndarray) -> int:
    import pycolmap
    db = pycolmap.Database.open(str(database))
    try:
        return sum(_write(db, int(i), int(j), kl[(pair == (i, j)).all(axis=1)]) for i, j in np.unique(pair, axis=0))
    finally:
        db.close()


def _read_ties(project) -> Tuple[np.ndarray, np.ndarray]:
    """(image names, keypoint numbers) of the ties found before on the features that the block has now."""
    from .database import features_key
    f = Path(project.root) / TIES
    none = np.zeros((0, 2), dtype=str), np.zeros((0, 2), int)
    if not f.is_file():
        return none
    with np.load(f) as q:
        if str(q["features"]) != str(features_key(project)):
            log.info("connect: %s belongs to other features and is not used", TIES)
            return none
        return q["names"][q["pair"]], q["kl"]


def _keep_ties(project, names: np.ndarray, kl: np.ndarray) -> None:
    from .database import features_key
    old = _read_ties(project)
    names, kl = np.concatenate([old[0], names]), np.concatenate([old[1], kl])
    unique, pair = np.unique(names, return_inverse=True)
    rows = np.unique(np.c_[pair.reshape(-1, 2), kl], axis=0)                 # a run that starts again finds the same ones
    np.savez_compressed(Path(project.root) / TIES, names=unique, pair=rows[:, :2], kl=rows[:, 2:],
                        features=str(features_key(project)))


def restore_ties(project, database: Optional[Path] = None) -> int:
    """Put the ties of an earlier run back into a freshly matched database; the number of matches.  They were judged by
    the poses, so another start camera does not send them to COLMAP's check, which most pairs would fail for having
    fewer than 15 matches."""
    names, kl = _read_ties(project)
    ids = {r["name"]: r["image_id"] for r in project.images if r.get("image_id") is not None}
    have = np.array([a in ids and b in ids for a, b in names], bool)
    if not have.any():
        return 0
    pair = np.array([[ids[a], ids[b]] for a, b in names[have]], int)
    n = _write_all(project, Path(database or project.database), pair, kl[have])
    log.info("connect: %d ties between pieces from an earlier run", n)
    return n


def connect(rec, project, pieces: Optional[Sequence[Sequence[str]]] = None, database: Optional[Path] = None, **options
            ) -> Dict[str, Any]:
    """
    Tie the pieces of an adjusted block (``pieces``: groups of stations, default
    :func:`rover_photogrammetry.sfm.export.station_components`) to the rest, into ``database`` (default the project's).  Returns
    ``{"pieces", "tried", "links", "joined", "left", "seconds"}``; ``links`` 0 means that nothing was written.
    """
    t0 = time.time()
    unknown = set(options) - set(CONNECT_DEFAULTS)
    if unknown:
        raise TypeError(f"connect: unknown options {sorted(unknown)}")
    o = dict(CONNECT_DEFAULTS, **options)
    if pieces is None:
        from .export import station_components
        pieces = station_components(rec, project)
    pieces = [list(p) for p in pieces]
    out: Dict[str, Any] = {"pieces": pieces, "tried": 0, "links": 0, "joined": [], "left": [], "seconds": 0.0}
    if len(pieces) < 2:
        return out
    strange = {s for p in pieces for s in p} - {str(r["station"]) for r in project.images}
    if strange:
        raise ValueError(f"connect: no stations of this project: {', '.join(sorted(strange)[:3])}")
    views = views_of(rec, project, o["families"])
    database = Path(database or project.database)
    features = _Features(rec, views, database, o)
    found = []
    try:
        for piece in pieces[1:]:
            pool: Dict[str, List[np.ndarray]] = {k: [] for k in ("u1", "C1", "u2", "C2", "tol", "pair", "kl")}
            cand = candidate_pairs(views, piece, o, features.count)
            out["tried"] += len(cand)
            for i, j, far, _ in cand:
                ki, ui, di = features(i, far)
                kj, uj, dj = features(j, far)
                m = nearest(di, dj, float(o["max_ratio"]))
                n = len(m)
                if not n:
                    continue
                a, b = views[i], views[j]
                pool["u1"].append(ui[m[:, 0]])
                pool["u2"].append(uj[m[:, 1]])
                pool["C1"].append(np.tile(a.C, (n, 1)))
                pool["C2"].append(np.tile(b.C, (n, 1)))
                pool["tol"].append(np.full(n, float(o["tol_px"]) * max(a.pixel, b.pixel)))
                pool["pair"].append(np.tile([i, j], (n, 1)))
                pool["kl"].append(np.stack([ki[m[:, 0]], kj[m[:, 1]]], axis=1))
            if not pool["tol"]:
                out["left"].append({"piece": piece, "pairs": len(cand), "links": 0, "chance": 0.0})
                continue
            q = {k: np.concatenate(v) for k, v in pool.items()}
            f = fit_piece(q, float(o["turn_deg"]), float(o["shift_m"]))
            row = {"piece": piece, "pairs": len(cand), "matches": len(q["tol"]), "links": f["n"],
                   "chance": round(f["chance"], 1), "sigmas": round(float(f["sigmas"]), 1),
                   "turn_deg": [round(float(x), 4) for x in np.degrees(f["p"][:3])],
                   "shift_m": [round(float(x), 3) for x in f["p"][3:]]}
            if (f["n"] - f["chance"] < float(o["min_links"]) or f["sigmas"] < float(o["min_sigmas"])
                    or f["n"] < 2 * f["chance"]):
                out["left"].append(row)
                continue
            out["joined"].append(row)
            found.append((q["pair"][f["inlier"]], q["kl"][f["inlier"]]))
    finally:
        features.db.close()
    if found:
        pair, kl = (np.concatenate(x) for x in zip(*found))
        out["links"] = _write_all(project, database, pair, kl)
        name = {r["image_id"]: r["name"] for r in project.images if r.get("image_id") is not None}
        _keep_ties(project, np.array([[name[i], name[j]] for i, j in pair]), kl)
    out["seconds"] = round(time.time() - t0, 1)
    for row in out["joined"]:
        log.info("connect: %s tied by %d matches over %d image pairs (%.0f by chance); it stood %.2f deg and %.2f m off",
                 ", ".join(row["piece"]), row["links"], row["pairs"], row["chance"], np.linalg.norm(row["turn_deg"]),
                 np.linalg.norm(row["shift_m"]))
    for row in out["left"]:
        log.warning("connect: %s stays loose: %d matches agree over %d image pairs, %.0f by chance",
                    ", ".join(row["piece"]), row["links"], row["pairs"], row["chance"])
    return out
