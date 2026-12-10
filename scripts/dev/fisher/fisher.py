"""Fisher (linearized least-squares) model of the rover-deck calibration: Navcam pairs on the RSM head, Mastcam-Z on the
same head, front Hazcams fixed to the body, the surveyed deck targets, natural tie points.  Everything in RNAV (m).

Parameters (globals; per-frame head poses and per-point positions are nuisances):
  Navcam eye e (NL, NR): fx, fy, cx, cy at T0, and their temperature slopes ax, ay (ppm/C), bx, by (px/C)
  rig: NR's rotation from NL: constant drot (3, mrad), per C dT (3, mdeg/C), per 1000 sol dS (3, mdeg/1000 sol);
       NR's position in NL's frame db (3, mm, prior 0.05 mm: the baseline is known to 0.013 mm)
  Mastcam-Z eye z (ZL, ZR): f per focus state, aspect (ppm), cx, cy; mount on the head (3 mrad, 3 mm)
  FHaz eye h (FL, FR): fx, fy, cx, cy; pose on the body (3 mrad, 3 mm)
  deck: survey scale s0 (ppm), CTE alpha (ppm/C) about the deck center, per-target survey error (3, mm; prior 0.3 mm,
        AFT1 1.5 mm; TDF4 unsurveyed: prior 1 mm), the bar targets LDIFF/RDIFF free per temperature epoch
Head pose per frame: rotation (3, mrad) and NL center (3, mm), priors given per experiment.
Observations: pixel (u, v), sigma per type.  Covariance = inverse of J^T W J + priors (sparse LU on the full system).
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from camproj import project

T0 = -20.0
NAV = {"NL": ("THIN_PRISM_FISHEYE", [2956.2864772067946, 2956.5043631370654, 2591.306027834468, 1944.3244913684302, 0.0451420336250275, -0.010217092819253966, 0.0002410273259173473, 0.0003673849473892885, 0.0035783318073545913, -0.0066247548794873224]),
       "NR": ("THIN_PRISM_FISHEYE", [2948.7826485851824, 2949.1088235082816, 2573.1571049307095, 1950.3326896694582, 0.04750682317186998, -0.016224671593129455, 1.3672650247644121e-05, -0.00019556533554619817, 0.00883176547355345, -0.00804371121051261])}
NAV_WH = (5120, 3840)
ZC = {"model": "FULL_OPENCV", "f": 4730.0, "cx": 876.68, "cy": 559.09, "k1": -0.4631, "k2": 0.5, "W": 1648, "H": 1200}
FH = ("THIN_PRISM_FISHEYE", [2142.374919001571, 2145.092606417901, 2570.0997140462077, 1911.8683061637234, 0.00960103615282563, -0.005814286292778217, -0.00021835644785406263, 0.0002174946620160751, 1.7514833032476595e-06, -4.4454619873161403e-07])


def rotv(v):
    """Rodrigues, vectorized: (N,3) -> (N,3,3)."""
    v = np.atleast_2d(v); th = np.linalg.norm(v, axis=1)[:, None, None]
    K = np.zeros((len(v), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    th_ = np.where(th < 1e-12, 1.0, th)
    a = np.where(th < 1e-12, 1.0, np.sin(th_) / th_); b = np.where(th < 1e-12, 0.5, (1 - np.cos(th_)) / th_ ** 2)
    return np.eye(3)[None] + a * K + b * (K @ K)


class Problem:
    def __init__(self):
        self.gn, self.gp, self.gv = [], [], []          # global names, prior sd, value (all 0: offsets)
        self.frames = []                                 # dict(R0 NL cam-from-rnav, C0 NL centre, T, sol, prior_rot_mrad, prior_pos_mm)
        self.pts = []                                    # tie points: X0 (3,), prior_mm
        self.obs = []                                    # dicts
        self.fid = {}                                    # name -> X survey (rnav m)

    def g(self, name, prior=np.inf):
        if name not in self.gn:
            self.gn.append(name); self.gp.append(prior)
        return self.gn.index(name)

    # ---------------------------------------------------------------------------------------------- the model
    def setup(self, deck_center, nav_rig_t, zmounts, fh_poses, fh_known=False):
        self.deck_center = np.asarray(deck_center); self.nav_rig_t = np.asarray(nav_rig_t)
        self.zmounts = zmounts; self.fh_poses = fh_poses

    def add_frame(self, R0, C0, T, sol, prior_rot_mrad=1e3, prior_pos_mm=1e3):
        self.frames.append(dict(R0=np.asarray(R0), C0=np.asarray(C0), T=T, sol=sol, pr=prior_rot_mrad, pp=prior_pos_mm))
        return len(self.frames) - 1

    def add_point(self, X0, prior_mm=np.inf):
        self.pts.append((np.asarray(X0, float), prior_mm)); return len(self.pts) - 1

    def add_obs(self, cam, frame, target=None, point=None, sigma=0.3, zstate="deck", epoch=0):
        self.obs.append(dict(cam=cam, frame=frame, target=target, point=point, sigma=sigma, zstate=zstate, epoch=epoch))

    def declare(self):
        """Create the global parameters the observations need (fixed order) and index arrays."""
        cams = sorted(set(o["cam"] for o in self.obs))
        for e in [c for c in ("NL", "NR") if c in cams]:
            for k in ("fx", "fy", "cx", "cy", "ax", "ay", "bx", "by"):
                self.g(f"{e}.{k}")
        if "NR" in cams:
            for k in ("drot", "dT", "dS"):
                for a in "xyz":
                    self.g(f"rig.{k}.{a}")
            for a in "xyz":
                self.g(f"rig.db.{a}", 0.05)
        for z in [c for c in ("ZL", "ZR") if c in cams]:
            for st in sorted(set(o["zstate"] for o in self.obs if o["cam"] == z)):
                self.g(f"{z}.f.{st}")
            for k in ("aspect", "cx", "cy"):
                self.g(f"{z}.{k}")
            for a in "xyz":
                self.g(f"{z}.mrot.{a}")
            for a in "xyz":
                self.g(f"{z}.mpos.{a}")
        for h in [c for c in ("FL", "FR") if c in cams]:
            for k in ("fx", "fy", "cx", "cy"):
                self.g(f"{h}.{k}")
            for a in "xyz":
                self.g(f"{h}.rot.{a}")
            for a in "xyz":
                self.g(f"{h}.pos.{a}")
        tg = sorted(set(o["target"] for o in self.obs if o["target"]))
        if any(t not in ("LDIFF", "RDIFF") for t in tg):
            self.g("deck.s0", 1000.0); self.g("deck.alpha", 50.0)
        for t in tg:
            if t in ("LDIFF", "RDIFF"):
                for ep in sorted(set(o["epoch"] for o in self.obs if o["target"] == t)):
                    for a in "xyz":
                        self.g(f"{t}.e{ep}.{a}")                 # free per epoch
            else:
                pr = 1.5 if t == "AFT1" else 1.0 if t == "TDF4" else 0.3
                for a in "xyz":
                    self.g(f"{t}.d.{a}", pr)
        if getattr(self, 'jit_sd', None) is not None:
            self.fG = np.array([fr.get('grp', -1) for fr in self.frames])
            for gg in sorted(set(self.fG[np.unique([o['frame'] for o in self.obs if o['cam'] == 'NR'])]) - {-1}):
                for c, sd in zip("xyz", self.jit_sd):
                    self.g(f"jit.{gg}.{c}", sd)
        for pre, sd in getattr(self, 'extra_priors', {}).items():
            for i, n in enumerate(self.gn):
                if n.startswith(pre): self.gp[i] = sd
        self.ng = len(self.gn); self.nf = len(self.frames); self.npt = len(self.pts)
        self.N = self.ng + 6 * self.nf + 3 * self.npt
        O = self.obs
        self.o_cam = np.array([o["cam"] for o in O]); self.o_f = np.array([o["frame"] for o in O])
        self.o_tg = np.array([o["target"] or "" for o in O]); self.o_pt = np.array([-1 if o["point"] is None else o["point"] for o in O])
        self.o_sig = np.array([o["sigma"] for o in O]); self.o_st = np.array([o["zstate"] for o in O]); self.o_ep = np.array([o["epoch"] for o in O])
        self.fT = np.array([f["T"] for f in self.frames]); self.fS = np.array([f["sol"] for f in self.frames])
        self.R0 = np.array([f["R0"] for f in self.frames]); self.C0 = np.array([f["C0"] for f in self.frames])
        self.P0 = np.array([p[0] for p in self.pts]) if self.pts else np.zeros((0, 3))

    def gi(self, name):
        return self.gn.index(name)

    def G(self, th, name, default=0.0):
        return th[self.gn.index(name)] if name in self.gn else default

    def predict(self, th):
        """(nobs, 2) pixels for the parameter vector th (offsets from nominal)."""
        ng, nf = self.ng, self.nf
        fr = th[ng:ng + 6 * nf].reshape(nf, 6); pt = th[ng + 6 * nf:].reshape(-1, 3)
        Rf = rotv(fr[:, :3] * 1e-3) @ self.R0                 # NL cam from rnav
        Cf = self.C0 + fr[:, 3:] * 1e-3
        out = np.zeros((len(self.obs), 2))
        # world points
        X = np.zeros((len(self.obs), 3))
        m = self.o_pt >= 0
        if m.any():
            X[m] = self.P0[self.o_pt[m]] + pt[self.o_pt[m]] * 1e-3
        T = self.fT[self.o_f]; dT = T - T0
        for t in set(self.o_tg[~m]):
            mm = (self.o_tg == t) & ~m
            if t in ("LDIFF", "RDIFF"):
                for ep in set(self.o_ep[mm]):
                    q = mm & (self.o_ep == ep)
                    X[q] = self.fid[t] + np.array([self.G(th, f"{t}.e{ep}.{a}") for a in "xyz"]) * 1e-3
                continue
            Xs = self.fid[t] + np.array([self.G(th, f"{t}.d.{a}") for a in "xyz"]) * 1e-3
            sc = 1 + 1e-6 * (self.G(th, "deck.s0") + self.G(th, "deck.alpha") * dT[mm])
            X[mm] = self.deck_center + (Xs - self.deck_center)[None] * sc[:, None]
        for cam in set(self.o_cam):
            q = self.o_cam == cam
            f = self.o_f[q]; R = Rf[f]; C = Cf[f]; Xq = X[q]; dTq = dT[q]
            if cam in ("NL", "NR"):
                if cam == "NR":
                    a = np.array([[self.G(th, f"rig.drot.{c}") for c in "xyz"]]) * 1e-3
                    bT = np.array([self.G(th, f"rig.dT.{c}") for c in "xyz"]) * np.pi / 180e3
                    bS = np.array([self.G(th, f"rig.dS.{c}") for c in "xyz"]) * np.pi / 180e3
                    v = a + dTq[:, None] * bT[None] + ((self.fS[f] - 1000) / 1000)[:, None] * bS[None]
                    Rr = rotv(v) @ self.Rrig0
                    R = Rr @ R
                    b = self.nav_rig_t + np.array([self.G(th, f"rig.db.{c}") for c in "xyz"]) * 1e-3
                    C = C + np.einsum("nji,j->ni", Rf[f], b)      # NR centre: C_NL + R_NL^T b
                Xc = np.einsum("nij,nj->ni", R, Xq - C)
                mdl, p = NAV[cam]; p = np.array(p, float)
                pp = np.tile(p, (q.sum(), 1))
                pp[:, 0] = (p[0] + self.G(th, f"{cam}.fx")) * (1 + 1e-6 * self.G(th, f"{cam}.ax") * dTq)
                pp[:, 1] = (p[1] + self.G(th, f"{cam}.fy")) * (1 + 1e-6 * self.G(th, f"{cam}.ay") * dTq)
                pp[:, 2] = p[2] + self.G(th, f"{cam}.cx") + self.G(th, f"{cam}.bx") * dTq
                pp[:, 3] = p[3] + self.G(th, f"{cam}.cy") + self.G(th, f"{cam}.by") * dTq
                out[q] = proj_rows(mdl, pp, Xc)
            elif cam in ("ZL", "ZR"):
                mr = np.array([[self.G(th, f"{cam}.mrot.{c}") for c in "xyz"]]) * 1e-3
                mp = np.array([self.G(th, f"{cam}.mpos.{c}") for c in "xyz"]) * 1e-3
                Rm, dm = self.zmounts[cam]                       # Z cam from NL cam; Z centre in NL frame
                Rz = np.einsum("ij,njk->nik", rotv(mr)[0] @ Rm, R)
                Cz = C + np.einsum("nji,j->ni", R, dm + mp)
                Xc = np.einsum("nij,nj->ni", Rz, Xq - Cz)
                fst = np.array([self.G(th, f"{cam}.f.{s}") for s in self.o_st[q]])
                fx = ZC["f"] + fst
                fy = fx * (1 + 1e-6 * self.G(th, f"{cam}.aspect"))
                pp = np.c_[fx, fy, np.full(q.sum(), ZC["cx"] + self.G(th, f"{cam}.cx")), np.full(q.sum(), ZC["cy"] + self.G(th, f"{cam}.cy")),
                           np.full(q.sum(), ZC["k1"]), np.full(q.sum(), ZC["k2"])]
                out[q] = proj_rows("FULL_OPENCV", pp, Xc)
            else:  # FL FR
                Rb, Cb = self.fh_poses[cam]
                Rh = rotv(np.array([[self.G(th, f"{cam}.rot.{c}") for c in "xyz"]]) * 1e-3)[0] @ Rb
                Ch = Cb + np.array([self.G(th, f"{cam}.pos.{c}") for c in "xyz"]) * 1e-3
                Xc = (Xq - Ch) @ Rh.T
                mdl, p = FH; p = np.array(p, float); pp = np.tile(p, (q.sum(), 1))
                for i, k in enumerate(("fx", "fy", "cx", "cy")):
                    pp[:, i] += self.G(th, f"{cam}.{k}")
                out[q] = proj_rows(mdl, pp, Xc)
        return out

    # ---------------------------------------------------------------------------------------------- Fisher
    def information(self):
        th0 = np.zeros(self.N); u0 = self.predict(th0)
        W = 1.0 / self.o_sig
        rows, cols, vals = [], [], []
        nobs = len(self.obs); ridx = np.arange(nobs)
        h = 1e-3
        def add(col_for_obs, du):            # du (nobs, 2), col_for_obs (nobs,) or scalar
            d = du * W[:, None]
            nz = np.abs(d).sum(1) > 0
            c = np.broadcast_to(col_for_obs, (nobs,))[nz]
            for k in (0, 1):
                rows.append(2 * ridx[nz] + k); cols.append(c); vals.append(d[nz, k])
        jit = {n: i for i, n in enumerate(self.gn) if n.startswith('jit.')}
        drot = {}
        for j in range(self.ng):
            if self.gn[j] in jit: continue
            th = th0.copy(); th[j] = h; du = (self.predict(th) - u0) / h; add(j, du)
            if self.gn[j].startswith('rig.drot.'): drot[self.gn[j][-1]] = du
        if jit:
            gobs = self.fG[self.o_f]
            for n, j in jit.items():
                _, gg, c = n.split('.')
                du = drot[c] * (np.pi / 180) * (gobs == int(gg))[:, None]
                add(j, du)
        for k in range(6):
            th = th0.copy(); th[self.ng + k:self.ng + 6 * self.nf:6] = h
            add(self.ng + 6 * self.o_f + k, (self.predict(th) - u0) / h)
        if self.npt:
            for k in range(3):
                th = th0.copy(); th[self.ng + 6 * self.nf + k::3] = h
                c = np.where(self.o_pt >= 0, self.ng + 6 * self.nf + 3 * np.maximum(self.o_pt, 0) + k, 0)
                du = (self.predict(th) - u0) / h; du[self.o_pt < 0] = 0
                add(c, du)
        J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * nobs, self.N))
        Nm = (J.T @ J).tocsc()
        pri = np.zeros(self.N)
        pri[:self.ng] = [1e-8 if not np.isfinite(s) else 1 / s ** 2 for s in self.gp]
        for i, f in enumerate(self.frames):
            pri[self.ng + 6 * i:self.ng + 6 * i + 3] = 1 / f["pr"] ** 2
            pri[self.ng + 6 * i + 3:self.ng + 6 * i + 6] = 1 / f["pp"] ** 2
        for i, (X0, pm) in enumerate(self.pts):
            pri[self.ng + 6 * self.nf + 3 * i:self.ng + 6 * self.nf + 3 * i + 3] = 0 if not np.isfinite(pm) else 1 / pm ** 2
        self.J = J
        return Nm + sp.diags(pri + 1e-12)

    def covariance(self, names=None):
        Nm = self.information()
        names = names or self.gn
        idx = [self.gn.index(n) for n in names if n in self.gn]
        lu = spla.splu(Nm)
        E = np.zeros((self.N, len(idx))); E[idx, np.arange(len(idx))] = 1
        C = lu.solve(E)[idx]
        return [self.gn[i] for i in idx], C


def proj_rows(model, P, Xc):
    return project(model, P, Xc)


def sd_table(names, C):
    sd = np.sqrt(np.diag(C)); corr = C / np.outer(sd, sd)
    return dict(zip(names, sd)), corr
