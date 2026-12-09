"""Does the geometry vector predict the rover's share of a frame, and its shadow?  (Christian, 8 Dec 2026: "Study why
the cnn is not using the look and sun vectors to judge if there is a rover shadow ... What does a simple linear
regression tell us?")

    python -m rpp_studies.mask_training.shadow_regression <scores.csv> <geometry.csv>

scores.csv    per-frame scores of a model on its frames (mask_run's score step: name, status, terrain_truth_pct, ...)
geometry.csv  the geometry table of the same frames (rpp.mask.sun_input: name and the vector's values)

Prints: a linear regression of the label's excluded share on the vector, per camera; the same with two derived
terms (the rover's shadow on the ground in the frame, the deck in the frame); and the model's errors where the
shadow is predicted in view.  Finding of 8 Dec 2026 on mask v6.4's training frames (5,410 with rover geometry):
R2 0.52 Navcam, 0.56 Mastcam-Z; with the derived terms 0.56 and 0.62.  The information is there, but mostly through
the projected shadow, which a global conditioning vector cannot place in the frame.
"""
import csv
import json
import sys

import numpy as np
from pathlib import Path
A = {Path(r["name"]).stem: r for r in csv.DictReader(open(sys.argv[1])) if r["status"] == "ok"}
G = {r["name"]: r for r in csv.DictReader(open(sys.argv[2])) if not r.get("error")}
names = [n for n in A if n in G and float(G[n]["has_rover"]) > 0]
cols = [c for c in next(iter(G.values())) if c not in ("name", "error")]
X = np.array([[float(G[n][c] or 0) for c in cols] for n in names]); ix = cols.index
y = np.array([100.0 - float(A[n]["terrain_truth_pct"]) for n in names])            # label: excluded % of the frame
cam = np.array([n[:1] if n[3] == "_" else "M" + n[:1] for n in names])              # N, Z, F, R, S; MSL: MN, MF
zoom = np.array([int(n.split("_")[-1][:3]) if n[0] == "Z" else 0 for n in names])
print("frames with rover geometry:", len(names), {c: int((cam == c).sum()) for c in sorted(set(cam))})
sun = X[:, [ix("sun_rx"), ix("sun_ry"), ix("sun_rz")]]; bore = X[:, [ix("cam_rx"), ix("cam_ry"), ix("cam_rz")]]
C = 2.0 * X[:, [ix("cam_px"), ix("cam_py"), ix("cam_pz")]]; hfov = np.exp(X[:, ix("log_hfov")])
def unit(v): return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
# the rover's shadow on the ground (z = 0, z down): body points pushed along the direction away from the Sun
def shadow_of(B):
    t = B[2] / np.minimum(sun[:, 2], -0.05)                    # sun_rz < 0 when the Sun is up
    return B[None] - t[:, None] * sun
gx, gy = np.meshgrid(np.linspace(-1.5, 1.2, 7), np.linspace(-1.1, 1.1, 5))
body = [np.array([a, b, -1.1]) for a, b in zip(gx.ravel(), gy.ravel())] + [np.array([0.8, 0.56, z]) for z in (-1.5, -1.9, -2.2)] \
    + [np.array([a, b, -0.5]) for a in (-1.1, 0.0, 1.1) for b in (-1.2, 1.2)]
ang, rad = [], []
for B in body:
    v = shadow_of(B) - C; dist = np.linalg.norm(v, axis=1); d = unit(v)
    ang.append(np.degrees(np.arccos(np.clip((d * unit(bore)).sum(1), -1, 1)))); rad.append(np.degrees(np.arctan2(0.25, dist)))
ang, rad = np.array(ang).T, np.array(rad).T
half = np.degrees(hfov) / 2 * 1.2
inview = ((ang - rad) < half[:, None]).mean(1)                   # share of the shadow's points inside the field
sun_up = sun[:, 2] < -0.05
# the deck in view: boresight ray to the deck plane inside the body outline
t = (-1.1 - C[:, 2]) / np.where(np.abs(bore[:, 2]) > 1e-6, bore[:, 2], 1e-6); P = C + t[:, None] * bore
deck_c = (t > 0) & (t < 4.5) & (np.abs(P[:, 0]) < 1.6) & (np.abs(P[:, 1]) < 1.3)
def auc(score, lab):
    o = np.argsort(score); r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1); n1 = lab.sum(); n0 = len(lab) - n1
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
def r2(F, yy, k=5):
    rng = np.random.default_rng(0); idx = rng.permutation(len(yy)); pred = np.zeros(len(yy))
    for f in range(k):
        te = idx[f::k]; tr = np.setdiff1d(idx, te); Ftr = np.c_[F[tr], np.ones(len(tr))]
        w, *_ = np.linalg.lstsq(Ftr.T @ Ftr + 1e-6 * np.eye(Ftr.shape[1]), Ftr.T @ yy[tr], rcond=None)
        pred[te] = np.c_[F[te], np.ones(len(te))] @ w
    return 1 - ((yy - pred) ** 2).sum() / ((yy - yy.mean()) ** 2).sum(), pred
out = {}
print("\n1. Does the label's excluded share follow the geometry vector? (5-fold linear regression, R^2)")
for c, lab in (("N", "Navcam"), ("Z", "Mastcam-Z"), ("F", "front Hazcam"), ("R", "rear Hazcam")):
    k = cam == c
    if k.sum() < 60: continue
    Xa = X[k]; base = r2(Xa, y[k])[0]
    ext = np.c_[Xa, inview[k], inview[k] * sun_up[k], deck_c[k], np.cos(np.radians(ang[k].min(1)))]
    print(f"   {lab}: n {k.sum()}, excluded share mean {y[k].mean():.1f} % (sd {y[k].std():.1f}); R^2 the 33 values {base:.2f}; with the derived shadow-in-view and deck-in-view terms {r2(ext, y[k])[0]:.2f}")
    out[lab] = {"n": int(k.sum()), "r2_vector": float(base), "r2_with_derived": float(r2(ext, y[k])[0])}
print("\n2. Frames that do not look at the rover (boresight off the deck, elevation above -35 deg): is anything excluded, and does the shadow's predicted place say so?")
for c, lab in (("N", "Navcam"), ("Z", "Mastcam-Z")):
    el = -np.degrees(np.arcsin(np.clip(bore[:, 2], -1, 1)))
    k = (cam == c) & ~deck_c & (el > -35) & sun_up
    has = y[k] > 0.5
    lin = r2(X[k], has.astype(float))[1]
    print(f"   {lab}: n {k.sum()}, {has.mean() * 100:.0f} % have more than 0.5 % excluded; AUC of the linear fit on the 33 values {auc(lin, has):.2f}; of the shadow-in-view share alone {auc(inview[k] + 1e-3 * (180 - ang[k].min(1)), has):.2f}; of cos(phase) alone {auc(X[k, ix('cos_phase')], has):.2f}")
    sv = inview[k] > 0
    print(f"        shadow predicted in view: {sv.sum()} frames, {has[sv].mean() * 100 if sv.any() else 0:.0f} % with exclusion (mean {y[k][sv].mean() if sv.any() else 0:.1f} %); not in view: {(~sv).sum()} frames, {has[~sv].mean() * 100:.0f} % (mean {y[k][~sv].mean():.1f} %)")
    out[lab + " away"] = {"n": int(k.sum()), "auc_linear": auc(lin, has), "auc_shadow": auc(inview[k] + 1e-3 * (180 - ang[k].min(1)), has), "share_shadow_in_view": float(sv.mean()),
                          "excl_in_view": float(has[sv].mean()) if sv.any() else None, "excl_not_in_view": float(has[~sv].mean())}
print("\n2b. Mastcam-Z by zoom, frames off the deck: excluded share of the label where the shadow is predicted in view / not")
for z in (34, 63, 110):
    el = -np.degrees(np.arcsin(np.clip(bore[:, 2], -1, 1)))
    k = (cam == "Z") & (zoom == z) & ~deck_c & sun_up; sv = inview[k] > 0
    fa = np.array([float(A[n]["false_pct"]) for n in names])[k]
    if k.sum():
        print(f"   {z} mm: in view n {sv.sum()}, label excluded median {np.median(y[k][sv]) if sv.any() else 0:.1f} %, model keeps of it {fa[sv].mean() if sv.any() else 0:.2f} % of frame; not in view n {(~sv).sum()}, median {np.median(y[k][~sv]):.1f} %, {fa[~sv].mean():.2f} %; corr(in-view share, excluded) {np.corrcoef(inview[k], y[k])[0, 1]:.2f}")
k = (cam == "N") & sun_up
el = -np.degrees(np.arcsin(np.clip(bore[:, 2], -1, 1)))
print("   Navcam, by boresight elevation: mean excluded % with the shadow in view / not")
for lo, hi in ((-90, -45), (-45, -25), (-25, -10), (-10, 20)):
    kk = k & (el >= lo) & (el < hi); sv = inview[kk] > 0.15
    if kk.sum() > 20:
        print(f"      el {lo}..{hi}: in view n {sv.sum()} mean {y[kk][sv].mean() if sv.any() else 0:.1f} %; not n {(~sv).sum()} mean {y[kk][~sv].mean() if (~sv).any() else 0:.1f} %; corr {np.corrcoef(inview[kk], y[kk])[0, 1]:.2f}")
print("\n3. The model's own errors on those frames (v6.4, training frames): missed % of frame where the shadow is predicted in view vs not")
for c, lab in (("N", "Navcam"), ("Z", "Mastcam-Z")):
    el = -np.degrees(np.arcsin(np.clip(bore[:, 2], -1, 1)))
    k = (cam == c) & ~deck_c & (el > -35) & sun_up
    false_ = np.array([float(A[n]["false_pct"]) for n in names])[k]; miss = np.array([float(A[n]["missed_pct"]) for n in names])[k]; sv = inview[k] > 0
    print(f"   {lab}: shadow in view: kept-but-excluded-in-label {false_[sv].mean() if sv.any() else 0:.2f} %, excluded-but-terrain {miss[sv].mean() if sv.any() else 0:.2f} %; not in view: {false_[~sv].mean():.2f} %, {miss[~sv].mean():.2f} %")
json.dump(out, open(sys.argv[3], "w"), indent=1)
