"""Train the terrain / sky model of rpp.ibr.sky_model from painted strips (1.0.9, 30 Nov 2026).

python train_sky_model.py <stations root> <work folder> [--export <npz>]
Stations: the painted ones with blue and yellow only (strokes20.py reads the strokes).  Features from the station's
final left eye, its center depth (label, range) and provenance.png, by rpp.ibr.sky_model (the render's own function).
Leave one station out, then one model on all, exported to numpy trees (checked against scikit-learn)."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from rpp.ibr import sky_model as SM, sky_labels as SL
from rpp.ibr.raycast import LABEL_MESH, LABEL_PLANE
import strokes20 as L
ROOT, OUT = sys.argv[1:3]
EXPORT = sys.argv[sys.argv.index("--export") + 1] if "--export" in sys.argv else None
GOOD = "Sol0052 Sol0078_Z34 Sol0449 Sol0474 Sol0477 Sol0686 Sol0816 Sol0965_Z34 Sol1177 Sol1308 Sol1411 Sol1965 Sol2009".split()
RED = "Sol0784 Sol0797 Sol1154 Sol1454 Sol1601 Sol1615 Sol1883 Sol2022".split()
P = dict(max_iter=200, max_depth=5, learning_rate=0.08, l2_regularization=2.0, min_samples_leaf=300, random_state=0)
os.makedirs(OUT, exist_ok=True)


def inputs(lab):
    d = os.path.join(ROOT, lab)
    eye = cv2.imread(f"{d}/{lab}_ods_left_16.png", cv2.IMREAD_UNCHANGED)[..., :3]
    r0, r1 = SL.strip_rows(eye.shape[0]); rgb = eye[r0:r1].astype(np.float32); H = eye.shape[0]; del eye
    z = np.load(f"{d}/{lab}_ods_centre_depth.npz")
    f = z["range"].shape[0] / H
    q0, q1 = int(round(r0 * f)), int(round(r1 * f))
    lab_, rng = z["label"][q0:q1], z["range"][q0:q1]
    meas = (lab_ == LABEL_MESH) | (lab_ == LABEL_PLANE)
    pv = cv2.imread(f"{d}/provenance.png"); g = pv.shape[0] / H
    im = ~(pv[int(round(r0 * g)):int(round(r1 * g))] == np.array((230, 200, 160), np.uint8)).all(2)
    s = lambda a, w=8192: cv2.resize(a.astype(np.float32), (w, r1 - r0), interpolation=cv2.INTER_NEAREST)
    return SM.strip_grid(rgb, s(meas) > 0.5, s(rng), s(im) > 0.5)


def small(y8):
    y = cv2.resize(y8[:864], (SM.W, SM.NR), interpolation=cv2.INTER_NEAREST)
    return y


data = {}
for lab in GOOD + RED:
    f = f"{OUT}/f_{lab}.npz"
    if not os.path.isfile(f):
        x = inputs(lab); F, N = SM.features(x)
        np.savez(f, F=F.astype(np.float16), names=np.array(N), imaged=x["imaged"].astype(np.float16), cnt=x["cnt"].astype(np.float16))
        del F, x
    z = np.load(f); names = [str(n) for n in z["names"]]
    y = small(L.read(lab)[0]) if lab in GOOD else np.zeros((SM.NR, SM.W), np.uint8)
    m = y > 0
    data[lab] = dict(Fp=z["F"][m].astype(np.float32), yp=y[m], y=y)
    print(lab, "sky / terrain px", int((y == 1).sum()), int((y == 2).sum()), flush=True)


def fit(labs, n_max=60000):
    X, Y, Wt = [], [], []
    for l in labs:
        F, y = data[l]["Fp"], data[l]["yp"]
        i = np.random.RandomState(1).permutation(len(y))[:n_max]
        F, y = F[i], y[i]; w = np.ones(len(y), np.float32)
        for c in (1, 2):
            w[y == c] = 1.0 / max((y == c).sum(), 1)
        X.append(F); Y.append(y); Wt.append(w / w.sum())
    return HGB(**P).fit(np.concatenate(X), np.concatenate(Y), sample_weight=np.concatenate(Wt) * 1e5)


def full(lab):
    z = np.load(f"{OUT}/f_{lab}.npz")
    return z["F"].astype(np.float32), z["imaged"].astype(np.float32)


table = []
for held in GOOD:
    m = fit([l for l in GOOD if l != held]); F, im = full(held)
    p = m.predict_proba(F.reshape(-1, F.shape[-1]))[:, list(m.classes_).index(1)].reshape(F.shape[:2]); y = data[held]["y"]
    w = SM.clean_weight(p, im)
    row = {"held": held, "sky_right": round(float(((p > 0.5) & (y == 1)).sum() / (y == 1).sum()), 4),
           "terrain_right": round(float(((p <= 0.5) & (y == 2)).sum() / (y == 2).sum()), 4),
           "sky_cleaned_weight": round(float(w[y == 1].mean()), 4), "terrain_kept_weight": round(float(1 - w[y == 2].mean()), 4)}
    table.append(row); print(row, flush=True)
model = fit(GOOD)
meta = {"trained_on": GOOD, "params": P, "leave_one_station_out": table, "made": "30 Nov 2026"}
json.dump(meta, open(f"{OUT}/terrain_sky_model.json", "w"), indent=1)
npz = EXPORT or f"{OUT}/terrain_sky_model.npz"
SM.export_trees(model, names, npz, meta)
SM._MODEL.clear()
mm = SM.load(npz)
F, im = full(GOOD[0]); sub = F[::8, ::8]
a = SM.sky_chance(mm, sub, names); b = model.predict_proba(sub.reshape(-1, sub.shape[-1]))[:, list(model.classes_).index(1)].reshape(sub.shape[:2])
print("numpy vs sklearn: max |dp|", float(np.abs(a - b).max()))
for lab in RED:
    F, im = full(lab)
    import time; t = time.time(); p = SM.sky_chance(mm, F, names); dt = time.time() - t
    np.save(f"{OUT}/p_{lab}.npy", p.astype(np.float16)); np.save(f"{OUT}/w_{lab}.npy", SM.clean_weight(p, im).astype(np.float16))
    print(lab, "numpy trees seconds", round(dt, 1), flush=True)
print("done")
