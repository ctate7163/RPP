"""Terrain / sky model from the painted shells (30 Nov 2026): trees on the strip features, leave one station out.
python train20.py <stations root> <out folder>   (lab.py beside: the strokes)"""
import sys, json, os, numpy as np, cv2, joblib
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.dirname(__file__))
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from feats import strip_inputs, features, W, NR
import strokes20 as L
ROOT, OUT = sys.argv[1:3]
GOOD = "Sol0052 Sol0474 Sol0477 Sol0686 Sol0816 Sol0965_Z34 Sol1177 Sol1308 Sol1411 Sol1965 Sol2009".split()
REST = "Sol0784 Sol0797 Sol1154 Sol1454 Sol1601 Sol1615 Sol1883 Sol2022".split()
# 1.1.0 (1 Dec 2026): every other strip painted in both colors (>= MIN_STROKE_PX each) joins the training - the 1 Dec
# strips (Sol1968_Z34, Sol2022 on its new panorama) and any REST station painted since
MIN_STROKE_PX = 2000
import glob as _glob
for _f in sorted(_glob.glob(L.P + "*_paint.png")):
    _lab = os.path.basename(_f)[:-10]
    if _lab in GOOD:
        continue
    try:
        _y = L.read_carried(_lab)[0]
    except Exception:                                    # noqa: BLE001 - no original to compare with
        continue
    if (_y == 1).sum() >= MIN_STROKE_PX and (_y == 2).sum() >= MIN_STROKE_PX:
        GOOD.append(_lab)
        if _lab in REST:
            REST.remove(_lab)
print("training on", " ".join(GOOD), flush=True)
DROP = ("elevation", "L_vs_row", "label", "far_label", "far_label_s6")
LEAK = ("sky_weight",)          # the render's own sky boundary: the rule this model is to replace
P = dict(max_iter=200, max_depth=5, learning_rate=0.08, l2_regularization=2.0, min_samples_leaf=300, random_state=0)
os.makedirs(OUT, exist_ok=True)


def small(y8):
    y = y8[:2 * NR].reshape(NR, 2, W, 2)
    s, t = (y == 1).any((1, 3)), (y == 2).any((1, 3))
    return np.where(s & ~t, 1, np.where(t & ~s, 2, 0)).astype(np.uint8)


data = {}
for lab in GOOD + REST:
    f = f"{OUT}/features_{lab}.npz"
    y = small(L.read_carried(lab)[0])
    if not os.path.isfile(f):
        x = strip_inputs(os.path.join(ROOT, lab), lab)
        F, N = features(x)
        keep = [i for i, n in enumerate(N) if n not in DROP]
        np.savez(f, F=F[..., keep].astype(np.float16), names=np.array([n for n in N if n not in DROP]), cnt=x["cnt"].astype(np.float16))
        del F, x
    z = np.load(f); allnames = [str(n) for n in z["names"]]
    KEEP = [i for i, n in enumerate(allnames) if n not in LEAK]; names = [allnames[i] for i in KEEP]
    m = y > 0
    data[lab] = dict(Fp=z["F"][m][:, KEEP].astype(np.float32), yp=y[m], y=y)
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


def psky(m, lab):
    z = np.load(f"{OUT}/features_{lab}.npz"); F = z["F"][..., KEEP].astype(np.float32)
    return m.predict_proba(F.reshape(-1, F.shape[-1]))[:, list(m.classes_).index(1)].reshape(F.shape[:2]), z["cnt"].astype(np.float32)


def column_rule(p, cnt, th=0.5):
    return np.cumprod((p > th) & (cnt < 0.5), axis=0).astype(bool)


table = []
for held in GOOD:
    # 1 Dec 2026: a strip that shares strokes with another (strokes20.CARRY: Mastcam-Z and Navcam at one stop) is held
    # out together with it, so the held-out score never sees its own labels
    same = {held, L.CARRY.get(held)} | {k for k, v in L.CARRY.items() if v == held}
    m = fit([l for l in GOOD if l not in same]); p, cnt = psky(m, held); y = data[held]["y"]
    np.save(f"{OUT}/psky_heldout_{held}.npy", p.astype(np.float16))
    s = column_rule(p, cnt)
    row = {"held": held, "sky_right": round(float(((p > 0.5) & (y == 1)).sum() / (y == 1).sum()), 4), "terrain_right": round(float(((p <= 0.5) & (y == 2)).sum() / (y == 2).sum()), 4),
           "sky_right_column_rule": round(float((s & (y == 1)).sum() / (y == 1).sum()), 4), "terrain_right_column_rule": round(float((~s & (y == 2)).sum() / (y == 2).sum()), 4)}
    table.append(row); print(row, flush=True)
model = fit(GOOD)
joblib.dump({"model": model, "names": names, "trained_on": GOOD, "params": P}, f"{OUT}/terrain_sky_20.joblib")
json.dump({"leave_one_station_out": table, "trained_on": GOOD, "features": names, "params": P}, open(f"{OUT}/terrain_sky_20.json", "w"), indent=1)
for lab in REST:
    p, cnt = psky(model, lab); np.save(f"{OUT}/psky_{lab}.npy", p.astype(np.float16))
print("done")
