"""Quick terrain / sky model (30 Nov 2026): trees on the strip features, sky (blue strokes) against terrain (yellow or
green strokes).  Leave-one-station-out table, then one model fitted on every painted strip; it marks its boundary on
the new, darker paint strips of all 16 stations.
python quick.py <sky_labels folder> <stations root> <out folder>"""
import sys, json, glob, os, numpy as np, cv2, joblib
sys.path.insert(0, os.path.dirname(__file__))
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from feats import strip_inputs, features, W, R0, NR
from tone import tone
LAB, ROOT, OUT = sys.argv[1:4]
SETS = {"A_hard": "Sol0477 Sol0784 Sol1411 Sol1601 Sol1883 Sol2009", "B_test": "Sol0474 Sol0797 Sol0816 Sol1615 Sol2022",
        "C_more": "Sol0686 Sol1177 Sol1308 Sol1454 Sol1965"}
DROP = ("elevation", "L_vs_row", "label", "far_label", "far_label_s6")   # (no absolute height or depth class: station habits)
P = dict(max_iter=120, max_depth=4, learning_rate=0.08, l2_regularization=2.0, min_samples_leaf=400, random_state=0)
os.makedirs(OUT, exist_ok=True)


def strokes(png):
    """Label codes of a painted strip: 1 sky (blue), 2 terrain (yellow or green); 0 not painted."""
    a = cv2.imread(png, cv2.IMREAD_UNCHANGED)[..., :3].astype(int)
    b, g, r = a[..., 0], a[..., 1], a[..., 2]
    y = np.zeros(a.shape[:2], np.uint8)
    y[(b > 230) & (g < 40) & (r < 40)] = 1
    y[(g > 230) & (b < 40)] = 2                                 # yellow (255, 255, 0) and green (0, 255, 0)
    return y


data = {}
for st_, labs in SETS.items():
    for lab in labs.split():
        x = strip_inputs(os.path.join(ROOT, lab), lab)
        F, N = features(x)
        keep = [i for i, n in enumerate(N) if n not in DROP]
        y = np.zeros((NR, W), np.uint8)
        for f in (f"{LAB}/painted/{st_}_{lab}_labels.png", f"{LAB}/{st_}_{lab}_paint.png"):
            if os.path.isfile(f):
                y = cv2.imread(f, cv2.IMREAD_UNCHANGED) if f.endswith("_labels.png") else strokes(f)
                y = np.where(y == 1, 1, np.where((y == 2) | (y == 3), 2, 0)).astype(np.uint8)
                if (y > 0).any():
                    break
        F = F[..., keep].astype(np.float16); m_ = y > 0
        np.savez(f"{OUT}/features_{lab}.npz", F=F, names=np.array([n for n in N if n not in DROP]), cnt=x["cnt"].astype(np.float16),
                 rgb=x["rgb"].astype(np.float32), y=y)
        data[lab] = dict(set=st_, Fp=F[m_].astype(np.float32), yp=y[m_], y=y)       # (the painted pixels only: memory)
        del F, x
        print(lab, st_, "painted sky / terrain px", int((y == 1).sum()), int((y == 2).sum()), flush=True)
names = [n for n in N if n not in DROP]
painted = [l for l, d in data.items() if (d["y"] == 1).any() and (d["y"] == 2).any()]


def fit(labs, n_max=25000):
    X, Y, Wt = [], [], []
    for l in labs:
        F, y = data[l]["Fp"], data[l]["yp"]
        i = np.random.RandomState(1).permutation(len(y))[:n_max]
        F, y = F[i], y[i]
        w = np.ones(len(y), np.float32)
        for c in (1, 2):
            w[y == c] = 1.0 / max((y == c).sum(), 1)
        X.append(F); Y.append(y); Wt.append(w / w.sum())
    return HGB(**P).fit(np.concatenate(X), np.concatenate(Y), sample_weight=np.concatenate(Wt) * 1e5)


def full(lab):
    z = np.load(f"{OUT}/features_{lab}.npz")
    return z["F"].astype(np.float32), z["cnt"].astype(np.float32), z["rgb"]


def psky(m, F):
    return m.predict_proba(F.reshape(-1, F.shape[-1]))[:, list(m.classes_).index(1)].reshape(F.shape[:2])


def column_rule(p, cnt, th):
    """Sky where the model says so, never on the measured surface, and only where all above it in the column is sky."""
    s = (p > th) & (cnt < 0.5)
    return np.cumprod(s, axis=0).astype(bool)


table = []
for held in painted:
    m = fit([l for l in painted if l != held])
    F_, cnt_, _ = full(held)
    p = psky(m, F_); y = data[held]["y"]
    row = {"held": held}
    for th in (0.5, 0.8):
        s = column_rule(p, cnt_, th)
        row[f"sky_found_{th}"] = round(float((s & (y == 1)).sum() / max((y == 1).sum(), 1)), 3)
        row[f"terrain_kept_{th}"] = round(float((~s & (y == 2)).sum() / max((y == 2).sum(), 1)), 3)
    table.append(row); print(row, flush=True)
model = fit(painted)
joblib.dump({"model": model, "names": names, "trained_on": painted, "params": P}, f"{OUT}/terrain_sky_quick.joblib")
json.dump({"leave_one_station_out": table, "trained_on": painted, "features": names}, open(f"{OUT}/terrain_sky_quick.json", "w"), indent=1)

for lab, d in data.items():
    F_, cnt_, rgb_ = full(lab)
    p = psky(model, F_)
    sky = column_rule(p, cnt_, 0.8)
    paint = tone(rgb_)
    cv2.imwrite(f"{OUT}/{d['set']}_{lab}_paint.png", paint)
    g = paint.copy()
    edge = np.zeros(sky.shape, bool); edge[1:] = sky[:-1] & ~sky[1:]                 # the model's skyline: white
    g[cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 255, 255)
    meas = cnt_ > 0.5; top = np.zeros(meas.shape, bool); top[1:] = ~meas[:-1] & meas[1:]   # the measured surface's edge: black
    g[top] = (0, 0, 0)
    unsure = (p > 0.2) & (p < 0.8) & ~meas                                           # where the model is unsure: a red tint
    g[unsure] = (0.6 * g[unsure] + 0.4 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.imwrite(f"{OUT}/{d['set']}_{lab}_guide.jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if (d["y"] > 0).any():                                     # the strokes already painted, kept
        done = paint.copy(); done[d["y"] == 1] = (255, 0, 0); done[d["y"] == 2] = (0, 255, 255)
        cv2.imwrite(f"{OUT}/{d['set']}_{lab}_paint.png", done)
    np.save(f"{OUT}/psky_{lab}.npy", p.astype(np.float16))
print("done")
