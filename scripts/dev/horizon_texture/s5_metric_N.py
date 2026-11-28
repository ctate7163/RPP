import json, numpy as np, cv2, sys
sys.path.insert(0,'/home/claude/study'); import discmap as dm
from pathlib import Path
R = Path("/mnt/user-data/uploads/rover_blocks_f3--single_sites")
views = [v for v in json.load(open("views.json")) if v["eye"] == [0, 0, 0]]
W, H = 1600, 800
def hf(img, mask):
    g = np.log(np.maximum(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), 1))
    out = {}
    for name, (s1, s2) in {"fine": (0.7, 1.5), "mid": (1.5, 3.0)}.items():   # DoG bands at 80+ px/deg
        b = cv2.GaussianBlur(g, (0, 0), s1) - cv2.GaussianBlur(g, (0, 0), s2)
        out[name] = float(np.sqrt((b[mask] ** 2).mean()))
    return out
res = {}
for lab in ("Sol0565", "Sol0569_Z34"):
    m = dm.fit(R / lab, lab)
    tot = {k: {"fine": [], "mid": []} for k in "ABNC"}; above = {k: [] for k in "ABNC"}
    for v in views:
        f = H / 2 / np.tan(np.radians(v["fov"]) / 2)
        y, p = np.radians(v["yaw"]), np.radians(v["pitch"])
        fwd = np.array([np.sin(y) * np.cos(p), np.sin(p), -np.cos(y) * np.cos(p)]); right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
        ys = (H / 2 - (np.arange(H) + 0.5)); xs = np.arange(W) + 0.5 - W / 2
        D = fwd * f + right * xs[None, :, None] + up * ys[:, None, None]; D /= np.linalg.norm(D, axis=2, keepdims=True)
        el = np.degrees(np.arcsin(D[..., 1]))
        rng = np.load(f"/tmp/st/{lab}_C/{v['name']}_range.npy").astype(np.float32)
        land = (rng > 17) & (el < m["knee_deg"] - 90 - 0.3)
        land = cv2.erode(land.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        hi = (rng > 17) & (el >= m["knee_deg"] - 90 + 0.3); hi = cv2.erode(hi.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        for k, suf in (("A", ""), ("B", "_B"), ("N", "_N"), ("C", "_C")):
            img = cv2.imread(f"/tmp/st/{lab}{suf}/{v['name']}.png")
            if land.sum() > 5000:
                h = hf(img, land); tot[k]["fine"].append(h["fine"]); tot[k]["mid"].append(h["mid"])
            if hi.sum() > 5000:
                above[k].append(hf(img, hi)["fine"])
    res[lab] = {k: {b: round(float(np.mean(tot[k][b])), 4) for b in ("fine", "mid")} for k in "ABNC"}
    res[lab]["above_knee_fine"] = {k: round(float(np.mean(above[k])), 4) if above[k] else None for k in "ABNC"}
    res[lab]["views"] = len(tot["A"]["fine"])
print(json.dumps(res, indent=1))
json.dump(res, open("/tmp/st/metric_N.json", "w"))
