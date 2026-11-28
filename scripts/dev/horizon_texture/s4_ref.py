import sys, json, numpy as np, cv2
from pathlib import Path
R = Path("/mnt/user-data/uploads/rover_blocks_f3--single_sites")
lab = sys.argv[1]; d = R / lab
pano = cv2.imread(str(d / f"{lab}_360_3DTD.jpg")); pano = pano[: pano.shape[0] // 2]; H0, W0 = pano.shape[:2]
rng = np.load(d / f"{lab}_ods_centre_depth.npz")["range"]
views = json.load(open("/home/claude/study/views.json"))
W, H = 1600, 800
out = Path(f"/tmp/st/{lab}_C"); out.mkdir(exist_ok=True)
for v in views:
    if v["eye"] != [0, 0, 0]: continue
    f = H / 2 / np.tan(np.radians(v["fov"]) / 2)
    y, p = np.radians(v["yaw"]), np.radians(v["pitch"])
    fwd = np.array([np.sin(y) * np.cos(p), np.sin(p), -np.cos(y) * np.cos(p)])
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
    xs = (np.arange(W) + 0.5 - W / 2); ys = (H / 2 - (np.arange(H) + 0.5))
    D = fwd[None, None, :] * f + right[None, None, :] * xs[None, :, None] + up[None, None, :] * ys[:, None, None]
    D /= np.linalg.norm(D, axis=2, keepdims=True)
    az = np.degrees(np.arctan2(D[..., 0], -D[..., 2])) % 360; el = np.degrees(np.arcsin(D[..., 1]))
    mx = (az / 360 * W0 - 0.5).astype(np.float32); my = ((90 - el) / 180 * H0 - 0.5).astype(np.float32)
    img = cv2.remap(pano, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
    cv2.imwrite(str(out / f"{v['name']}.png"), img)
    lm = cv2.remap(np.where(np.isfinite(rng) & (rng > 0), rng, 0).astype(np.float32), (az / 360 * rng.shape[1] - 0.5).astype(np.float32),
                   ((90 - el) / 180 * rng.shape[0] - 0.5).astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
    np.save(out / f"{v['name']}_range.npy", lm.astype(np.float16))
print("done", lab)
