"""Check of rpp.ibr.sky_labels on one station: the strip's own picture carried to the disc and into frames must fall
on the disc's picture and on the frames (shift by phase correlation in patches, in the target's pixels).
python carry_check.py <station folder> <label> <block colmap folder> <out folder> <frame> [<frame> ...]"""
import sys, json, numpy as np, cv2, pycolmap
from pathlib import Path
from rpp.ibr import sky_labels as sl
D, LAB, BLOCK, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
ods = json.loads((D / "ods.json").read_text()); az0 = float(ods["azimuth_of_column_0_deg"]); st = ods["station"]
eye = cv2.imread(str(D / f"{LAB}_ods_left_16.png"), cv2.IMREAD_UNCHANGED)
strip = sl.cut_strip(eye); del eye
g = np.clip(strip.mean(2) / np.percentile(strip, 99.5), 0, 1) ** 0.5
g8 = (g * 255).astype(np.uint8)


def shifts(a, b, ok, n=256):
    out = []
    for y in range(0, a.shape[0] - n, n):
        for x in range(0, a.shape[1] - n, n):
            if ok[y:y + n, x:x + n].mean() < 0.98:
                continue
            p, q = a[y:y + n, x:x + n].astype(np.float32), b[y:y + n, x:x + n].astype(np.float32)
            if p.std() < 4 or q.std() < 4:
                continue
            (dx, dy), resp = cv2.phaseCorrelate(p - p.mean(), q - q.mean(), cv2.createHanningWindow((n, n), cv2.CV_32F))
            if resp > 0.15:
                out.append((dx, dy))
    return np.array(out).reshape(-1, 2)


res = {}
fr = sl.disc_frame(json.loads((D / f"{LAB}_station_scape_shell.json").read_text()), json.loads((D / f"{LAB}_station_scape_terrain.json").read_text()))
on = sl.labels_on_disc(g8, fr, az0)
disc = cv2.imread(str(D / f"{LAB}_station_scape_disc.jpg"), cv2.IMREAD_GRAYSCALE)
s = shifts(on, disc, on > 0)
res["disc"] = {"patches": len(s), "median_shift_texels": np.round(np.median(s, 0), 2).tolist(), "p90_abs": np.round(np.percentile(np.abs(s), 90, 0), 2).tolist()}
h = fr["size"] // 2
cv2.imwrite(str(OUT / f"{LAB}_disc_check.jpg"), np.hstack([on[h - 1400:h + 1400:2, h - 1400:h + 1400:2], disc[h - 1400:h + 1400:2, h - 1400:h + 1400:2]]))
rec = pycolmap.Reconstruction(str(BLOCK / "gui_native" / "sparse"))
by = {im.name: im for im in rec.images.values()}
rng = np.load(D / f"{LAB}_ods_centre_depth.npz")["range"]
for name in sys.argv[5:]:
    im = by[name]; cam = rec.cameras[im.camera_id]; cw = im.cam_from_world()
    R, C = np.asarray(cw.rotation.matrix()), np.asarray(im.projection_center())
    img = cv2.imread(str(BLOCK / "images16" / name), cv2.IMREAD_UNCHANGED)
    sc = img.shape[1] / cam.width
    f8 = (np.clip(img[..., :3].mean(2) / np.percentile(img, 99.5), 0, 1) ** 0.5 * 255).astype(np.uint8)
    for tag, r_ in (("with_depth", rng), ("direction_only", None)):
        w = sl.labels_in_frame(g8, cam, R, C, st["pivot_block_m"], st["east_block"], st["north_block"], st["up_block"], r_, az0, sc)
        s = shifts(w, f8, w > 0, 192)
        res[f"{name[:8]} {tag}"] = {"frame_px": [int(f8.shape[1]), int(f8.shape[0])], "camera_px": [cam.width, cam.height], "off_pivot_m": round(float(np.linalg.norm(C - np.asarray(st["pivot_block_m"]))), 3),
                                    "patches": len(s), "median_shift_px": np.round(np.median(s, 0), 2).tolist() if len(s) else None,
                                    "p90_abs": np.round(np.percentile(np.abs(s), 90, 0), 2).tolist() if len(s) else None}
    cv2.imwrite(str(OUT / f"{LAB}_{name[:8]}_check.jpg"), np.hstack([w, f8])[::2, ::2])
print(json.dumps(res, indent=1))
