"""Sky model features on the horizon strip (el +30 .. -8 deg, 4096 x 432) from a station folder's 1.0.6 products."""
import numpy as np, cv2
from pathlib import Path
W, R0, NR = 4096, 683, 432
DEG = 38.0 / NR
NAMES = []


def _wrapblur(a, k):
    """Box blur along the azimuth, wrapping around."""
    p = k // 2
    b = np.concatenate([a[:, -p:], a, a[:, :p]], 1)
    return cv2.blur(b, (k, 1))[:, p:-p]


def _g(a, s):
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REPLICATE)


def strip_inputs(folder, lab):
    d = Path(folder)
    eye = cv2.imread(str(d / f"{lab}_ods_left_16.png"), cv2.IMREAD_UNCHANGED)[..., :3].astype(np.float32)
    rgb = cv2.resize(eye, (W, 2048), interpolation=cv2.INTER_AREA)[R0:R0 + NR]
    z = np.load(d / f"{lab}_ods_centre_depth.npz")
    rng = z["range"]; H = rng.shape[0]; f = rng.shape[1] // W
    r = rng[R0 * f:(R0 + NR) * f]
    fin = np.isfinite(r)
    cnt = cv2.resize(fin.astype(np.float32), (W, NR), interpolation=cv2.INTER_AREA)
    rr = cv2.resize(np.where(fin, np.log10(np.maximum(r, 0.1)), 0).astype(np.float32), (W, NR), interpolation=cv2.INTER_AREA)
    lr = np.where(cnt > 0.01, rr / np.maximum(cnt, 1e-3), 0)
    lab8 = z["label"][R0 * f:(R0 + NR) * f][f // 2::f, f // 2::f]
    w = cv2.imread(str(d / f"{lab}_ods_sky_weight.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    w = cv2.resize(w, (W, 2048), interpolation=cv2.INTER_LINEAR)[R0:R0 + NR]
    pv = cv2.imread(str(d / "provenance.png"))
    im = ~(pv == np.array((230, 200, 160), np.uint8)).all(2)
    f2 = pv.shape[1] // W
    im = cv2.resize(im[R0 * f2:(R0 + NR) * f2].astype(np.float32), (W, NR), interpolation=cv2.INTER_AREA)
    return dict(rgb=rgb, cnt=cnt, lr=lr, label=lab8, w=w, imaged=im)


def features(x):
    rgb, cnt, lr, w, im = x["rgb"], x["cnt"], x["lr"], x["w"], x["imaged"]
    sure = (w > 0.98) & (im > 0.99) & (cnt < 0.01)
    if sure.sum() < 2000:
        sure = (w > 0.98) & (cnt < 0.01)
    ref = np.median(rgb[sure], axis=0) if sure.sum() > 100 else np.percentile(rgb.reshape(-1, 3), 90, axis=0)
    lc = np.clip(np.log(np.maximum(rgb, 1.0) / np.maximum(ref, 1.0)), -4, 1.5)      # color against the station's sure sky
    L = lc.mean(2); c1 = lc[..., 2] - lc[..., 1]; c2 = lc[..., 0] - lc[..., 1]      # cv2 order: B G R
    F, N = [], []
    def add(n, a):
        N.append(n); F.append(a.astype(np.float32))
    add("L", L); add("c_rg", c1); add("c_bg", c2)
    for s in (3, 12, 48):
        Ls = _g(L, s); add(f"L_s{s}", Ls); add(f"c_rg_s{s}", _g(c1, s)); add(f"c_bg_s{s}", _g(c2, s))
        add(f"L_std{s}", np.sqrt(np.maximum(_g(L * L, s) - Ls * Ls, 0)))
        add(f"L_dy{s}", cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3) * s); add(f"L_dx{s}", np.abs(cv2.Sobel(Ls, cv2.CV_32F, 1, 0, ksize=3)) * s)
    top = np.median(L[:40], axis=0)[None, :]                    # the column's sky above (el 26.5 .. 30)
    add("L_vs_top", L - _wrapblur(top, 41))
    add("L_vs_row", L - np.median(L, axis=1)[:, None])
    Lh = _wrapblur(L, 301); add("L_vs_az", L - Lh)
    add("measured", cnt); add("log_range", lr); add("measured_s3", _g(cnt, 3)); add("measured_s12", _g(cnt, 12))
    has = cnt > 0.5                                             # rows above the measured surface's top in the column
    first = np.where(has.any(0), has.argmax(0), NR).astype(np.float32)
    first = _wrapblur(first[None, :], 15)[0]
    rows = np.arange(NR, dtype=np.float32)[:, None]
    add("above_measured_deg", (first[None, :] - rows) * DEG)
    far = (x["label"] >= 2).astype(np.float32); add("far_label", far); add("far_label_s6", _g(far, 6))
    add("label", x["label"].astype(np.float32))
    add("sky_weight", w); add("imaged", im); add("imaged_s12", _g(im, 12))
    add("elevation", np.repeat(30.0 - (rows + 0.5) * DEG, W, 1))
    # the darkest and the most textured thing above this pixel in its column: sky has nothing over it
    add("L_min_above", np.minimum.accumulate(_g(L, 3), axis=0)); add("std_max_above", np.maximum.accumulate(F[N.index("L_std3")], axis=0))
    add("L_max_below", np.maximum.accumulate(_g(L, 3)[::-1], axis=0)[::-1])
    return np.stack(F, -1), N
