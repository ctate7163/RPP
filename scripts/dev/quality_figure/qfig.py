"""One-page quality figure of a station's 3D assets (prototype, 27 Nov 2026).

Sections:
  A  the horizon band of the panorama (left eye), with the frame seams, the sky fill's edge and the clean sky's edge
  B  where the blend shows: brightness steps across the frame seams
  C  mesh continuity to the horizon: the range of the land at the skyline and below it, by azimuth, and the depth jumps
  D  the full 3D model seen as in the viewer, from the pivot (reference) and from 1 m off it (texture)
  E  the same off-pivot views by part: terrain gray, shell orange (17 m) to purple (3 km), rover green
  F  from above: the terrain's height above the local ground (floaters, spikes, pits), and the numbers
"""
import json, subprocess, sys, textwrap
from pathlib import Path
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, "/home/claude/fl")
import glbmesh
from scipy import ndimage

FILL_BGR = np.array((230, 200, 160), np.uint8)      # provenance: the sky filled above the frames
EL_HI, EL_LO = 20.0, -15.0


def band(img, H, el_hi=EL_HI, el_lo=EL_LO):
    r0, r1 = int((90 - el_hi) / 180 * H), int((90 - el_lo) / 180 * H)
    return img[r0:r1], r0, r1


def seams(prov):
    """Frame seams: where the frame that colors the panorama changes (hard edges of the provenance picture)."""
    p = prov.astype(np.int16)
    d = np.zeros(p.shape[:2], np.int32)
    d[:, 1:] += np.abs(p[:, 1:] - p[:, :-1]).sum(2)
    d[1:, :] += np.abs(p[1:] - p[:-1]).sum(2)
    fill = (prov == FILL_BGR).all(2)
    hard = d > 60
    return hard & ~fill, fill


def main(d, lab, out, glb_name=None, eye_up=1.0, side=1.0, dpi=300):
    d = Path(d)
    pano = cv2.imread(str(d / f"{lab}_360_3DTD.jpg"))
    pano = pano[: pano.shape[0] // 2]                     # left eye
    H, W = pano.shape[:2]
    prov = cv2.imread(str(d / "provenance.png"))
    prov = cv2.resize(prov, (W, H), interpolation=cv2.INTER_NEAREST)
    z = np.load(d / f"{lab}_ods_centre_depth.npz")
    rng = cv2.resize(z["range"], (W, H), interpolation=cv2.INTER_NEAREST)
    sc = np.load(d / f"{lab}_ods_sky_clean.npz")
    alpha = cv2.resize(sc["alpha"], (W, H), interpolation=cv2.INTER_LINEAR) > 127
    mc = json.loads((d / f"{lab}_model_check.json").read_text()) if (d / f"{lab}_model_check.json").is_file() else {}
    shell = json.loads((d / f"{lab}_station_scape_shell.json").read_text()) if (d / f"{lab}_station_scape_shell.json").is_file() else {}
    terr = json.loads((d / f"{lab}_station_mesh_terrain.json").read_text()) if (d / f"{lab}_station_mesh_terrain.json").is_file() else {}

    # ---- A/B: horizon band
    seam, fill = seams(prov)
    pb, r0, r1 = band(pano, H)
    sb, fb, ab, rb = seam[r0:r1], fill[r0:r1], alpha[r0:r1], rng[r0:r1]
    ov = pb.copy()
    k3 = np.ones((3, 3), np.uint8)
    ov[cv2.dilate(sb.astype(np.uint8), k3) > 0] = (0, 230, 255)                       # frame seams: yellow
    fe = cv2.morphologyEx(fb.astype(np.uint8), cv2.MORPH_GRADIENT, k3) > 0
    ov[fe] = (255, 0, 255)                                                               # sky fill edge: magenta
    ae = cv2.morphologyEx(ab.astype(np.uint8), cv2.MORPH_GRADIENT, k3) > 0
    ov[ae] = (255, 255, 0)                                                               # clean sky edge: cyan
    L = np.log(np.maximum(pb.astype(np.float32).mean(2), 1.0))
    hp = np.abs(L - cv2.GaussianBlur(L, (0, 0), 6))
    near = cv2.dilate(sb.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    step = np.where(near, hp, 0)
    Lb = cv2.GaussianBlur(L, (0, 0), 2.5)
    gx = np.hypot(cv2.Sobel(Lb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lb, cv2.CV_32F, 0, 1, ksize=3))
    base = cv2.GaussianBlur(gx, (0, 0), 15)                   # the texture's own contrast around
    seamstep = np.where(near, np.maximum(gx - 2.0 * base, 0), 0)   # what a seam adds beyond it
    sky = ~np.isfinite(rb) | (rb <= 0)
    seam_sky = seamstep * sky                    # a seam in the sky should not show at all
    hm = np.clip(seamstep / 0.25, 0, 1)
    gray = cv2.cvtColor(cv2.cvtColor(pb, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) // 2
    heat = gray.copy().astype(np.float32)
    heat[..., 2] += 255 * hm
    heat[..., 1] += 120 * hm * sky
    heat = np.clip(heat, 0, 255).astype(np.uint8)

    # ---- C: continuity along azimuth
    Wc = 1440
    rs = cv2.resize(np.where(np.isfinite(rng) & (rng > 0), rng, np.nan).astype(np.float32), (Wc, 720), interpolation=cv2.INTER_NEAREST)
    el = 90 - (np.arange(720) + 0.5) / 720 * 180
    fin = np.isfinite(rs)
    top = np.where(fin.any(0), fin.argmax(0), -1)                       # the skyline row (highest land)
    sky_rng = np.array([rs[t, j] if t >= 0 else np.nan for j, t in enumerate(top)])
    sky_el = np.array([el[t] if t >= 0 else np.nan for t in top])
    def at(e):
        i = int((90 - e) / 180 * 720); return rs[i]
    jumps = np.zeros(Wc)
    lr = np.log(rs)
    dl = np.abs(np.diff(lr, axis=0))
    for j in range(Wc):
        col = dl[:, j]; okc = np.isfinite(col) & (el[1:] > -20)
        jumps[j] = (col[okc] > np.log(1.5)).sum()
    az = (np.arange(Wc) + 0.5) / Wc * 360

    glb = d / (glb_name or f"{lab}_station_scape.glb")
    # ---- F: from above
    doc, m = glbmesh.load(glb)
    V, F = m["terrain"][0]
    C = V[F].mean(1)
    cell, R = 0.1, 20.0
    n = int(2 * R / cell)
    ij = np.clip(((C[:, [0, 2]] + R) / cell).astype(int), 0, n - 1)
    lo = np.full((n, n), np.inf); np.minimum.at(lo, (ij[:, 1], ij[:, 0]), C[:, 1])
    hi = np.full((n, n), -np.inf); np.maximum.at(hi, (ij[:, 1], ij[:, 0]), C[:, 1])
    has = np.isfinite(lo)
    gf = ndimage.median_filter(np.where(has, lo, np.nan), size=int(2.0 / cell) | 1)
    gap_up = np.where(has, hi - gf, np.nan)
    gap_dn = np.where(has, gf - lo, np.nan)

    # anomalies: pieces of the terrain well above or below the local ground, largest first
    labs, nb = ndimage.label((np.nan_to_num(gap_up) > 0.6) | (np.nan_to_num(gap_dn) > 0.6))
    anomalies = []
    for i in range(1, nb + 1):
        sel = labs == i
        if sel.sum() * cell * cell < 0.15:
            continue
        yy, xx = np.nonzero(sel)
        x_, z_ = (xx.mean() + 0.5) * cell - R, (yy.mean() + 0.5) * cell - R
        up_ = float(np.nanmax(np.where(sel, gap_up, np.nan))); dn_ = float(np.nanmax(np.where(sel, gap_dn, np.nan)))
        g_ = float(np.nanmedian(np.where(sel, gf, np.nan)))
        anomalies.append({"area": float(sel.sum() * cell * cell), "x": x_, "z": z_, "up": up_, "down": dn_, "ground": g_})
    anomalies.sort(key=lambda a: -a["area"] * max(a["up"], a["down"]))
    anomalies = anomalies[:4]
    # ---- D/E: renders
    qr = Path("/tmp/qr") / lab
    qr.mkdir(parents=True, exist_ok=True)
    link = Path("/tmp/kweb") / f"{lab}.glb"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(glb)
    views = []
    for yaw in (0, 90, 180, 270):
        y = np.radians(yaw)
        right = np.array([np.cos(y), 0, np.sin(y)])                     # the eye moved to the right of the view
        e_off = (right * side + np.array([0, eye_up, 0])).round(3).tolist()
        views += [{"name": f"t_pivot_{yaw}", "eye": [0, 0, 0], "yaw": yaw, "pitch": -6, "mode": 0},
                  {"name": f"t_off_{yaw}", "eye": e_off, "yaw": yaw, "pitch": -6, "mode": 0},
                  {"name": f"p_off_{yaw}", "eye": e_off, "yaw": yaw, "pitch": -6, "mode": 1},
                  {"name": f"p_up_{yaw}", "eye": [0, 9, 0], "yaw": yaw, "pitch": -32, "mode": 1}]
    for k, an in enumerate(anomalies):
        tgt = np.array([an["x"], an["ground"] + 0.3, an["z"]])
        dirh = np.array([an["x"], 0.0, an["z"]]); dist = float(np.linalg.norm(dirh)); dirh /= max(dist, 1e-6)
        eye = np.array([0.0, 0.5, 0.0]) + np.array([-dirh[2], 0.0, dirh[0]]) * 1.0           # 1 m to the side, 0.5 m up
        dv = tgt - eye; yaw = float(np.degrees(np.arctan2(dv[0], -dv[2]))); pitch = float(np.degrees(np.arctan2(dv[1], np.hypot(dv[0], dv[2]))))
        an.update(yaw=yaw, dist=dist)
        views += [{"name": f"a_tex_{k}", "eye": eye.round(3).tolist(), "yaw": yaw, "pitch": pitch, "mode": 0, "fov": 60},
                  {"name": f"a_par_{k}", "eye": eye.round(3).tolist(), "yaw": yaw, "pitch": pitch, "mode": 1, "fov": 60}]
    for yaw in range(0, 360, 45):
        y = np.radians(yaw); right = np.array([np.cos(y), 0, np.sin(y)])
        e_off = (right * side + np.array([0, eye_up, 0])).round(3).tolist()
        views.append({"name": f"h_{yaw}", "eye": e_off, "yaw": yaw, "pitch": 2, "mode": 0, "fov": 40})
    (qr / "views.json").write_text(json.dumps(views))
    # render each view at the pixel size its panel gets on the page (a quarter of the 26 in width at the dpi)
    rw = int(round(26 / 4 * dpi / 100)) * 100
    r = subprocess.run(["node", "/tmp/kweb/rshot.mjs", f"{lab}.glb", str(qr), str(qr / "views.json"), str(rw), str(rw // 2), "92"],
                       capture_output=True, text=True, timeout=3600 * max(1, dpi // 150))
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])

    def shot(n):
        a = cv2.imread(str(qr / f"{n}.png"))
        return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)

    # ---- figure
    fig = plt.figure(figsize=(26, 56), dpi=130)
    gs = fig.add_gridspec(15, 4, height_ratios=[1.0, 1.0, 1.0, 1.0, 1.15, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 0.05, 2.3],
                          hspace=0.45, wspace=0.05, top=0.975, bottom=0.01)
    ext = [0, 360, EL_LO, EL_HI]
    def bandax(row, img, title, note):
        for half in (0, 1):
            ax = fig.add_subplot(gs[row + half, :])
            w2 = img.shape[1] // 2
            ax.imshow(cv2.cvtColor(img[:, half * w2:(half + 1) * w2], cv2.COLOR_BGR2RGB), extent=[180 * half, 180 * (half + 1), EL_LO, EL_HI],
                      aspect="auto", interpolation="lanczos")
            if half == 0:
                ax.set_title(title, loc="left", fontsize=15, fontweight="bold")
            else:
                ax.text(0, -0.22, note, transform=ax.transAxes, fontsize=11, va="top")
            ax.set_xticks(range(180 * half, 180 * (half + 1) + 1, 15)); ax.set_ylabel("elevation (deg)")
            ax.axhline(0, color="w", lw=0.5, ls=":")
    bandax(0, ov, f"A  {lab}: the horizon band of the panorama (left eye, el {EL_LO:+.0f} to {EL_HI:+.0f} deg; azimuth east of north)",
           "yellow: a frame seam (where the frame coloring the panorama changes)   magenta: the edge of the sky filled above the frames   "
           "cyan: the edge of the cleaned sky (above it the sky is the smooth model; below it, as rendered)")
    bandax(2, heat, "B  Where the blend shows: brightness steps along the frame seams (red: on land; orange-red: in the sky)",
           f"a seam's step should be invisible. Seam step in the sky (sum): {float(seam_sky.sum()) / 1e3:.1f} k;  on land: {float((seamstep * ~sky).sum()) / 1e3:.1f} k  "
           "(units: summed log-brightness gradient within 3 px of a seam; compare stations)")
    ax = fig.add_subplot(gs[4, :])
    ax.semilogy(az, sky_rng, ".", ms=2, color="tab:purple", label="range of the skyline (the highest land)")
    for e_, c_ in ((0, "tab:blue"), (-5, "tab:green"), (-10, "tab:olive")):
        ax.semilogy(az, at(e_), lw=0.8, color=c_, label=f"range at el {e_:+d} deg")
    for y_, t_ in ((17, "shell starts (17 m)"), (20, "terrain ends (20 m)"), (3000, "sky dome (3 km)")):
        ax.axhline(y_, ls="--", color="k", lw=0.8); ax.text(361, y_, t_, fontsize=10, va="center")
    ax.set_xlim(0, 360); ax.set_ylim(1, 5000); ax.set_xticks(range(0, 361, 30)); ax.set_ylabel("range from the pivot (m)")
    ax2 = ax.twinx(); ax2.bar(az, jumps, width=360 / Wc, color="tab:red", alpha=0.35); ax2.set_ylim(0, max(4, jumps.max() * 3))
    ax2.set_ylabel("depth jumps > x1.5 in the column (red bars)", color="tab:red")
    ax.legend(loc="upper left", fontsize=10, ncol=4)
    ax.set_title("C  Mesh continuity to the horizon: what the panorama measured, by azimuth (a gap in a line = no measured land there)",
                 loc="left", fontsize=15, fontweight="bold")
    ax.text(0, -0.17, "Where the skyline range jumps or a line breaks, the full 3D model must bridge it: a step quad (curtain) or a hole. "
            f"Shell: {shell.get('step_quads', '?')} step quads, {shell.get('back_quads', '?')} back-layer quads; "
            f"off the terrain {((shell.get('off_terrain') or {}).get('off_terrain_deg2', '?'))} deg2", transform=ax.transAxes, fontsize=11, va="top")
    titles = {5: ("D1  The full 3D file from the pivot (should match the panorama)", "t_pivot"),
              6: (f"D2  The same from {side:g} m to the right and {eye_up:g} m up (the viewer's move limit): texture", "t_off"),
              7: ("E  The same off-pivot views by part: terrain gray, shell orange (17 m) to purple (3 km), rover green", "p_off"),
              8: ("F1  From 9 m above the pivot, looking 32 deg down, by part (floaters, walls, the terrain's edge against the shell)", "p_up")}
    for row, (t, pre) in titles.items():
        for i, yaw in enumerate((0, 90, 180, 270)):
            ax = fig.add_subplot(gs[row, i])
            ax.imshow(shot(f"{pre}_{yaw}")); ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(f"looking az {yaw} ({'NESW'[i]})", fontsize=11)
            if i == 0:
                ax.set_title(t, loc="left", fontsize=15, fontweight="bold")
    for k in range(4):
        for j, pre in enumerate(("a_tex", "a_par")):
            ax = fig.add_subplot(gs[9 + k // 2, (k % 2) * 2 + j])
            ax.set_xticks([]); ax.set_yticks([])
            if k < len(anomalies):
                an = anomalies[k]
                ax.imshow(shot(f"{pre}_{k}"))
                ax.set_xlabel((f"G{k + 1}: {an['area']:.1f} m2 at {an['dist']:.1f} m, az {an['yaw'] % 360:.0f}; up {an['up']:.1f} m / down {an['down']:.1f} m"
                               if j == 0 else f"G{k + 1}: parts"), fontsize=11)
            else:
                ax.axis("off")
            if k == 0 and j == 0:
                ax.set_title("G  The largest terrain anomalies (F2), from 1 m to the side and 0.5 m up, 60 deg field: texture | parts",
                             loc="left", fontsize=15, fontweight="bold")
    for i, yaw in enumerate(range(0, 360, 45)):
        ax = fig.add_subplot(gs[11 + i // 4, i % 4]); ax.set_xticks([]); ax.set_yticks([])
        ax.imshow(shot(f"h_{yaw}")); ax.set_xlabel(f"H{i + 1}: toward az {yaw}", fontsize=11)
        if i == 0:
            ax.set_title(f"H  Horizon close-ups from {side:g} m right and {eye_up:g} m up, 40 deg field: the terrain's edge (20 m), the shell beyond, the skyline, the sky blend",
                         loc="left", fontsize=15, fontweight="bold")
    ax = fig.add_subplot(gs[14, 0:2])
    im = ax.imshow(np.nan_to_num(np.fmax(gap_up, 0)), extent=[-R, R, R, -R], cmap="magma", vmin=0, vmax=2)
    ax.imshow(np.where(np.nan_to_num(gap_dn) > 0.5, 1.0, np.nan), extent=[-R, R, R, -R], cmap="cool", vmin=0, vmax=1, alpha=0.9)
    for rr in (5, 10, 15, 20):
        ax.add_patch(plt.Circle((0, 0), rr, fill=False, color="w", lw=0.5, ls=":"))
    ax.set_xlabel("east (m)"); ax.set_ylabel("south (m)")
    ax.set_title("F2  The terrain from above: height above the local ground (m);\n    blue-cyan: more than 0.5 m below it (pits, spikes down)", loc="left", fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.04, label="above the ground (m)")
    ax = fig.add_subplot(gs[14, 2:]); ax.axis("off")
    fl = (terr.get("top_sheet") or terr).get("floaters") if isinstance(terr.get("top_sheet") or terr, dict) else {}
    lines = [f"Station {lab}", "",
             "Model check (from the pivot and 25 eyes within 1 m):",
             f"  see-through (holes), worst eye   {100 * float((mc.get('off_pivot') or {}).get('worst_holes') or 0):.3f} % of the view",
             f"  curtains, worst eye              {100 * float((mc.get('off_pivot') or {}).get('worst_curtains') or 0):.2f} % of the view",
             f"  largest wrong piece (pivot)      {(mc.get('pivot') or {}).get('largest_wrong_deg2', '?')} deg2",
             f"  shell vs panorama by 30 deg      {(mc.get('pivot') or {}).get('shell_mean_by_30deg', '?')}",
             *textwrap.wrap(f"  flags: {', '.join(mc.get('flags') or []) or 'none'}", 66, subsequent_indent="         "), "",
             "Terrain:",
             f"  triangles                  {terr.get('triangles', '?')}",
             f"  floaters lowered           {(fl or {}).get('m2', '?')} m2 in {(fl or {}).get('pieces', '?')} pieces",
             f"  over 0.5 m above ground    {float(np.nansum(gap_up > 0.5)) * cell * cell:.1f} m2",
             f"  over 0.5 m below ground    {float(np.nansum(gap_dn > 0.5)) * cell * cell:.1f} m2", "",
             "Shell:",
             f"  triangles {shell.get('triangles', '?')}, step quads {shell.get('step_quads', '?')}, back quads {shell.get('back_quads', '?')}",
             f"  texture {shell.get('texture_px', '?')}, skyline max {shell.get('panorama_skyline_max_deg', '?')} deg", "",
             "Blend:",
             f"  frame seams in the band    {int(sb.sum())} px", f"  seam step, sky / land      {float(seam_sky.sum()) / 1e3:.1f} k / {float((seamstep * ~sky).sum()) / 1e3:.1f} k",
             f"  sky filled above frames    {float(fill[: H // 2].mean()) * 100:.0f} % of the upper half"]
    ax.text(0.1, 1, "\n".join(lines), va="top", family="monospace", fontsize=13)
    fig.suptitle(f"{lab} - quality of the 3D assets (prototype, 27 Nov 2026)", fontsize=22, fontweight="bold", y=0.99)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print("written", out, {k: mc.get(k) for k in list(mc)[:12]})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], dpi=int(sys.argv[4]) if len(sys.argv) > 4 else 300)
