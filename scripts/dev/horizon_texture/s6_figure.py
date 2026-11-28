import json, numpy as np, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
rgb = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
M = json.load(open("/tmp/st/metric.json"))
fig = plt.figure(figsize=(13, 18.5))
gs = fig.add_gridspec(6, 3, height_ratios=[1, 1, 1.15, 1, 1.0, 0.75], hspace=0.38, wspace=0.04, top=0.955, bottom=0.03, left=0.14, right=0.98)
fig.suptitle("Horizon texture study (27 Nov 2026): the shell's own strip (A, now) vs the shell on the terrain disc (B) vs the panorama (C)", fontsize=13, fontweight="bold")
lab = "Sol0569_Z34"
def row(r, v, box, title, labs=("A  now: shell strip, 8192 px around (22.8 px/deg)", "B  shell on the disc (41.4 out, 65 around)", "C  the 16k panorama (45.5 px/deg)"), st=lab):
    for i, suf in enumerate(("", "_B", "_C")):
        ax = fig.add_subplot(gs[r, i]); y0, y1, x0, x1 = box
        ax.imshow(rgb(f"/tmp/st/{st}{suf}/{v}.png")[y0:y1, x0:x1]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(labs[i], fontsize=9)
        if i == 0: ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
row(0, "b_315", (250, 650, 500, 1100), "1  Far land, Enchanted Lake Mastcam-Z (Sol0569_Z34), az 315, el +2 to +6 deg, 6 deg field (133 px/deg on screen)")
row(1, "p_330", (250, 650, 500, 1100), "2  Same station, az 330, el 0 to +3 deg: B nearly matches the panorama; A is the 16k panorama at half its resolution")
row(2, "b_330", (0, 800, 0, 1600), "3  The catch: above the disc's skyline circle (+5.9 deg here) the disc has 1.5 px/deg outward, so B streaks (top of B)")
for i, (v, t) in enumerate((("f_20", "A  now"), ("f_20", "B"))):
    ax = fig.add_subplot(gs[3, i]); ax.imshow(rgb(f"/tmp/st/{lab}{'' if i == 0 else '_B'}/{v}.png")[150:650, 250:1350]); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(t + ("  (the terrain fades into the blurrier strip at 18-20 m)" if i == 0 else "  (one texture: no step at 18-20 m)"), fontsize=9)
    if i == 0: ax.set_title("4  The terrain's edge (20 m, el -5.5 deg), az 20, 8 deg field", loc="left", fontsize=11, fontweight="bold")
ax = fig.add_subplot(gs[3, 2])
x = np.arange(2); w = 0.26
for k, (c, n) in enumerate((("#9e9e9e", "A now"), ("#2b7bba", "B shell on disc"), ("#e08214", "C panorama"))):
    vals = [M[s]["ABC"[k]]["fine"] for s in ("Sol0565", "Sol0569_Z34")]
    ax.bar(x + (k - 1) * w, vals, w, color=c, label=n)
    for xi, vv in zip(x + (k - 1) * w, vals): ax.text(xi, vv, f"{vv:.4f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(["Sol0565 Navcam\n8k panorama, frames 25.8 px/deg", "Sol0569_Z34 Mastcam-Z\n16k panorama, frames 41.4 px/deg"], fontsize=8)
ax.set_ylabel("fine detail on far land (rms DoG of log brightness)", fontsize=8); ax.legend(fontsize=8, loc="upper left")
ax.set_title("5  Measured detail, 13 views from the pivot", loc="left", fontsize=11, fontweight="bold")
# survey
S = [("Navcam, half-resolution frames", 33, 25.8, 22.8), ("Navcam, quarter-resolution frames", 3, 12.9, 22.8), ("Navcam, full-resolution frames", 2, 51.5, 45.5), ("Mastcam-Z", 22, 41.4, 45.5)]
ax = fig.add_subplot(gs[4, :2]); y = np.arange(len(S))
ax.barh(y + 0.27, [s[2] for s in S], 0.25, color="#4d4d4d", label="frames (median)")
ax.barh(y, [s[3] for s in S], 0.25, color="#e08214", label="panorama (stereo view)")
ax.barh(y - 0.27, [22.8] * len(S), 0.25, color="#9e9e9e", label="shell strip now (8192 px around)")
ax.axvline(40.4, color="#2b7bba", ls="--", lw=1.2); ax.axvline(63.4, color="#2b7bba", ls=":", lw=1.2)
ax.text(40.6, -0.55, "disc outward (40.4)", color="#2b7bba", fontsize=8); ax.text(63.6, -0.55, "disc around (63.4)", color="#2b7bba", fontsize=8)
ax.set_yticks(y); ax.set_yticklabels([f"{n} ({c})" for n, c in (("Navcam half-res", 33), ("Navcam quarter-res", 3), ("Navcam full-res", 2), ("Mastcam-Z", 22))], fontsize=9); ax.set_xlabel("pixels per degree at the horizon", fontsize=9)
ax.set_xlim(0, 80); ax.set_ylim(3.6, -0.75); ax.legend(fontsize=8, loc="lower right")
ax.set_title("6  Survey of the 60 station folders: the frames' resolution, the panorama's, the shell's and the disc's", loc="left", fontsize=11, fontweight="bold")
ax = fig.add_subplot(gs[4, 2]); ax.axis("off")
ax.text(0, 1, "The shell is 8192 px around at every station,\nincluding the 24 with 16k panoramas.\n\n"
        "The disc's skyline circle comes from the mesh:\n32 of 47 stations checked have land more than\n1 deg above it (up to 44 deg, near walls).", va="top", fontsize=9)
ax = fig.add_subplot(gs[5, :]); ax.axis("off")
txt = ("What this shows\n"
       "- Mastcam-Z (22 stations) and the two full-resolution Navcam stations: the full 3D horizon is the 16k panorama at half its resolution. B recovers most of it\n"
       "  (fine detail +47 %; still 21 % under the panorama, as the disc is 41.4 px/deg outward and the GPU filters it once more).\n"
       "- Navcam 8k stations (36): the frames are 25.8 px/deg, so nothing can get much sharper than the panorama. B still adds +29 % fine detail over A and equals\n"
       "  the panorama: A loses detail of its own by resampling the panorama a second time into a texture that has no spare pixels.\n"
       "- B removes the step at the terrain's edge (18-20 m), where the sharp terrain fades into the softer strip.\n"
       "- B fails above the disc's skyline circle (panel 3): the circle is set from the mesh's skyline, not the panorama's, and above it the disc keeps 1.5 px/deg outward.\n"
       "  The fix is a skyline circle that follows the panorama's skyline by azimuth. That means texturing the disc again from the frames: a model remake, no new panoramas.\n"
       "- Geometry blemishes (the smeared slabs at az 140, the skyline ribbons) are the same in A and B: the texture change does not touch them.")
ax.text(0, 1, txt, va="top", fontsize=9.2, family="DejaVu Sans")
fig.savefig("/home/claude/out/horizon_texture_study.png", dpi=200)
print("ok")
