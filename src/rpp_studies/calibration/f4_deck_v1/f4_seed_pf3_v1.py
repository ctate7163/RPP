"""The f4 seed from pf3 final (18 Dec 2026, Christian 16:21: yes to "Reseed from pf3 final and rerun all four parts").

cmods_f4_seed (17 Dec) had been copied from D:\\rover_blocks_f3\\cmods_freeze3, which holds the 18-22 Nov freeze-3
models, not pf3 final.  This builds the pf3-final set once and seeds D:\\rover_blocks\\cmods_f4_seed_pf3 from it:

  * every model file of D:\\scapes\\cmods (the models in use: pf3 final of 4 Dec, the pf3c 100 mm joint of 9 Dec,
    the 26 mm model and the mast chain), except
  * M2020_N_rig.json from pf3\\N6\\navcam_joint (pf3 final's rig, baseline 423.52 mm), not the 5 Dec deck-scale rig
    (423.73 mm, a fit Christian called circular on 8 Dec); D1 fits the baseline itself
  * each file promoted on 4 Dec or 9 Dec is checked against the sha256 that CHANGES.md records for it; a mismatch stops
  * MSL files are left out

    python f4_seed_pf3_v1.py SRC_FOLDER SEED_FOLDER        (SRC built once; SEED by prefreeze4_v1.seed_models)
"""
import hashlib, json, re, shutil, sys
from pathlib import Path

INUSE = Path(r"D:\scapes\cmods")
N6RIG = Path(r"D:\rover_blocks_f3\camera_analysis\pf3\N6\navcam_joint\M2020_N_rig.json")
PROMOS = ("20261204-123914", "20261209-090456")


def sha12(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


def recorded():
    """{file: (sha12, source)} of the 4 Dec pf3-final and 9 Dec pf3c promotions."""
    out, cur = {}, None
    for ln in (INUSE / "CHANGES.md").read_text(encoding="utf-8", errors="replace").splitlines():
        h = re.match(r"^##\s+(\d{8}-\d{6})\s", ln)
        if h:
            cur = h.group(1)
            continue
        m = re.match(r"^\s*-\s+`([^`]+)`\s+([0-9a-f]{12})\s+from\s+`([^`]+)`", ln)
        if m and cur in PROMOS:
            out[m.group(1)] = (m.group(2), m.group(3))
    return out


def build(src):
    src = Path(src)
    rec = recorded()
    need = {"M2020_N_rig.json", "M2020_NL_fisheye_tangential.json", "M2020_NR_fisheye_tangential.json", "M2020_FL.json",
            "M2020_FR.json", "M2020_RL.json", "M2020_RR.json", "M2020_F_rig.json", "M2020_R_rig.json",
            "M2020_ZCAM034_focus_model.json", "M2020_ZCAM048_focus_model.json", "M2020_ZCAM063_focus_model.json",
            "M2020_ZCAM079_focus_model.json", "M2020_ZCAM110_focus_model.json", "M2020_ZCAM100_focus_model.json"}
    miss = sorted(need - set(rec))
    if miss:
        raise SystemExit(f"CHANGES.md has no 4 Dec / 9 Dec record of {miss}")
    if src.is_dir():
        print(f"{src} exists: checking it")
    else:
        tmp = src.with_name(src.name + "_tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for f in sorted(INUSE.iterdir()):
            if f.is_file() and f.name.startswith("M2020_"):
                shutil.copy2(f, tmp / f.name)
        shutil.copy2(N6RIG, tmp / "M2020_N_rig.json")
        (tmp / "SOURCE.md").write_text(
            "# pf3 final for the f4 seed (18 Dec 2026)\n\n" + __doc__ + "\n", encoding="utf-8")
        tmp.rename(src)
    bad = []
    for name, (want, where) in sorted(rec.items()):
        got = sha12(src / name) if (src / name).is_file() else "missing"
        print(f"{name:36s} {got}  recorded {want}  ({where})")
        if got != want:
            bad.append(name)
    if bad:
        raise SystemExit(f"NOT pf3 final: {bad}")
    print("pf3 final: every promoted file matches CHANGES.md")


if __name__ == "__main__":
    build(sys.argv[1])
    sys.path.insert(0, r"D:\rover_blocks\_transfer")
    from prefreeze4_v1 import seed_models
    man, how = seed_models(sys.argv[1], sys.argv[2])
    print(how, len(man["files"]), "files, set", man["set_sha256"])
    sys.exit(1 if "CHANGED" in how else 0)
