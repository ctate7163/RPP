"""Before / after numbers for the one-surface mesher test (12 Dec 2026, RPP 1.1.4.dev5): per station folder under a
root, the layers check (rpp.ibr.model_check.layers), the holes and curtains off the pivot, and the surface check
against the block mesh (rpp.ibr.surface_checks).  Nothing is written into the station folders.

    python one_surface_check.py check ROOT TAG     -> ROOT\\_checks\\TAG.json
    python one_surface_check.py summary ROOT       -> ROOT\\_checks\\summary.txt (before against after, worse marked)
"""
import json
import sys
import time
from pathlib import Path

SURF = ("invented_steep_m2_near", "needles_invented_near", "lost_share_near", "uncolored_share_near", "triangles")
WORSE_BY = 1.10          # "worse": more than 10 % above before (and above a small floor)
FLOOR = {"layers_worst": 0.002, "holes": 0.0005, "curtains": 0.0005, "invented_steep_m2_near": 0.02,
         "needles_invented_near": 2, "lost_share_near": 0.005, "uncolored_share_near": 0.001}


def folders(root: Path):
    for f in sorted(root.glob("*/*station_scape_terrain.npz")):
        if not f.relative_to(root).parts[0].startswith("_"):
            yield f.parent, f.name[:-len("_station_scape_terrain.npz")]


def check(root: Path, tag: str) -> int:
    from rpp.ibr import model_check as mc
    out = {}
    for d, prefix in folders(root):
        t0 = time.time()
        rec = {}
        try:
            casters = [mc.Caster(q) for q in mc.load_parts(d, prefix)]
            lay = mc.layers(casters)
            rec["layers"] = lay
            rec["layers_worst"] = lay["worst"]
            op = mc.off_pivot(casters, fade_m=mc.terrain_fade(d, prefix))
            rec["holes"], rec["curtains"] = op["worst_holes"], op["worst_curtains"]
        except Exception as e:                               # noqa: BLE001
            rec["view_failed"] = f"{type(e).__name__}: {e}"
        try:
            from rpp.ibr import surface_checks
            sf = surface_checks.check_folder(d, prefix, write=False)
            for k in SURF:
                rec[k] = sf.get(k)
        except Exception as e:                               # noqa: BLE001
            rec["surface_failed"] = f"{type(e).__name__}: {e}"
        mcf = d / f"{prefix}_model_check.json"
        if mcf.is_file():
            try:
                rec["model_check_flags"] = json.loads(mcf.read_text(encoding="utf-8")).get("flags")
            except ValueError:
                pass
        rec["seconds"] = round(time.time() - t0, 1)
        out[d.name] = rec
        print(d.name, json.dumps({k: v for k, v in rec.items() if k != "layers"}), flush=True)
    (root / "_checks").mkdir(exist_ok=True)
    (root / "_checks" / f"{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


def summary(root: Path) -> int:
    c = root / "_checks"
    b, a = (json.loads((c / f"{t}.json").read_text(encoding="utf-8")) for t in ("before", "after"))
    lines, worse = [], []
    for st in sorted(set(b) | set(a)):
        rb, ra = b.get(st, {}), a.get(st, {})
        lines.append(st)
        for k in ("layers_worst", "holes", "curtains") + SURF:
            vb, va = rb.get(k), ra.get(k)
            mark = ""
            if k in FLOOR and isinstance(vb, (int, float)) and isinstance(va, (int, float)) and va > max(vb * WORSE_BY, FLOOR[k]):
                mark = "   <-- WORSE"
                worse.append(f"{st} {k}")
            lines.append(f"   {k:28s} {vb} -> {va}{mark}")
        lines.append(f"   layers from the mast by ring  {(rb.get('layers') or {}).get('mast_by_ring_m')} -> {(ra.get('layers') or {}).get('mast_by_ring_m')}")
        lines.append(f"   model check flags            {rb.get('model_check_flags')} -> {ra.get('model_check_flags')}")
    lines.append("")
    lines.append("VERDICT: " + ("WORSE in: " + "; ".join(worse) if worse else "nothing worse than before"))
    (c / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if worse else 0


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[2]), sys.argv[3]) if sys.argv[1] == "check" else summary(Path(sys.argv[2])))
