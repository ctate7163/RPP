"""Before / after numbers for the one-surface mesher test (12 Dec 2026, RPP 1.1.4.dev5): per station folder under a
root, the layers check (rpp.ibr.model_check.layers), the holes and curtains off the pivot, and the surface check
against the block mesh (rpp.ibr.surface_checks).  Nothing is written into the station folders.

    python one_surface_check.py check ROOT TAG [STATION ...]     -> ROOT\\_checks\\TAG.json (only these stations)
    python one_surface_check.py summary ROOT [BEFORE AFTER NAME] -> ROOT\\_checks\\NAME.txt (default before, after,
                                                                    summary): before against after, worse marked; the
                                                                    render classes (render_classes.py) as a log beside
"""
import json
import sys
import time
from pathlib import Path

SURF = ("invented_steep_m2_near", "needles_invented_near", "lost_share_near", "uncolored_share_near", "triangles")
WORSE_BY = 1.10          # "worse": more than 10 % above before (and above a small floor)
FLOOR = {"vertical_twice": 0.005, "vertical_none": 0.005, "layers_worst": 0.002, "holes": 0.0005, "curtains": 0.0005, "invented_steep_m2_near": 0.02,
         "needles_invented_near": 2, "lost_share_near": 0.005, "uncolored_share_near": 0.001}


def folders(root: Path):
    for f in sorted(root.glob("*/*station_scape_terrain.npz")):
        if not f.relative_to(root).parts[0].startswith("_"):
            yield f.parent, f.name[:-len("_station_scape_terrain.npz")]


RINGS = (0.0, 4.0, 12.0, 20.0, 30.0, 40.0)


def vertical_lines(V, F, step=0.05, radius=40.0):
    """dev6: the share of vertical lines (y up, the pivot at the origin) that cross the terrain twice or more, and
    that find none, per ring - the number the unit test asserts; the layers check is blind past 3 cm along the ray."""
    import numpy as np
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    g = np.arange(-radius, radius, step, dtype=np.float32)
    gx, gz = np.meshgrid(g, g)
    h = np.hypot(gx, gz)
    m = h < radius
    gx, gz, h = gx[m], gz[m], h[m]
    rays = np.stack([gx, np.full_like(gx, 500.0), gz, np.zeros_like(gx), np.full_like(gx, -1.0), np.zeros_like(gx)], axis=1)
    c = sc.count_intersections(o3d.core.Tensor(rays)).numpy()
    out = {}
    for lo, hi in zip(RINGS[:-1], RINGS[1:]):
        k = (h >= lo) & (h < hi)
        out[f"{lo:g}-{hi:g}"] = {"twice": round(float((c[k] > 1).mean()), 4), "none": round(float((c[k] == 0).mean()), 4)}
    return out, round(float((c > 1).mean()), 5), round(float((c == 0).mean()), 5)


def check(root: Path, tag: str, stations=()) -> int:
    from rpp.ibr import model_check as mc
    out = {}
    found = set()
    for d, prefix in folders(root):
        found.add(d.name)
        if stations and d.name not in stations:
            continue
        t0 = time.time()
        rec = {}
        try:
            casters = [mc.Caster(q) for q in mc.load_parts(d, prefix)]
            lay = mc.layers(casters)
            rec["layers"] = lay
            rec["layers_worst"] = lay["worst"]
            op = mc.off_pivot(casters, fade_m=mc.terrain_fade(d, prefix))
            rec["holes"], rec["curtains"] = op["worst_holes"], op["worst_curtains"]
            t = casters[0].part                                  # the terrain alone
            rec["vertical_by_ring"], rec["vertical_twice"], rec["vertical_none"] = vertical_lines(t["V"], t["F"])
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
    for st in stations:                                      # 1.1.5.dev24: a station named but not there says so
        if st not in found:
            out[st] = {"not_found": f"no {root / st / '*station_scape_terrain.npz'}"}
            print(st, "not found", flush=True)
    (root / "_checks").mkdir(exist_ok=True)
    (root / "_checks" / f"{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


FAILED_KEYS = ("not_found", "view_failed", "surface_failed")


def _failed(rec: dict) -> str:
    return "; ".join(f"{k}: {rec[k]}" for k in FAILED_KEYS if rec.get(k))


RENDER = ("terrain_lost_median", "terrain_lost_worst", "sky_covered_median", "sky_covered_worst", "hardware_iou_median")


def _render(c: Path, tag: str) -> dict:
    try:
        return json.loads((c / f"render_classes_{tag}.json").read_text(encoding="utf-8")).get("stations") or {}
    except (OSError, ValueError):
        return {}


def summary(root: Path, before: str = "before", after: str = "after", name: str = "summary") -> int:
    c = root / "_checks"
    b, a = (json.loads((c / f"{t}.json").read_text(encoding="utf-8")) for t in (before, after))
    rb_, ra_ = _render(c, before), _render(c, after)
    lines, worse, failed, no_before = [], [], [], []
    for st in sorted(set(b) | set(a)):
        rb, ra = b.get(st, {}), a.get(st, {})
        lines.append(st)
        # 1.1.5.dev24 (15 Dec 2026: Taylorfjellet's five stations had no before-records - the check ran before they
        # existed - and the verdict said "nothing worse"): a station with nothing to compare, or whose after-record
        # failed, is named and the verdict says so; "nothing worse" only when every station was compared
        if not ra or _failed(ra):
            failed.append(st)
            lines.append(f"   AFTER FAILED: {_failed(ra) or 'no after-record'}")
        if not rb or _failed(rb):
            no_before.append(st)
            lines.append(f"   NO BEFORE-RECORD: {_failed(rb) or 'not in ' + before}")
        for k in ("vertical_twice", "vertical_none", "layers_worst", "holes", "curtains") + SURF:
            vb, va = rb.get(k), ra.get(k)
            mark = ""
            if k in FLOOR and isinstance(vb, (int, float)) and isinstance(va, (int, float)) and va > max(vb * WORSE_BY, FLOOR[k]):
                mark = "   <-- WORSE"
                worse.append(f"{st} {k}")
            lines.append(f"   {k:28s} {vb} -> {va}{mark}")
        lines.append(f"   layers from the mast by ring  {(rb.get('layers') or {}).get('mast_by_ring_m')} -> {(ra.get('layers') or {}).get('mast_by_ring_m')}")
        lines.append(f"   vertical lines by ring        {rb.get('vertical_by_ring')} -> {ra.get('vertical_by_ring')}")
        lines.append(f"   model check flags            {rb.get('model_check_flags')} -> {ra.get('model_check_flags')}")
        if st in rb_ or st in ra_:                               # the mask model's reading of the renders: a log, no verdict
            for k in RENDER:
                lines.append(f"   render classes: {k:22s} {(rb_.get(st) or {}).get(k)} -> {(ra_.get(st) or {}).get(k)}")
        else:
            lines.append("   render classes: not run")
    lines.append("")
    parts = []
    if failed:
        parts.append("FAILED in: " + ", ".join(failed))
    if worse:
        parts.append("WORSE in: " + "; ".join(worse))
    if no_before:
        parts.append("NO BEFORE-RECORDS for: " + ", ".join(no_before) + " (not compared)")
    if not (set(b) | set(a)):
        parts.append("NO RECORDS at all (nothing compared)")
    lines.append("VERDICT: " + (" | ".join(parts) if parts else "nothing worse than before"))
    (c / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 2 if failed else 1 if worse else 3 if (no_before or not (set(b) | set(a))) else 0


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[2]), sys.argv[3], tuple(sys.argv[4:])) if sys.argv[1] == "check"
             else summary(Path(sys.argv[2]), *sys.argv[3:6]))
