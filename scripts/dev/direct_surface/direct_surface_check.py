"""The full-3D terrain of every station folder under a root against its block mesh (rpp.ibr.surface_checks), for the
direct-surface test (10 Dec 2026).  Nothing is written into the station folders.

    python direct_surface_check.py check ROOT TAG     -> ROOT\\_checks\\TAG.json
    python direct_surface_check.py summary ROOT       -> ROOT\\_checks\\summary.txt (before against after)
"""
import json
import sys
import time
from pathlib import Path

KEYS = ("invented_steep_m2_near", "invented_gentle_m2_near", "needles_invented_near", "lost_share_near",
        "uncolored_share_near", "p99_near", "triangles")


def folders(root: Path):
    found = sorted(root.glob("*/*station_scape_terrain.npz")) + sorted(root.glob("*/*/*station_scape_terrain.npz"))
    for f in found:                                          # the station's folder (terrain only) and its variants
        if not f.relative_to(root).parts[0].startswith("_") and (f.parent / "mesh.ply").is_file():
            yield f.parent, f.name[:-len("_station_scape_terrain.npz")]


def check(root: Path, tag: str) -> int:
    from rpp.ibr import surface_checks
    out = {}
    for d, prefix in folders(root):
        name = str(d.relative_to(root)).replace("\\", "/")
        t0 = time.time()
        try:
            rec = surface_checks.check_folder(d, prefix, write=False)
            mc = d / f"{prefix}_model_check.json"
            if mc.is_file():
                rec["model_check_flags"] = json.loads(mc.read_text(encoding="utf-8")).get("flags")
            tj = d / f"{prefix}_station_scape_terrain.json"
            if tj.is_file():
                t = json.loads(tj.read_text(encoding="utf-8"))
                rec["terrain_kind"] = "direct" if t.get("direct") else ("sheet" if t.get("top_sheet") else None)
        except Exception as e:                                   # noqa: BLE001 - the next folder still
            rec = {"failed": f"{type(e).__name__}: {e}"}
        rec["seconds"] = round(time.time() - t0, 1)
        out[name] = rec
        print(name, json.dumps({k: rec.get(k) for k in ("failed", "flags", "terrain_kind", "seconds") if rec.get(k) is not None}), flush=True)
    c = root / "_checks"
    c.mkdir(exist_ok=True)
    (c / f"{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0 if out and not any("failed" in r for r in out.values()) else 2


def _get(rec, key):
    if key in rec:
        return rec[key]
    for v in rec.values():
        if isinstance(v, dict) and key in v:
            return v[key]
    return None


def summary(root: Path) -> int:
    c = root / "_checks"
    b = json.loads((c / "before.json").read_text(encoding="utf-8"))
    a = json.loads((c / "after.json").read_text(encoding="utf-8"))
    lines = ["the full-3D terrain against the block mesh: before (height-map sheet) -> after (block mesh decimated directly)", ""]
    for name in sorted(set(b) | set(a)):
        rb, ra = b.get(name) or {}, a.get(name) or {}
        lines.append(f"{name}   kind {rb.get('terrain_kind')} -> {ra.get('terrain_kind')}")
        for r, t in ((rb, "before"), (ra, "after")):
            if "failed" in r:
                lines.append(f"   {t} FAILED: {r['failed']}")
        for k in KEYS:
            lines.append(f"   {k:28s} {_get(rb, k)} -> {_get(ra, k)}")
        lines.append(f"   surface flags                {rb.get('flags')} -> {ra.get('flags')}")
        lines.append(f"   model check flags            {rb.get('model_check_flags')} -> {ra.get('model_check_flags')}")
        lines.append("")
    (c / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[2]), sys.argv[3]) if sys.argv[1] == "check" else summary(Path(sys.argv[2])))
