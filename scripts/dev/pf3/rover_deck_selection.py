"""The rover-deck block's selection, without processing anything: products per sol and camera, and the sols of the
site with no product in the archive.  Run by align_rover_deck_v1p13.cmd.

    python scripts/dev/pf3/rover_deck_selection.py --root D:\\rover_blocks_f3 [--out selection.json]
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))


def main(argv=None) -> int:
    from rpp import pipeline as P
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--site", default="rover_deck")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = P.load_settings(site=a.site, base=P.Settings(scapes_root=Path(a.root), include_zcam=True))
    st, s = P.resolve_site(a.site, s)
    paths, sel = P.select_products(st, s)
    paths = P.apply_exclusions(paths, s, sel)
    rep = sel.get("rover_deck") or {}
    want = sorted({int(x) for r in st.sol_ranges for x in range(int(r[0]), int(r[1]) + 1)})
    have = {int(k) for k in (rep.get("kept_by_sol") or {})}
    missing = [x for x in want if x not in have]
    print(f"\n{st.name}: {len(paths)} products for {st.work}")
    for sol, by in (rep.get("kept_by_sol") or {}).items():
        print(f"  sol {int(sol):4d}: " + ", ".join(f"{c} {n}" for c, n in by.items()))
    print(f"  looking at the deck {rep.get('looking_at_the_deck')} of {rep.get('products')}; left out for another ARM index "
          f"{rep.get('other_arm_index')}; terrain frames of sols {rep.get('terrain_sols')}: {rep.get('terrain_frames_kept')}")
    if missing:
        print(f"  NO deck frame on sols {missing}: not in the archive ({s.pds_dir}), or nothing there looks at the deck")
    if a.out:
        Path(a.out).write_text(json.dumps({"site": st.name, "work": str(st.work), "products": [p.name for p in paths], "report": rep,
                                           "sols_without_frames": missing}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
