"""The RPV info page's map (figure 5's panel D, blank: ``rpp maps figures 8 --background dtm``) drawn on the
full-resolution HiRISE DTMs, as make_maps draws its figures (Christian, 9 Dec 2026: "The rpv info map image should be
rendered from the full res dtms just like the make_maps. Render that base figure for rpv and save it for use").

    python render_info_map.py --root D:\\rover_blocks_f3 [--copy "D:\\code\\RPP\\Claude outputs"]

Writes <root>\\dem\\ods_info_map\\m20_ods_traverse_map_dtm.png and .json, which every station publish then puts on
the info page (rpp.ibr.web.traverse_dtm).  The DTMs are found as m20_dem_env.bat finds them (M20_DEMS, set by the
launcher).  The .json's key is the one the running station code computes, so its publish keeps this map and does not
draw it again on the coarse terrain.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--copy", default=r"D:\code\RPP\Claude outputs")
    a = ap.parse_args(argv)
    from rpp.ibr import web
    from rpp.waypoints.table import load_waypoints
    wp = load_waypoints()
    key = web.dtm_map_key(wp, a.root)                       # as the station code that publishes computes it
    dems = [x for x in os.environ.get("M20_DEMS", "").split(os.pathsep) if x and Path(x).is_file()]
    if not dems:
        print("no HiRISE DTM in M20_DEMS (m20_dem_env.bat found none) - nothing drawn")
        return 2
    print(f"{len(dems)} HiRISE DTMs: " + ", ".join(Path(x).name for x in dems), flush=True)
    web.dtm_files = lambda root: dems                       # the drawing uses them whatever the root
    png = web.render_dtm_map(a.root, key)
    if png is None:
        print("the map was not drawn")
        return 1
    meta = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
    meta["dtm_files_drawn"] = [Path(x).name for x in dems]
    png.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"written: {png}", flush=True)
    if a.copy:
        Path(a.copy).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(png, Path(a.copy) / "rpv_info_map_dtm.png")
        print(f"copy: {Path(a.copy) / 'rpv_info_map_dtm.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
