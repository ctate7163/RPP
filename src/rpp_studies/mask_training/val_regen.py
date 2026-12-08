"""Make a validation set's images again with today's pipeline (7 Dec 2026).

Why: validation set v1's images were made on 17-18 Nov (RPP 0.99.23). Since then the ECAM brightness went up (~8 %,
18 Nov), every camera's scale by ~1.1 with the Sun-distance term (21 Nov), and the opposition correction came and went.
v6.x trains on images made by today's pipeline (mask_run's images stage) and is scored on the old ones, while v5.2
trained on images of the old kind: the comparison may be partly an image-version test.  The masks stay as they are
(same frames, same pixel grid; a frame whose new image has another size keeps its old image).

    python -m rpp_studies.mask_training.val_regen --set D:\\masks\\validation_set_v1 --out D:\\masks\\validation_set_v1_now

Writes ``<out>\\images`` (made now; Curiosity and frames without a product: the old image) and ``<out>\\masks`` (a link
to the set's masks, so later cleaning counts; a rerun makes only the images not yet made),
and ``<out>\\val_regen.json`` (which frames were made).  Then score it like the set (compare_mask_models --data <out>).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
from pathlib import Path


def _one(job):
    from rpp_studies.mask_training.mask_run import regen_uncorrected
    pds, name, old, mask, new = job
    return name, regen_uncorrected((pds, name, old, mask, new))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pds", default=r"D:\data\m2020")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    src, out = Path(a.set), Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    # masks\ is a link to the set's own masks\ (a junction on Windows): masks cleaned later are read as they are then
    from rpp_studies.mask_training.experiment import link_folder
    link_folder(src / "masks", out / "masks")
    jobs = []
    for m in sorted((src / "masks").glob("*.png")):
        old = src / "images" / m.name
        if not old.is_file() or (out / "images" / m.name).is_file():
            continue
        jobs.append((a.pds, m.name, str(old), str(m), str(out / "images" / m.name)))
    res = {}
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, how in ex.map(_one, jobs):
            res[name] = how
    made = sum(1 for v in res.values() if v == "made")
    (out / "val_regen.json").write_text(json.dumps({"made": made, "frames": len(res), "how": res}, indent=1),
                                        encoding="utf-8")
    print(f"{made} of {len(res)} images made now; the rest kept their old image -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
