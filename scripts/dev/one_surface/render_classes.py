"""What the renders show, read by the multi-class mask model (12 Dec 2026, RPP 1.1.4.dev11).  Christian: "Use the multi
class mask model to understand the graphical output better."

For every frame of a station that has both its picture (photometry_jpg/<frame>_image.jpg) and the model's render from
the same camera (<frame>_render.jpg), the model labels both (hardware, boom, rover shadow, terrain, sky) and the two
label maps are compared pixel by pixel:

    terrain_lost      the frame shows terrain, the render shows nothing (black) or sky      - holes, missing surface
    sky_covered       the frame shows sky, the render shows terrain or hardware             - surfaces in the sky
    hardware_iou      the rover in the frame against the rover in the render                - the rover model's fit
    terrain_iou, sky_iou

A log for reading, not a gate: the model's own limits apply (boom is not found, rover shadow two times in three), and
a render is not a photograph (its sky is the sky model's).  Nothing is written into the station folders.

    python render_classes.py ROOT TAG [--model best.pt] [--stations Sol0052 ...] [--max-side 1280]
        -> ROOT\\_checks\\render_classes_TAG.json and ROOT\\_checks\\render_classes_TAG\\<station>_<frame>.jpg (the worst frames)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

MODEL = r"D:\code\RPP_rpi\runs\mc\all120\model\best.pt"
T, S, HW = 4, 5, 1                                               # label codes: terrain, sky, hardware


def compare(lf: np.ndarray, lr: np.ndarray) -> dict:
    """The frame's labels against the render's (codes 0-5; 0 = no data), over the frame's own data."""
    ok = lf > 0
    n = float(max(1, ok.sum()))
    ft, fs, fh = ok & (lf == T), ok & (lf == S), ok & (lf == HW)
    rt, rs, rh, r0 = lr == T, lr == S, lr == HW, lr == 0

    def iou(a, b):
        u = float((a | (b & ok)).sum())
        return round(float((a & b).sum()) / u, 4) if u else None
    return {"terrain_share": round(float(ft.sum()) / n, 4), "sky_share": round(float(fs.sum()) / n, 4),
            "hardware_share": round(float(fh.sum()) / n, 4),
            "terrain_lost": round(float((ft & (r0 | rs)).sum()) / max(1.0, float(ft.sum())), 4) if ft.any() else None,
            "terrain_lost_to_nothing": round(float((ft & r0).sum()) / max(1.0, float(ft.sum())), 4) if ft.any() else None,
            "sky_covered": round(float((fs & (rt | rh)).sum()) / max(1.0, float(fs.sum())), 4) if fs.any() else None,
            "terrain_iou": iou(ft, rt), "sky_iou": iou(fs, rs), "hardware_iou": iou(fh, rh)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("tag")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--stations", nargs="*")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--worst", type=int, default=4)
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = root / "_checks"
    out.mkdir(exist_ok=True)
    res = {"model": a.model, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "stations": {}, "note":
           "a log, not a gate; boom and rover shadow labels are not reliable (rpi all80 results, 11 Dec 2026)"}
    if not Path(a.model).is_file():
        res["not_run"] = f"no model file {a.model}"
        (out / f"render_classes_{a.tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("NOT RUN:", res["not_run"])
        return 2
    import cv2
    from rpp.mask import multiclass as mc
    model, card = mc.load(a.model, mc._device("auto"))
    pic = out / f"render_classes_{a.tag}"
    pic.mkdir(exist_ok=True)
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if a.stations and d.name not in a.stations:
            continue
        rows, errors = [], []
        for f in sorted((d / "photometry_jpg").glob("*_image.jpg")):
            stem = f.name[:-len("_image.jpg")]
            r = f.with_name(stem + "_render.jpg")
            if not r.is_file():
                continue
            try:
                fi, ri = mc._read_rgb(f), mc._read_rgb(r)
                if ri.shape[:2] != fi.shape[:2]:
                    ri = cv2.resize(ri, (fi.shape[1], fi.shape[0]), interpolation=cv2.INTER_AREA)
                k = a.max_side / float(max(fi.shape[:2]))
                if k < 1:
                    sz = (int(round(fi.shape[1] * k)), int(round(fi.shape[0] * k)))
                    fi, ri = cv2.resize(fi, sz, interpolation=cv2.INTER_AREA), cv2.resize(ri, sz, interpolation=cv2.INTER_AREA)
                lf, _ = mc.predict_labels(fi, model, card)
                lr, _ = mc.predict_labels(ri, model, card)
                row = {"frame": stem, **compare(lf, lr)}
                row["_views"] = (fi, ri, lf, lr)
                rows.append(row)
            except Exception as e:                               # noqa: BLE001 - one frame does not stop the rest
                errors.append(f"{stem}: {type(e).__name__}: {e}")

        def bad(x):
            return max(x.get("terrain_lost") or 0.0, x.get("sky_covered") or 0.0)
        for x in sorted(rows, key=bad, reverse=True)[:a.worst]:
            fi, ri, lf, lr = x["_views"]
            sheet = np.vstack([np.hstack([fi, ri]), np.hstack([mc.colorize(fi, lf), mc.colorize(ri, lr)])])
            cv2.imwrite(str(pic / f"{d.name}_{x['frame']}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            x["picture"] = f"render_classes_{a.tag}/{d.name}_{x['frame']}.jpg"
        for x in rows:
            x.pop("_views", None)

        def med(key):
            v = [x[key] for x in rows if x.get(key) is not None]
            return round(float(np.median(v)), 4) if v else None

        def worst(key):
            v = [x[key] for x in rows if x.get(key) is not None]
            return round(float(max(v)), 4) if v else None
        res["stations"][d.name] = {"frames": len(rows), "errors": errors,
                                   "terrain_lost_median": med("terrain_lost"), "terrain_lost_worst": worst("terrain_lost"),
                                   "sky_covered_median": med("sky_covered"), "sky_covered_worst": worst("sky_covered"),
                                   "hardware_iou_median": med("hardware_iou"), "terrain_iou_median": med("terrain_iou"),
                                   "sky_iou_median": med("sky_iou"), "rows": rows}
        print(d.name, json.dumps({k: v for k, v in res["stations"][d.name].items() if k != "rows"}), flush=True)
    (out / f"render_classes_{a.tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0 if res["stations"] else 2


if __name__ == "__main__":
    sys.exit(main())
