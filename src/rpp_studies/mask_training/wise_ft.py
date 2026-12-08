"""Weight-space blends of a start checkpoint and a fine-tuned one (WiSE-FT; 7 Dec 2026).

Why: fine-tuning v5.2 for more epochs raised the score on the 479 (frames like the training set) while the fair set
(validation set v1) did not follow - the classic drift of a long fine-tune. Blending the weights,
w = (1 - a) * start + a * tuned, usually keeps most of the new skill and most of the start's robustness, and costs no
training.  Tensors the start does not have (stride-2 layers, the geometry input) come from the tuned model as they are.

    python -m rpp_studies.mask_training.wise_ft --start <v5.2.pt> --tuned <v6.x.pt> --alphas 0.25 0.5 0.75

Writes ``<tuned stem>_wise<aa>.pt`` and its card (the tuned card with "wise_ft": {start, alpha}) beside the tuned
checkpoint; score them with compare_mask_models like any model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def blend(start: Path, tuned: Path, alpha: float) -> Path:
    import torch
    s = torch.load(str(start), map_location="cpu", weights_only=False)["model"]
    t = torch.load(str(tuned), map_location="cpu", weights_only=False)
    tw = t["model"]
    out, mixed, kept = {}, 0, 0
    for k, v in tw.items():
        if k in s and s[k].shape == v.shape and v.is_floating_point():
            out[k] = (1.0 - alpha) * s[k].to(v.dtype) + alpha * v
            mixed += 1
        else:
            out[k] = v
            kept += 1
    dst = tuned.with_name(f"{tuned.stem}_wise{int(round(alpha * 100)):02d}.pt")
    torch.save({"model": out, "val_iou": None, "epoch": t.get("epoch")}, dst)
    card = json.loads(tuned.with_suffix(".json").read_text(encoding="utf-8"))
    # 7 Dec 2026: the quadrant rule is gone - blends run on whole frames whatever the tuned card said
    card.update(name=dst.stem, val_iou=None, quad_split_above=None, wise_ft={"start": str(start), "tuned": str(tuned), "alpha": alpha,
                                                      "tensors_blended": mixed, "tensors_from_tuned": kept})
    dst.with_suffix(".json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    print(f"{dst.name}: {mixed} tensors blended, {kept} from the tuned model only")
    return dst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True)
    ap.add_argument("--tuned", required=True, nargs="+")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    a = ap.parse_args(argv)
    for t in a.tuned:
        for al in a.alphas:
            blend(Path(a.start), Path(t), al)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
