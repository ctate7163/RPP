---
license: apache-2.0
library_name: pytorch
pipeline_tag: image-segmentation
tags:
  - mars
  - mars-2020
  - perseverance
  - photogrammetry
  - segmentation
  - convnext
  - safetensors
---

# RPP mask models (`rpp_mask_v6`, `rpp_mask_v5`, `rpp_mask_v4`, `rpp_mask_v3`, ...)

These are the reconstruction-mask models of [RPP](https://github.com/ctate7163/RPP), the Rover Photogrammetry
Pipeline ([documentation](https://ctate7163.github.io/RPP/)). For each pixel of a Mars 2020 Perseverance image
(and, from `rpp_mask_v5`, a Curiosity Navcam or Hazcam image), a model predicts whether that pixel should be used
for photogrammetric reconstruction:

- **Include** means terrain and sky.
- **Exclude** means rover hardware, rover shadows and other artificial objects: the robotic arm, drill bits,
  Ingenuity, the belly pan, sample tubes and debris.

The masks keep features on the rover from tying rover stations together in structure-from-motion.

Formerly `ctate7163/mppp-mask`: the pipeline was called MPPP (Mars Photogrammetry Preprocessing Pipeline) until
0.98, and the models `mppp_mask_v1` .. `mppp_mask_v4`. The files under their old names
(`mppp_mask_convnext_tiny_s4_v*.safetensors`) stay in this repository; the `rpp_mask_convnext_tiny_s4_v*` files are
the same bytes, with the same SHA-256. `rpp_mask_v5` was released after the rename and has no old name.

RPP's default since 1.1.3 is `rpp_mask_v6` (`rpp_mask_v5` from 1.0; see *Versions*); select another with
`"checkpoint": "rpp_mask_v5"`.

## Newest: `rpp_mask_v6` (8 Dec 2026, with a geometry input)

| | |
|---|---|
| file | `rpp_mask_convnext_tiny_s4_v6.safetensors` ({{bytes:rpp_mask_v6}} bytes) |
| SHA-256 | `{{sha256:rpp_mask_v6}}` |
| architecture | ConvNeXt-tiny + FPN (256) + light ASPP + stride-4 and stride-2 decoder skips, one logit (31.3 M parameters); a 42-value geometry vector modulates the features (FiLM) |
| input | the frame as RPP's color pipeline makes it, without the opposition (phase) correction, whole (no quadrants), long side 1,648 px; and the geometry vector, which may be left out |
| geometry vector | from the product's label and file name (`rpp.mask.sun_input`, version 3): the Sun in the camera frame and its elevation and phase; the Sun, the camera boresight and the camera position in the rover frame and the field of view; the five arm joint angles; the bogie and differential angles; the rover (Mars 2020 or Curiosity), the camera class and the angular pixel size (the zoom). Entries a label lacks are 0 with a flag |
| output | as `rpp_mask_v5`: sigmoid > 0.5 = include, no dilation of the include region |
| training data | the v8 mask set with Curiosity frames, images made again by the December 2026 pipeline: 4,948 training frames and the 479 held-out frames of RPP's frozen test list |
| training | from the ImageNet-22k ConvNeXt-tiny (not from an earlier mask model); AdamW, lr 5e-5 (cosine, 5 % warm-up), weight decay 5e-3, batch 4 x 2 accumulation, bf16; the backbone unfrozen in steps (decoder and head only for epochs 1-3, stage 3 from 4, stage 2 from 7, everything from 10); BCE + Tversky with a 1 px band at the label edges left out; the geometry vector left out of 15 % of the samples; best of 20 epochs (16) |
| augmentation | horizontal flips (the geometry vector flipped with the frame); a random zoom crop (1-2x) in half of the Navcam and Hazcam samples; a mild photometric change in half of the samples; gray in 10 % |
| held-out IoU | 0.975 (include class, mean per batch, the frozen test list) |

**Validation on frames no model trained on.** `validation_set_v2`: the 90 hand-cleaned frames of
`validation_set_v1` and 179 more frames of RPP's aligned blocks that are in no training set. Exclusion class, valid
pixels only, whole frames:

| camera | frames | `rpp_mask_v5` IoU | `rpp_mask_v6` IoU | `rpp_mask_v6` recall | `rpp_mask_v6` precision |
|---|---:|---:|---:|---:|---:|
| Navcam | 94 | 0.977 | 0.972 | 0.985 | 0.986 |
| Mastcam-Z | 82 | 0.810 | 0.874 | 0.886 | 0.984 |
| Front Hazcam | 45 | 0.966 | 0.960 | 0.975 | 0.985 |
| Rear Hazcam | 28 | 0.967 | 0.964 | 0.978 | 0.986 |
| Curiosity Navcam | 14 | 0.981 | 0.975 | 0.984 | 0.991 |
| Curiosity front Hazcam | 6 | 0.965 | 0.959 | 0.976 | 0.982 |
| all | 269 | 0.951 | 0.954 | 0.968 | 0.986 |
| the 90 hand-cleaned frames | 90 | 0.962 | 0.958 | | |
| the 179 added frames | 179 | 0.946 | 0.953 | | |

Read these numbers with care:

- **The gain is Mastcam-Z.** Over all pixels `rpp_mask_v6` is 0.004 higher than `rpp_mask_v5`, and all of that comes
  from Mastcam-Z frames. On every other camera it is 0.003 to 0.006 lower, and frame by frame it is lower on 213 of
  265 frames (mean difference of the per-frame IoU -0.013, 95 % interval -0.026 to -0.001).
- **The labels of the 179 added frames are not cleaned yet.** They started as the guess of earlier models. On the 90
  hand-cleaned frames alone `rpp_mask_v6` is lower (0.958 against 0.962).
- **A few frames carry the result.** Ten frames hold 47 % of `rpp_mask_v6`'s wrong pixels, most of them Mastcam-Z
  110 mm frames that show rover hardware at close range; without its three worst frames the Mastcam-Z IoU is 0.908.
- **The geometry input adds little by itself.** Run without the vector, the same model scores 0.955 on these frames
  (recall 0.973, precision 0.981): the vector trades some recall for precision. In this scoring 179 of the 269 frames
  had only the file-name entries of the vector.
- On the 479 held-out frames of the frozen test list `rpp_mask_v6` scores 0.970 and `rpp_mask_v5` 0.974, but
  `rpp_mask_v5`'s line of models trained on about 360 of those frames.
- It is one training run.

## `rpp_mask_v5` (18 Nov 2026, with Curiosity frames)

| | |
|---|---|
| file | `rpp_mask_convnext_tiny_s4_v5.safetensors` ({{bytes:rpp_mask_v5}} bytes) |
| SHA-256 | `{{sha256:rpp_mask_v5}}` |
| architecture | as `rpp_mask_v4`: ConvNeXt-tiny + FPN (256) + light ASPP + stride-4 decoder skip, one logit (31.2 M parameters) |
| input, output | as `rpp_mask_v4`; sigmoid > 0.5 = include, no dilation of the include region |
| training data | the v8 mask set as of 18 Nov 2026, with Curiosity (MSL) Navcam and front Hazcam frames added: 4,965 training frames (198 of them Curiosity) and 479 held-out frames (RPP's frozen test list) |
| training | fine-tuned from the v5.1 run, itself fine-tuned from `rpp_mask_v3`; AdamW, lr 1e-5 (cosine, 5 % warm-up), weight decay 5e-3, batch 4, gradient clip 1.0, bf16; BCE + Tversky (α 0.3, β 0.7) with a 2 px band at the label edges left out of the loss; the checkpoint is from the first epoch (its card records one epoch) |
| augmentation | horizontal flips; a random zoom crop (1–2×) in half of the Navcam and Hazcam samples; a mild photometric change in half of the samples; gray in 10 % |
| held-out IoU | 0.978 (include class, mean per batch, the frozen test list) |

**Validation on frames no model trained on.** `validation_set_v1`: 100 frames of RPP's aligned blocks that are in
no training set (and, for the Mars 2020 cameras, no stereo partner or sequence of a training frame either),
stratified by camera; 90 were cleaned by hand and scored. Exclusion class, valid pixels only:

| camera | frames | `rpp_mask_v3` IoU | `rpp_mask_v5` IoU | `rpp_mask_v5` recall | `rpp_mask_v5` precision |
|---|---:|---:|---:|---:|---:|
| Navcam | 25 | 0.972 | 0.976 | 0.984 | 0.992 |
| Mastcam-Z | 29 | 0.961 | 0.962 | 0.984 | 0.977 |
| Front Hazcam | 10 | 0.978 | 0.972 | 0.980 | 0.991 |
| Rear Hazcam | 6 | 0.987 | 0.987 | 0.995 | 0.992 |
| Curiosity Navcam | 14 | 0.971 | 0.983 | 0.989 | 0.993 |
| Curiosity front Hazcam | 6 | 0.934 | 0.968 | 0.978 | 0.990 |
| all | 90 | 0.973 | 0.974 | 0.983 | 0.991 |

Over all 90 frames `rpp_mask_v5` is 0.0017 higher than `rpp_mask_v3` (95 % interval -0.0063 to +0.0091, paired by
frame): no difference overall. What it adds is the Curiosity cameras, which `rpp_mask_v3` never saw (Navcam 0.983
against 0.971, front Hazcam 0.968 against 0.934); on the Mars 2020 front Hazcam it is a little lower (0.972 against
0.978). Read the numbers with three cautions:

- The hand-cleaned masks started from the mean of three other models (v3 and two unreleased runs), so any lean of
  the labels favors those, not v5.
- It is one training run. An earlier run of the recipe without the Curiosity frames scored 0.977 (its checkpoint was
  not kept), and runs kept at the end of a full schedule 0.965 to 0.971: run-to-run spread is larger than the
  difference from v3.
- Some Curiosity validation frames may share sequences with Curiosity training frames; for those cameras the
  independence is weaker than for the Mars 2020 cameras.

## Versions

| name | file | trained | data | held-out IoU | notes |
|---|---|---|---|---|---|
| `rpp_mask_v6` | `rpp_mask_convnext_tiny_s4_v6.safetensors` | 8 Dec 2026, from ImageNet with gradual unfreezing, best of 20 epochs (16) | v8 set with Curiosity frames, 4,948 training frames, December 2026 pipeline images | 0.975 | newest, RPP's default from 1.1.3; a stride-2 decoder skip and a geometry input; 0.954 on `validation_set_v2` (v5: 0.951) |
| `rpp_mask_v5` | `rpp_mask_convnext_tiny_s4_v5.safetensors` | 18 Nov 2026, fine-tune of v5.1 (from v3), epoch 1 | v8 set with Curiosity frames, 4,965 training frames | 0.978 | RPP's default from 1.0 to 1.1.2; 0.974 on `validation_set_v1` (v3: 0.973); a little higher than v6 on Navcam, the Hazcams and Curiosity frames |
| `rpp_mask_v4` | `rpp_mask_convnext_tiny_s4_v4.safetensors` | 30 Oct 2026, best of 20 epochs (13) | v8 set, 4,095 masks, pipeline images only, zoom crops | 0.978 | |
| `rpp_mask_v3` | `rpp_mask_convnext_tiny_s4_v3.safetensors` | 26 Sep 2026, best of 10 epochs (9) | v7 set, 3,931 masks + brightness-varied copies | 0.979 | RPP's default until 0.99 |
| `rpp_mask_v2` | `rpp_mask_convnext_tiny_s4_v2.safetensors` | 25 Sep 2026, 4 epochs | v7 set | 0.977 | |
| `rpp_mask_v1` | `rpp_mask_convnext_tiny_s4_v1.safetensors` | 24 Sep 2026, 3 epochs | v7 set | 0.971 | |

The held-out IoUs in this table come from different splits of different sets, so they are not a comparison:
`validation_set_v1` and `validation_set_v2` above are the sets on which the models are compared fairly. RPP's
`rpp_studies.mask_training.compare_mask_models` scores any models on the same frames. The default is set in RPP's
`src/rpp/data/models.json`; select a model with `"checkpoint": "rpp_mask_v5"`.

`rpp_mask_v1` to `rpp_mask_v5` have the same architecture and input; `rpp_mask_v6` adds the stride-2 skip and the geometry
vector and needs RPP 1.1.3 or later. Each file carries its full model card (every inference setting
and the training history) in its safetensors metadata under `mppp_card`; `rpp.mask.model.load_model(path)` reads it.

## Use

With RPP, the model is downloaded from this repository on first use, checked against its SHA-256 and kept in the
user cache:

```python
import rpp
cfg = rpp.load_config({"masking": {"infer_mask": True, "checkpoint": "rpp_mask_v6"}})
manifest = rpp.process_images(paths, "out/", cfg, rpp.load_waypoints())
```

Direct inference:

```python
from rpp.mask import infer_mask
mask, probability, card = infer_mask(rgb_uint8_image, "rpp_mask_v6")                 # without the geometry vector

from rpp.labels import read_pds
from rpp.mask.sun_input import vector_for_card
label, _ = read_pds(product_file, load_image=False)
vector = vector_for_card(card, label, stem=product_file.stem)                        # the 42 values, from the label
mask, probability, card = infer_mask(rgb_uint8_image, "rpp_mask_v6", sun=vector)
```

The pipeline (`rpp.process_images`) builds the vector from each product's label by itself.

Without RPP:
- `safetensors.torch.load_file(path)` gives the weights.
- `safetensors.safe_open(path, "pt").metadata()["mppp_card"]` gives the card (JSON).

To retrain on a newer mask set, use RPP's `rpp_studies.mask_training.train_mask`, or `scripts/windows/train_masks.bat` on Windows.

## Limitations

- **Boundaries:** the labels are hand-drawn polygons, so boundaries are accurate to a few pixels, and some rover parts are drawn coarsely.
- **Mastcam-Z:** it is the hardest camera (exclusion IoU 0.874 for v6 and 0.810 for v5 on `validation_set_v2`). Its narrow fields show rover parts and shadows at high magnification with little context, and those are where most of the errors are: a 110 mm frame filled with hardware can be kept almost whole.
- **Hazcams and WATSON:** they have few held-out frames (2–15), so their scores are uncertain.
- **Curiosity:** only `rpp_mask_v5` and `rpp_mask_v6` have seen Curiosity frames, and only Navcam and front Hazcam ones; `rpp_mask_v5` scores a little higher on them. Mastcam and the rear Hazcams of Curiosity are untested.
- **Geometry input:** `rpp_mask_v6` was trained with vectors from Mars 2020 and Curiosity labels. A frame of another rover, or a label without the rover frame, gets zeros with its flags off, which the model has seen in training.
- **Unfamiliar frames:** frames unlike the training set (other cameras, unusual illumination, dust on the optics) may be masked less reliably.
- **Intended use:** the masks are meant to remove rover features from photogrammetry, not to serve as precise segmentations.

## Provenance and license

Apache-2.0, as for RPP, released with the approval of Malin Space Science Systems. The training images are public
Mars 2020 and Mars Science Laboratory products from the NASA Planetary Data System (Navcam and Hazcams:
NASA/JPL-Caltech; Mastcam-Z: NASA/JPL-Caltech/ASU/MSSS; SHERLOC WATSON: NASA/JPL-Caltech). The masks (labels) and
the models are the author's own work.

## Citation

Please cite RPP as described in its
[CITATION.cff](https://github.com/ctate7163/RPP/blob/main/CITATION.cff).
