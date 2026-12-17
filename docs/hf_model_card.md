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
  - multi-class
---

# RPP mask models (`rpp_mask_v6`, `rpp_mask_v5`, `rpp_mask_v4`, `rpp_mask_v3`, ...)

These are the image-segmentation models of [RPP](https://github.com/ctate7163/RPP), the Rover Photogrammetry
Pipeline ([documentation](https://ctate7163.github.io/RPP/)), for Mars 2020 Perseverance images and, from
`rpp_mask_v5`, Curiosity Navcam and Hazcam images.

**`rpp_mask_v6` labels every pixel as one of five classes:**

| code | class | what it is |
|---:|---|---|
| 1 | `hardware` | the rover's body, wheels, deck and instruments |
| 2 | `boom` | the robotic arm and the remote-sensing mast |
| 3 | `rover_shadow` | the ground in the rover's own shadow |
| 4 | `terrain` | everything else on the ground |
| 5 | `sky` | the sky |
| 0 | no data | the black border of a sub-frame or padding (found from the image, never predicted) |

Because the classes are separate, each use can choose what it keeps. RPP's structure-from-motion and dense
reconstruction keep **terrain and rover shadow** (the shadowed ground is real terrain, and it adds tie points next
to the rover) and leave out the rover, the arm, the mast and the sky. A panorama keeps the sky. The models before
`rpp_mask_v6` give one answer, *include* (terrain and sky) or *exclude* (rover hardware, rover shadows and other
artificial objects); `rpp_mask_v6` still gives that answer as well, through the sum of its classes.

Formerly `ctate7163/mppp-mask`: the pipeline was called MPPP (Mars Photogrammetry Preprocessing Pipeline) until
0.98, and the models `mppp_mask_v1` .. `mppp_mask_v4`. The files under their old names
(`mppp_mask_convnext_tiny_s4_v*.safetensors`) stay in this repository; the `rpp_mask_convnext_tiny_s4_v*` files are
the same bytes, with the same SHA-256.

RPP's default is `rpp_mask_v6` from 1.1.5; select another with `"checkpoint": "rpp_mask_v5"`.

## Newest: `rpp_mask_v6` (16 Dec 2026, five classes)

| | |
|---|---|
| file | `rpp_mask_convnext_tiny_s4_v6.safetensors` ({{bytes:rpp_mask_v6}} bytes) |
| SHA-256 | `{{sha256:rpp_mask_v6}}` |
| architecture | ConvNeXt-tiny + FPN (256) + light ASPP + stride-4 decoder skip, five logits (one per class); no geometry input |
| input | the frame as RPP's color pipeline makes it, without the opposition (phase) correction, whole (no quadrants), long side 1,648 px |
| output | five logits. The class is the most probable one. The include probability of a step is the summed softmax of the classes it keeps; with terrain + sky it equals the binary models' include probability (sigmoid > 0.5 = include) |
| start | `rpp_mask_v5`: every weight copied, and its last layer split into five so that, before any training, terrain + sky together gave exactly `rpp_mask_v5`'s include answer |
| training data | 120 frames labelled by hand in five classes (94 to fit, 26 held out as whole observation sequences), and the 4,505 frames of the binary v8 mask set |
| training | 10 epochs, the best (8) kept; the backbone frozen in the first epoch; batch 6, bf16. Each batch held about 20 % hand-labelled frames. Losses: class cross-entropy on the hand labels (inverse-frequency class weights), a keep/mask loss on the binary frames, and distillation to `rpp_mask_v5`'s keep/mask probability (weight 0.5), which keeps the binary answer from drifting while the classes are learned |

**Is it as good as `rpp_mask_v5` at the binary job?** Yes, within the measurement. On the same frames, keep/mask
IoU (pooled over valid pixels):

| frames | `rpp_mask_v5` | `rpp_mask_v6` | difference (95 % interval, by sequence) |
|---|---:|---:|---|
| 797 held-out binary frames (Navcam and Mastcam-Z) | 0.9796 | 0.9794 | -0.0002 (-0.0007 to +0.0001) |
| — left Navcam (174) | 0.9824 | 0.9823 | |
| — right Navcam (229) | 0.9797 | 0.9794 | |
| — left Mastcam-Z (192) | 0.9579 | 0.9544 | |
| — right Mastcam-Z (202) | 0.9779 | 0.9793 | |
| 26 held-out hand-labelled frames | 0.9807 | 0.9801 | -0.0006 (-0.0014 to -0.0000) |

**The classes**, on the 26 held-out hand-labelled frames (pixels pooled):

| class | frames with the class | recall | precision |
|---|---:|---:|---:|
| hardware | 25 | 0.993 | 0.986 |
| boom | 10 | 0.960 | 0.958 |
| rover_shadow | 19 | 0.956 | 0.969 |
| terrain | 26 | 0.998 | 1.000 |
| sky | 18 | 1.000 | 0.991 |

By camera: Navcam (21 frames) hardware 0.993 / 0.986, boom 0.954 / 0.949, rover shadow 0.953 / 0.969, terrain
0.998 / 1.000, sky 1.000 / 0.990 (recall / precision); Mastcam-Z (5 frames) hardware 0.990 / 0.989 and terrain
0.997 / 1.000, with one frame each holding boom, rover shadow and sky.

### Geometry inputs: tried, and taken out

We expected the rover's own geometry to help: where the camera points in the rover frame says where the deck, the
arm and the mast can appear, and the Sun's direction says where the rover's shadow falls. From mask v6.2 to v6.6
(7-16 Dec 2026) the models were trained with such inputs, in two forms:

- a global vector (v6.2-v6.4): the Sun and the camera in the rover frame, the arm and suspension joint angles, the
  rover, the camera class and the zoom, through feature-wise modulation (FiLM);
- per-pixel maps (v6.5, v6.6): each pixel's ray in the rover frame, its angle from the anti-solar point, the Sun's
  elevation, whether the ray meets the ground, the rendered rover shadow, and a lookup prior of where the rover
  usually is, plus a learned camera embedding. The new weights started at zero, so step 0 was the image-only model,
  and half of the training batches had no geometry, so the model also runs without it.

They did not help:

- **Same scores with and without.** The v6.6 run, scored with and without its geometry on the same held-out
  frames: keep/mask IoU 0.9791 with and 0.9794 without; rover-shadow recall 0.963 with and 0.956 without, but boom
  recall 0.953 with and 0.960 without. These differences are within what 19 frames with shadow can tell apart.
- **The image already holds the answer.** The rover's shadow is nearly always attached to the visible rover, and
  the image model finds it there. Where the shadow was rendered from the rover model and the Sun on 104 station
  frames, the rendering was 98 % precise but found 23 % of what the labels mask, and of the 2.2 % of shadow pixels
  `rpp_mask_v5` misses it would have recovered 1.3 %, at the cost of about 5 wrongly masked pixels for every pixel
  recovered. Only frames with the Sun under 20° showed a real gap, and there are two of them.

So the released file has no geometry layers: the trained model's geometry weights were removed, and its output
was checked to be identical to the trained model run without geometry (largest logit difference 0.0). The card
records which maps were removed (`geometry_removed`).

### What changed under this name

`rpp_mask_v6` was first the v6.4 run (8 Dec 2026: one output, a 42-value geometry vector; SHA-256
`48f6bdac53c520d092b67ca4fbe9fcf5b1981186c554c53e06e241249a5e68d5`). This file replaces it; the older file stays
in the repository's history. RPP checks a downloaded model against the SHA-256 in its own registry, so RPP 1.1.3
to 1.1.5.dev24, which expect the v6.4 file under this name, refuse this one: with those versions use
`rpp_mask_v5`, or update RPP.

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

| name | file | trained | data | held-out score | notes |
|---|---|---|---|---|---|
| `rpp_mask_v6` | `rpp_mask_convnext_tiny_s4_v6.safetensors` | 16 Dec 2026, from `rpp_mask_v5`, best of 10 epochs (8) | 120 five-class hand-labelled frames and the 4,505-frame binary v8 set | keep/mask IoU 0.9794 on 797 held-out frames (v5: 0.9796) | five classes; RPP's default from 1.1.5; replaces the v6.4 file of 8 Dec 2026 |
| `rpp_mask_v5` | `rpp_mask_convnext_tiny_s4_v5.safetensors` | 18 Nov 2026, fine-tune of v5.1 (from v3), epoch 1 | v8 set with Curiosity frames, 4,965 training frames | 0.978 | RPP's default from 1.0 to 1.1.2 and in 1.1.5.dev24; 0.974 on `validation_set_v1` (v3: 0.973) |
| `rpp_mask_v4` | `rpp_mask_convnext_tiny_s4_v4.safetensors` | 30 Oct 2026, best of 20 epochs (13) | v8 set, 4,095 masks, pipeline images only, zoom crops | 0.978 | |
| `rpp_mask_v3` | `rpp_mask_convnext_tiny_s4_v3.safetensors` | 26 Sep 2026, best of 10 epochs (9) | v7 set, 3,931 masks + brightness-varied copies | 0.979 | RPP's default until 0.99 |
| `rpp_mask_v2` | `rpp_mask_convnext_tiny_s4_v2.safetensors` | 25 Sep 2026, 4 epochs | v7 set | 0.977 | |
| `rpp_mask_v1` | `rpp_mask_convnext_tiny_s4_v1.safetensors` | 24 Sep 2026, 3 epochs | v7 set | 0.971 | |

The held-out scores in this table come from different splits of different sets, so they are not a comparison;
the tables above compare models on the same frames. RPP's `rpp_studies.mask_training.compare_mask_models` scores
any models on the same frames. The default is set in RPP's `src/rpp/data/models.json`.

`rpp_mask_v1` to `rpp_mask_v5` have one output; `rpp_mask_v6` has five and needs RPP 1.1.3 or later (1.1.5 for
the choice of classes and the class maps). Each file carries its full model card (every inference setting, the
held-out scores and the training history) in its safetensors metadata under `mppp_card`;
`rpp.mask.model.load_model(path)` reads it.

## Use

With RPP, the model is downloaded from this repository on first use, checked against its SHA-256 and kept in the
user cache. `masking.keep_classes` chooses what the steps keep (RPP 1.1.5: terrain and rover shadow), and the
class map of every image is written to `masks_multiclass/` (codes 0-5):

```python
import rpp
cfg = rpp.load_config({"masking": {"checkpoint": "rpp_mask_v6", "keep_classes": ["terrain", "rover_shadow"]}})
manifest = rpp.process_images(paths, "out/", cfg, rpp.load_waypoints())
```

Direct inference:

```python
from rpp.mask import infer_mask
classes = []
mask, probability, card = infer_mask(rgb_uint8_image, "rpp_mask_v6", keep=["terrain", "rover_shadow"],
                                     classes_out=classes)
class_map = classes[0]            # H x W uint8, codes 1-5
```

Without RPP:
- `safetensors.torch.load_file(path)` gives the weights.
- `safetensors.safe_open(path, "pt").metadata()["mppp_card"]` gives the card (JSON), with the class list.

To retrain, use RPP's `rpp_studies.mask_training` (`multiclass` for the five-class model).

## Limitations

- **Few hand-labelled frames.** The five classes come from 120 frames (26 held out). Rover shadow is in 19 of the
  held-out frames and boom in 10, and only one held-out Mastcam-Z frame holds each: the class scores are good
  indications, not tight measurements.
- **Hazcams and Curiosity are not measured for `rpp_mask_v6`.** None of the hand-labelled or held-out frames is a
  Hazcam or Curiosity frame. Their keep/mask answer follows `rpp_mask_v5` through the binary training set and the
  distillation, but it has not been scored here.
- **Boom against hardware.** The arm and the mast are the hardest split; when they are confused, both stay masked.
- **Boundaries:** the labels are hand-drawn polygons, so boundaries are accurate to a few pixels, and some rover parts are drawn coarsely.
- **Mastcam-Z:** it is the hardest camera (keep/mask IoU 0.954 on left-eye held-out frames). Its narrow fields show rover parts and shadows at high magnification with little context.
- **Low Sun:** long shadows far from the rover are rare in training; with the Sun under about 20° a detached part of the rover's shadow can be taken for terrain.
- **Unfamiliar frames:** frames unlike the training set (other cameras, unusual illumination, dust on the optics) may be masked less reliably.
- **Intended use:** the masks are meant for photogrammetry and panoramas, not as precise segmentations.

## Provenance and license

Apache-2.0, as for RPP, released with the approval of Malin Space Science Systems. The training images are public
Mars 2020 and Mars Science Laboratory products from the NASA Planetary Data System (Navcam and Hazcams:
NASA/JPL-Caltech; Mastcam-Z: NASA/JPL-Caltech/ASU/MSSS; SHERLOC WATSON: NASA/JPL-Caltech). The masks (labels) and
the models are the author's own work.

## Citation

Please cite RPP as described in its
[CITATION.cff](https://github.com/ctate7163/RPP/blob/main/CITATION.cff).
