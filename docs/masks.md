# Rover masks

Every image RPP writes has a reconstruction mask. It keeps features on the rover from tying the stations of a
block together.

The default model, `rpp_mask_v6`, labels every pixel as one of five classes: rover hardware, arm or mast, rover
shadow, terrain, sky. Each step chooses what it keeps (`masking.keep_classes`). The alignment and the dense
reconstruction keep **terrain and rover shadow**: the shadowed ground is real terrain, and it adds tie points next
to the rover. They leave out the rover, the arm, the mast and the sky. A panorama keeps the sky. The class map of
every image is written to `masks_multiclass/`.

The models before `rpp_mask_v6` give one answer: **include** (terrain and sky) or **exclude** (rover hardware,
rover shadows and other artificial objects: the arm, drill bits, Ingenuity, the belly pan, sample tubes and debris).

The masks come from a segmentation network: a ConvNeXt-tiny backbone, a feature pyramid, a light ASPP block and a
stride-4 decoder with one logit (five for the six-class label models, below). The models are released on Hugging Face,
[`ctate7163/rpp-mask`](https://huggingface.co/ctate7163/rpp-mask). RPP downloads the default model on first use,
checks its SHA-256 against `src/rpp/data/models.json` and keeps it in the user cache.

## Models

| name | trained on | held-out IoU | status |
|---|---|---|---|
| `rpp_mask_v6` | 16 Dec 2026, five classes: 120 frames labeled by hand in five classes and the 4,505 frames of the binary v8 mask set; started from `rpp_mask_v5`; no geometry input | 0.979 (keep/mask, 797 held-out frames) | **the default** from 1.1.5. In 1.1.3 and 1.1.4 this name was an earlier file (the v6.4 run of 8 Dec 2026, one output, a geometry input), which those versions expect |
| `rpp_mask_v5` | v8 mask set with Curiosity Navcam and front Hazcam frames (4,965 training frames); a fine-tune of v3 | 0.978 | the default from 1.0 to 1.1.2; the third freeze run and paper 2's blocks use it |
| `rpp_mask_v4` | v8 mask set: 4,095 masks, sols 9–2022 (Navcam, Mastcam-Z, Hazcams, WATSON) | 0.978 | prepared 31 Oct 2026 |
| `rpp_mask_v3` | v7 mask set: 3,931 masks + brightness-varied copies | 0.979 | the default until 0.99 |
| `rpp_mask_v2`, `rpp_mask_v1` | v7 mask set | 0.977, 0.971 | kept for reproducibility |

The held-out IoUs come from different splits of different sets, so they are not a comparison. The fair one is
`validation_set_v1` (`D:\masks\validation_set_v1`, made by `rpp_studies.mask_training.validation_set`): 100 frames
of the aligned blocks that are in no training set, 90 of them cleaned by hand. On it the exclusion IoU is 0.974 for
`rpp_mask_v5` and 0.973 for `rpp_mask_v3` (+0.0017, 95 % interval -0.0063 to +0.0091: no difference overall); on the
Curiosity cameras v5 is higher (Navcam 0.983 against 0.971, front Hazcam 0.968 against 0.934).

`rpp_mask_v6` and `rpp_mask_v5` give the same keep/mask answer within the noise: on 797 held-out frames of the
binary set (Navcam and Mastcam-Z) the IoU is 0.9794 against 0.9796 (difference -0.0002, 95 % interval -0.0007 to
+0.0001). What `rpp_mask_v6` adds is the classes. To keep `rpp_mask_v5`, set `"checkpoint": "rpp_mask_v5"`. Per
camera, per class, and the caveats, are in the model card on
[Hugging Face](https://huggingface.co/ctate7163/rpp-mask).

The earlier file under the name `rpp_mask_v6` (the v6.4 run) was compared on `validation_set_v2` (269 frames: those
90 and 179 added ones whose labels are not cleaned yet). Its exclusion IoU was 0.954 against 0.951 for
`rpp_mask_v5`. The gain was all Mastcam-Z (0.874 against 0.810); on Navcam it was lower (0.972 against 0.977), as on
the Hazcams and the Curiosity cameras, and on the 90 cleaned frames alone it was lower (0.958 against 0.962).

Held-out exclusion IoU of `rpp_mask_v4` on its own split, by camera (valid pixels only):

| camera | IoU | recall | precision |
|---|---:|---:|---:|
| Navcam | 0.976 | 0.985 | 0.990 |
| Mastcam-Z | 0.945 | 0.969 | 0.974 |
| Front Hazcam | 0.967 | 0.985 | 0.981 |

Choose a model in the processing configuration:

```python
cfg = rpp.load_config({"masking": {"checkpoint": "rpp_mask_v5"}})
```

You can also run one image directly with `rpp.mask.infer_mask(rgb, "rpp_mask_v5")`. `rpp mask list` shows
the models and what is cached, and `rpp mask fetch NAME` downloads one.

## Inference

1. The image is taken in the 8-bit-equivalent range of the RPP color pipeline, letterboxed to a 1664 × 1248 canvas
   (long side ≤ 1648 px) and normalized with ImageNet statistics.
2. The sigmoid output is resized back and thresholded at the card's threshold (0.5). The included region is then
   dilated by the card's kernel (3 × 3 for v1–v4; none for v5).
3. Invalid pixels (padding, dark columns) are excluded in any case.

All of these settings come from the model card stored in the safetensors metadata (`mppp_card`). See
[Methods §5](methods.md#5-masks).

## Six-class labels (experimental, 1.1.4)

`rpp.mask.multiclass` gives one of six codes per pixel from the same network with a five-logit head: 0 no data
(measured, not learned), 1 rover hardware, 2 boom, 3 rover shadow, 4 terrain, 5 sky. A label model starts from a
binary model with its last layer split, so that P(terrain) + P(sky) is the binary model's probability; it can
therefore also serve as the binary mask.

```bash
python -m rpp.mask.multiclass predict --model best.pt IMAGE_OR_FOLDER --out OUT
```

State on 11 December 2026: trained on 120 hand-labeled frames (Navcam and Mastcam-Z only: no Hazcam, WATSON or
Curiosity frame has six-class labels yet). On the 26 held-out frames of whole held-out sequences, at epoch 8 of a run
that was stopped at epoch 9 of 16, recall / precision were: hardware 0.988 / 0.983, boom 0.972 / 0.801, rover shadow
0.942 / 0.972, terrain 0.996 / 1.000, sky 0.997 / 0.983. Ten of those frames hold a boom and five are Mastcam-Z, so
read the boom and the Mastcam-Z numbers as rough. Its keep/mask side scores 0.975 against 0.980 for the binary model
it started from (60 binary frames). That model of 11 December was not released. The released five-class model `rpp_mask_v6` (16 December; table above)
came after it and is the default.

**Geometry input (tested in 1.1.4; no released model uses it).** A label model can take each pixel's line of sight
(`rpp.mask.geometry_maps`): the unit ray in the rover frame from the product's own camera model, the angle to the
antisolar direction, where a ray below the horizon meets flat ground along and across the shadow direction, and a
lookup prior P(masked | camera, azimuth, elevation) fitted without the frame's own sequence; the camera's group
(NL, NR, ZL, ZR, FL, FR, RL, RR, WATSON) and field of view enter through a learned embedding. Every new weight starts
at zero, so a model with the input starts as the model without it. Whether it helps is not measured yet.

## Training a new model

The training images are regenerated from the PDS products by the RPP pipeline itself, so the network sees exactly
the images it will be given in production. On Windows:

```bat
D:\code\RPP\scripts\windows\train_masks.bat
```

This batch file does the following:

1. It finds the newest `D:\masks\masks_training_set_vN`.
2. It regenerates `images\` from the PDS, without selection rules and without a landing position, so every labeled
   frame is used.
3. It trains a ConvNeXt-tiny with:
   - horizontal flips;
   - a random zoom crop (up to 2×) of the large Navcam and Hazcam frames;
   - bf16 precision;
   - a train/held-out split grouped by mask.
4. It writes the paper outputs to `Claude outputs\mask_<checkpoint>\`: the mask figure, per-camera metrics,
   training curves, the card, a training-set summary and a release-candidate `.safetensors`.

Running `rpp_studies.mask_training.train_mask` with the same options does the same on any platform.

`--zoom-pairs` (mask v4.2) puts every full-resolution Navcam frame (5,120 px) into each epoch twice: whole, downsampled
to the 1,648 px input as at inference, and as an exactly 2× crop at a random place, downsampled the same way. The
model always sees the inference view and also sees rover hardware near the Mastcam-Z pixel scale. Binned Navcam and
Hazcam frames are used once; the random zoom is off. On Windows:

```bat
D:\code\RPP\scripts\windows\train_masks.bat --tag v8_v4.2 --zoom-pairs
```

## Comparing two models

```bat
python -m rpp_studies.mask_training.compare_mask_models --data D:\masks\masks_training_set_v8 --split-ckpt D:\code\RPP\checkpoints\convnext_tiny_s4_seg_20261030_v8.pt --models rpp_mask_v3 D:\code\RPP\checkpoints\convnext_tiny_s4_seg_20261030_v8.pt --seen D:\masks\masks_training_set_v7 --out "D:\code\MPPP\Claude outputs\mask_ab_v3_v4"
```

This scores both models on the held-out frames of the new model, by camera. With `--seen`, it scores them again on
the frames the older model never saw in training. That second table is the fair comparison.

## Releasing

Releasing a model takes three steps:

1. Export it to safetensors under a new registry name.
2. Add its Hugging Face URL to `models.json`.
3. Upload the file and the model card (`docs/hf_model_card.md`) with `rpp_studies.mask_training.release_mask_model`.

See [Releasing](RELEASING.md), sections 4–6.
