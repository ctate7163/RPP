# The rover model

RPP ships a 3D model of Perseverance for the station products: with the rover shown, `rpp mesh` adds it
to the station mesh at the rover's pose and the station's images are projected onto it like onto the terrain
(see [Station products](station-products.md)). Other users are welcome to use it for image-based rendering.

| file | what |
|---|---|
| [`perseverance_rmech.glb`](rover/perseverance_rmech.glb) | glTF binary, one mesh per part, 197,539 triangles, 3.6 MB |
| [`perseverance_rmech.npz`](https://github.com/ctate7163/RPP/raw/main/src/rpp/data/rover/perseverance_rmech.npz) | what `rpp.ibr.rover_model` loads: `vertices`, `faces`, `part`, `meta` |
| [`scripts/build_rover_model.py`](https://github.com/ctate7163/RPP/blob/main/scripts/build_rover_model.py) | builds the `.npz` from NASA's file; every number below is a named constant in it. `scripts/export_rover_glb.py` writes the `.glb` from the `.npz` |

## Source and credit

The model is derived from NASA's **"Mars Perseverance Rover, 3D Model"** (10 June 2020, file
`25042_Perseverance.glb`), <https://science.nasa.gov/resource/mars-perseverance-rover-3d-model/>.

**Credit: NASA/JPL-Caltech.** The geometry is NASA's; the changes listed here are RPP's. NASA has not reviewed or
endorsed this version. NASA's material is made available under the
NASA Images and Media Usage Guidelines (see nasa.gov); please credit
NASA/JPL-Caltech when you use the model, and say that it was modified.

## Frame and parts

Meters, in the rover mechanical frame **RMECH**: x forward, y right, z down, z = 0 at the deck top. (glTF viewers
assume y up, so the file opens lying on its side; that is the frame, not an error.) The rover navigation frame's
origin is at (0.09002, 0, −1.13338) m in it. Parts: `body`, `arm`, `arm_base`, `suspension`, `wheels`, `antenna` (the
high-gain antenna) - these go into the station mesh - and `mast` (the fixed mast tube with the two wind-sensor
booms) and `head` (the camera head: Navcams, Mastcam-Z, SuperCam), which do not: the head turns with every image, and
a panorama made from the mast cannot show the mast. Both are used for masking and for shadows.

## What was changed, and why

The aim was a model whose outline matches the rover in the Navcam images when it is drawn through each frame's label
camera model.

1. **Not simplified.** NASA's triangles are kept as they are (197,539). Versions 0.96.1 to 0.97.6 decimated every
   part (71,331 triangles in all); the arm's plate and the wheels lost their shape, so that was undone.
2. **Left out:** the parts under the belly. The camera head is in the file at NASA's pose: looking forward, level.
3. **Placed by the deck fiducials.** Seven of the fiducial discs modeled on NASA's deck (TDF1–4, LDIFF, RDIFF, AFT1)
   were fitted rigidly to their surveyed positions; they agree to 2.2 mm rms. (RPFA1, RPFA2 and AFT2 are 8–18 mm off
   in NASA's model and were not used.) Drawn through a Navcam label camera, the model then lies 2.8 px from the
   image (8.8 px with the earlier fit to a point cloud).
4. **Arm stowed.** NASA's file has the arm deployed. Its five joints (shoulder azimuth, shoulder elevation, elbow,
   wrist, turret) were turned to the stowed pose given by the joint angles in the image labels (below).
5. **Rear deck block** turned 30° about one of its ends to where the images show it.
6. **High-gain antenna** in one neutral pose (the dish to the right of its gimbal, tilted 45° forward and up).
7. **UHF antenna:** the can's wall raised 10 % to the real rim, and NASA's domed cap replaced by a flat floor 5 cm
   inside the rim (the real can is open; the 5 cm is not measured). Its width is NASA's.
8. **Dark block at the front right under the arm** moved 5 cm back and 2 cm to the right, to where the Navcam
   pair of sol 52 shows it (good to about 2 cm), and 4 mm down, from the right front Hazcam's frame of that sol.
9. **Front Hazcam lenses and housings** taken out of their own view: the Hazcams' optical centers lie inside
   NASA's camera bodies, so every Hazcam ray met the model within 5 cm. Whatever a front Hazcam would see nearer
   than 10 cm anywhere in its field of view, and everything within 6 cm of its optical center, is removed (5,186
   triangles). The real camera hood that darkens the top of a Hazcam frame is not modeled.

## Every change to NASA's model, and how to undo it

The model is made in two places. Each change has one switch or list; nothing is edited by hand in the `.npz`.

**1. The builder** (`scripts/build_rover_model.py`, writes `src/rpp/data/rover/perseverance_rmech.npz`). To change
the model, edit the constant, then rebuild from NASA's file and run the tests:

```
python scripts/build_rover_model.py D:\rover_blocks\_transfer\25042_Perseverance.glb
pytest -q tests/test_ibr.py tests/test_rover_fit.py -k rover
```

| Change | Constant | To undo |
|---|---|---|
| Arm turned to its stowed pose | `ARM_STOW_DEG` (five joint angles) | set the angles to 0 for NASA's deployed pose |
| Rear deck block turned 30 degrees | `BODY_TURNS` | empty the tuple |
| Dark block under the arm moved back 5 cm | `BODY_COMPONENT_SHIFTS` | remove its entry |
| Front Hazcam lenses and bodies cut away | `HAZCAM_VIEWS`, `HAZCAM_CLEAR_M`, `HAZCAM_BODY_M` | set `HAZCAM_CLEAR_M` and `HAZCAM_BODY_M` to 0 |
| High-gain antenna in one neutral pose | `HGA_AZ_DEG` (90), `HGA_TILT_DEG` (-45) | `HGA_AZ_DEG = HGA_MODEL_AZ_DEG`, `HGA_TILT_DEG = 0` for NASA's pose |
| Bracket between the gimbal and the dish tilts with the dish (1.0.9) | `HGA_BRACKET_TILTS`, `HGA_BRACKET_ALONG_M`, `HGA_BRACKET_RADIUS_M` | `HGA_BRACKET_TILTS = False` |
| UHF antenna can raised to its real rim, flat floor | `UHF_CAN_HEIGHT`, `UHF_CAN_RADIAL`, `UHF_CAN_FLAT_TOP` | 1.0, 1.0, `False` |
| Mast, head and belly parts kept apart or left out | `MAST_PARTS`, `HEAD`, `BELLY` | edit the node lists |

**2. At load time** (`src/rpp/ibr/rover_model.py`; no rebuild needed, the file on disk stays NASA's geometry plus
the builder's changes):

| Change | List | To undo |
|---|---|---|
| Stern cross piece 1 cm down, 2 degrees clockwise; pole at the back right 1 cm down | `PART_NUDGE` | remove the entry |
| Two deck cylinders that are not on the rover removed | `PART_REMOVE` | remove the entry |
| Refined model (pieces moved on five stations' frames) | `perseverance_rmech_refined.npz`, taken only when its "base" key matches | it is not in use (no gain shown); delete the file to be sure |
| Pieces NASA's model lacks: the front Hazcams' sunshade, the tube by the right Hazcam (1.1.1) | `PART_ADD` (kinds visor, box, cylinder, tube, frame) | remove the entry |
| Deck cables and connectors measured by stereo (1.1.1) | `PART_ADD` kind "mesh", `ADDED_KEYS`, `perseverance_added_hardware.npz` | remove the key from `ADDED_KEYS` |

**The measured deck hardware (1.1.1).** The cables and connectors circled on Sol1965's deck view are closed meshes
from the Navcam stereo of several stations' deck pairs, made by `scripts/dev/rover_model_study/added_hardware.py`:
each pair rectified by rays from its own cameras in RMECH, SGBM with a left-right check, each station put on the
model's body by ICP (1-2 mm), the points in front of the model that two stations agree on kept, thickened away from
the mast, and carved by every station's sight lines to what it sees on the model. The first build used Sol0052,
Sol0477 and Sol1965; built without Sol0477 and checked on it, 65-87 % of its points in front of the model fall on the
shapes at eight of the ten places, a third at the big harness on the left front. To rebuild from every station
(more views, more sun angles):

```
python scripts/dev/rover_model_study/added_hardware.py D:\rover_blocks_f3\single_sites --out added.npz --hold-out Sol0477
```

and copy `added.npz` over `src/rpp/data/rover/perseverance_added_hardware.npz`. `--all` writes every cluster of
measured hardware away from the moving parts, for review.

**To go back to an earlier model whole:** `git log -- src/rpp/data/rover/perseverance_rmech.npz` lists its versions;
`git checkout <commit> -- src/rpp/data/rover/perseverance_rmech.npz scripts/build_rover_model.py` restores one.

**What a change costs:** the rover's stamp (`rpp.ibr.rover_fit.model_stamp`) changes with the model, so every
station's rover part is made again at its next pass; the terrain is not.

**To find a piece:** a piece is a connected set of triangles. A box in RMECH (x forward, y right, z down, meters)
names it, as in `PART_NUDGE`; `scripts/build_rover_model.py` prints how many pieces each rule took. The 1.0.9
bracket change moved 70 triangles of the part "antenna" by up to 66 mm and nothing else (checked part by part
against the model before).

**Not modeled:** the antenna's pointing on a given sol (one neutral pose), a deployed arm, the suspension on rough
ground. The Mastcam-Z calibration target has not been checked against the images.

## Articulation from the image labels

Every PDS image label records the rover's joint angles when the image was taken.

- **Mast (pan and tilt).** Only the head turns; the mast tube and its booms are fixed to the deck. The label's
  azimuth az and elevation el **resolver** angles place a point x of the head (in the head's own frame) at

      X = P + Rot(G) Rz(az) (h + Ry(-el) x)        (rover navigation frame, meters)

  with P = (0.8012, 0.5569, 0) m where the azimuth axis meets z = 0, h = (-0.0004, 0, -1.9177) m the elevation
  axis from P (0.784 m above the deck top), G the axis' tilt (0.16 degrees) and azimuth zero, Rz and Ry
  right-handed rotations about z (down) and y. In the labels az = 180 degrees looks forward and el = 90 degrees
  is level (el = 0 looks straight down). These numbers come from the mast chain fitted to the solved camera poses
  of 32 stations: the resolver angles fit them to 9 mdeg, the encoder angles (which equal the commanded angles)
  only to 57 mdeg, so the resolvers are used. NASA's model has the head at az = 180, el = 90; at that pose its
  Navcam housings sit within 2 cm of the fitted camera centers and its mast tube 5 mm from the fitted azimuth
  axis. `rover_model.head_in_mech(az, el)` gives the head at any angles; `rover_model.head_angles_deg(R)` gives
  the angles back from a camera's rotation, which is how the shadow maps place the head for each image without
  reading the label again.
- **Arm.** The label's five arm joint angles map to the model's joint angles as
  model = sign × label + offset, with signs (+, −, −, −, −) and offsets (0, 0, −90, +90, 0) degrees
  (`rpp.ibr.rover_model.arm_model_angles_deg`). The stowed pose is the label angles
  (90.09, −16.37, −161.66, 178.18, 278.52)°; over 443 stows it repeats to 7–29 mdeg, so one stowed model serves
  every station where the arm is stowed (`arm_is_stowed`).
- **High-gain antenna.** The label azimuth and elevation of a checked frame (65°, −45°) match the model's neutral
  pose.
- **Wheels and suspension.** The labels carry four steering angles, two bogie angles and two differential angles.

**What is not done yet:** apart from the head, the shipped model is one pose. A deployed arm, the antenna's pointing on a given sol and
the suspension on rough ground are not followed at run time; where the real rover differs from the model, the images
are projected onto the wrong surface there.

## Refined on the stations' own frames (1.0.9)

**Status, 28 Nov 2026 (evening): the refined file is not used** (`rover_model.ROVER_REFINED = False`).  At the same
placement the frames land as far apart on the refined model as on NASA's (medians 1.05–1.86 mm against 1.08–1.84 mm
at the five stations; the worst tenth is worse at two), and the deck is no sharper (under 1 %).  What blurred the
rover was (1) stations whose products were made in an older alignment of their block (Sol0474: 15 mm; now made again
when the frame moved more than 2 mm or 0.01°), and (2) the average of two to four frames on the rover, which land
1–2 mm apart: on the rover each place now takes one frame, the best resolved (`ods.ROVER_ONE_FRAME_POWER`; +17 % and
+13 % sharpness at Sol0474 and Sol1308).  The placement fit below stays as a check against the fiducials.  The text
below describes the study.

A study of five stations (Sol0052, Sol0474, Sol0960, Sol1308, Sol1411; 28 Nov 2026) triangulated about 2,000 points
per station on the rover from the station's own Navcam frames (tangent-plane patches matched between frames,
intersected with the frames' aligned poses) and compared them with the model.  The vicarious fiducials (VF01–VF88,
VA01–VA63, from the deck-joint chain) and the surveyed targets tie the comparison to the deck survey.

- **The cameras agree with each other on the rover**: 0.75–1.9 full-res px median (0.3–0.8 mm at 1.3 m).
- **The placement** from the label poses was 0.3–6 mm off at the deck (Sol0474: the fiducials 5.0 mm off, 1.1 mm after
  the fit below).  It is now made per station by `rpp.ibr.rover_fit` from the aligned attitudes and positions of the
  station's primary frames (its own sol): the model moved rigidly onto the body's triangulated points with the
  fiducials weighted as much as twice the body; the fit is taken only if the fiducials do not get worse.  The label
  fit is kept as `rover_deck_label.json`; the fitted pose and the record are in `rover_deck.json` and `rover_fit.json`.
- **The model** was off by more than 6 mm, the same way at every station, in 13 % of the well-observed 3 cm cells: the
  stern and RTG mount (+10 to +19 mm), items on the rear deck (+34 mm) and on the deck (+15 mm), the stowed arm's
  turret and forearm (+15 to +24 mm), a front-deck patch (−8 mm).  `perseverance_rmech_refined.npz`
  (`scripts/dev/rover_model_study/build_refined.py`) holds the model with:
  - 9 pieces of the body moved rigidly (each kept only where the stations left out of its fit confirmed it);
  - the surfaces in 87 such cells subdivided and moved along their normals onto the points (121,683 faces added);
  - the stowed arm: three rigid groups tried against the 63 stowed-arm VFs; only the right-hand one is moved (the
    others did not improve).  A refit of the arm's five joint angles needs the links' pivots, which the shipped file
    does not carry (they are in NASA's file, `scripts/build_rover_model.py`).

  Leaving one station out at a time, the held-out station's points in the refined regions moved from 5.2–6.7 mm
  (median) off the model to 2.2–2.8 mm (body) and from 3.1–4.9 to 1.4–2.3 mm (arm).
- **The wheels** are in the model's level-ground pose; `rpp.ibr.rover_fit` moves each wheel (with the suspension
  faces at it) by a translation onto its triangulated points when that helps (`rover_deck.json` "moves",
  `rover_model.apply_moves`).  Only the wheels the mast sees well get points (mostly the middle and rear right).
  The labels' bogie and differential angles would pose the suspension properly; not done yet.

The rover-shown panoramas keep the model of before until a station is made again; the rover part of the full 3D
model is made again when the rover's stamp (`rover_fit.model_stamp`) changes.

## Use

```python
from rpp.ibr import rover_model
V, F, meta = rover_model.load()                  # vertices (m, RMECH), triangles, metadata (source, parts, frame)
V, F, meta = rover_model.load(parts=["body", "arm", "antenna"])     # some parts only
Vh, Fh = rover_model.head_in_mech(az_deg=250.0, el_deg=70.0)       # the camera head at the label's mast angles
```

or open the `.glb` in any glTF tool. To rebuild from NASA's file:
`python scripts/build_rover_model.py 25042_Perseverance.glb`.
