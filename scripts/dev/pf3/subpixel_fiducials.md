# Sub-pixel fiducial refinement test (z106/z107, 7 Dec 2026)

38 Navcam deck frames (19 stereo pairs, sols 123-2009, 5+ of the seven fiducials, mostly half-scale), 218 detections.
Score: the 6-parameter resection residual per fiducial with the RPP camera, scaled by sqrt(2n/(2n-6)), median over
images (the floor of Paper 2 Table A).  `fiducials.refine_point_symmetry` = least-squares point symmetry
(I(c+p) - I(c-p) - 2 g.p over a tapered disk, cubic spline, LM).

| Detections | Median floor | Better than stored |
|---|---|---|
| stored (pf3 T6: point symmetry + cornerSubPix) | 0.74 px (251 urad) | - |
| detector run again | 0.76 px | - |
| LSQ from the stored centres, R = 14 full px | 0.60 px (203 urad) | 70 % (77 %, p = 0.011, without 3 images holding a > 3 px bad detection) |
| LSQ R = 20 / 28 / 40 | 0.61 / 0.63 / 0.80 px | 58 / 55 / 42 % |
| `detect_target(refine="lsq")` (gated: move <= 1 px, sd <= 0.25 px) | 0.63 px (213 urad) without the 3 | 69 %, p = 0.04 |

Radius 10-14 px and the taper hardly matter; wider windows take in deck texture that is not symmetric and get worse.
In quadrature the refinement removes about 0.4 px of detection noise; what is left (~0.6 px, ~200 urad) is mostly the
target survey (0.15-0.30 mm, 100-200 urad at 1.5 m) and AFT1's bias: the self-survey is the next step down.
