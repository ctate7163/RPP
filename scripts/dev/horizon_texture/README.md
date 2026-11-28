# Horizon texture study (27 Nov 2026)

Compares, from the pivot, the full 3D file's far land as it is (A: the v4 shell's own 8192-wide strip cut from the
panorama), the v4 shell's geometry on the terrain disc texture (B), and the panorama itself (C).

- `discmap.py` - the disc mapping fitted from a station's terrain npz; unwrapping the disc and the panorama.
- `s2_unwrap.py <label>` - band spectra of the disc and the panorama.
- `s3_variant.py <label>` - writes variant B to /tmp/kweb/<label>_B.glb (sky texels of the band from the panorama).
- render A and B with `scripts/dev/quality_figure/rshot.mjs` and `views.json` / `views_fade.json` (1600 x 800).
- `s4_ref.py <label>` - C: the panorama drawn with the same cameras; `s5_metric.py` - fine-detail energy on far land.
- `s6_figure.py` - the figure.
