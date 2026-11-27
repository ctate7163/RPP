# Sky model, first training (26 Nov 2026)

Development scripts, not part of the pipeline. They ran in a cloud workspace on the six painted strips
(`D:\rover_blocks\_transfer\sky_labels\painted`, strokes by Christian Tate) and each station's 1.0.6 products
(`<label>_ods_left_16.png`, `<label>_ods_centre_depth.npz`, `<label>_ods_sky_weight.png`, `provenance.png`).
Paths inside the scripts are that workspace's.

- `feats.py`  39 per-pixel features on the strip (el +30 .. -8 deg, 4096 x 432): color against the station's sure sky
  at three scales, texture, the measured surface and its top in the column, the render's sky weight, imaged or filled.
- `prep.py`   features + labels of a station -> `<label>.npz`.
- `base.py`   what the current clean-sky rule (`rpp.ibr.sky.station_sky`) cleans on the strip.
- `cv2x.py`   leave-one-station-out cross-validation, gradient-boosted trees (scikit-learn).
- `show.py`   pictures of the held-out predictions.

Result (share of painted sky cleaned / share of painted land kept, station held out of training):
rule 0.43 / 1.00; model 0.83 / 0.89; rule + model + column rule 0.88 / 0.91.  Land is lost at Sol0784 (thin far
land at the horizon) and Sol1601 (a hazy hill).  Not in the pipeline: more painted strips are needed first.
