# f4_deck_v1: the freeze-4 deck-joint code, as it runs

A byte copy of `D:\rover_blocks\_transfer\f4_deck_v1` on the PC, taken on 22 Dec 2026 (RPP 1.2.0 build list, row 0).
Until now this code was in no repository. The running freeze-4 chain keeps using its own folder in `_transfer`;
nothing here is on its path.

**Do not edit these files.** `SNAPSHOT.json` holds each file's size and SHA-256, and
`tests/test_f4_deck_snapshot.py` fails when one differs. A change to the freeze-4 deck code is made in `_transfer`
under a new name, as before, and comes here as a new snapshot.

## What is here

| Part | Files | What it does |
|---|---|---|
| Drivers | `f4_deck_v1.py`, `f4_deck_v2.py`, `f4_deck_v3.py` | deck 360 stations realigned, fiducials found, deck joint D1 and D1pp |
| | `f4_vf_v1.py`, `f4_vf_v2.py`, `f4_vf_v3.py`, `vf_cand_b.py`, `vf_select_f4b.py` | vicarious deck fiducials (VFs): candidates, survey, selection, joints D1vf and D1vf2, jackknife |
| | `t6vf_b.py`, `pointing_split_vf2.py` | the per-image pointing test (RSM pointing against camera-model quality) |
| | `f4_seed_pf3_v1.py` | checks that the seed models are pf3 final |
| | `make_joint_ba_pp.py`, `make_joint_ba_vf.py`, `make_vf_station_cand.py` | how `pkg/joint_ba_pp.py`, `pkg/joint_ba_vf.py` and `pkg/vf_station_cand.py` were made from their parents |
| Package | `pkg/` | the November deck-joint package (`joint_ba.py`, `joint_load.py`, `station.py`, the reports) and its f4 variants |
| Shim | `shim/src/mppp/` | forwards the package's `mppp.*` imports to `rpp` and `rpp_studies` |
| Settings | `settings_f4_deck.json`, `f4_deck_frames.json`, `marks_sol0031.json` | the deck stations' settings, the frame list, Christian's sol 31 marks |

The drivers find `pkg/` and `shim/` beside themselves, so the folder keeps the PC's layout.

## What runs it

| Launcher in `D:\rover_blocks\_transfer` | Driver | Code |
|---|---|---|
| `f4_deck_v3.cmd` | `f4_deck_v3.py` | RPP 1.1.5.dev26 (commit c6e18e89) in `D:\code\RPP_f4` |
| `f4_vf_v3.cmd` | `f4_vf_v3.py` | the same |
| `t6vf_v2.cmd` | `t6vf_b.py`, `pointing_split_vf2.py` | the same |

## Left on the PC

Four data files of `pkg/` are not copied (19.7 MB). `SNAPSHOT.json` records their sizes and SHA-256 under
`data_left_on_the_pc`: `vic.jsonl`, `vic_marks.json`, `vf_candidates_f4.json`, `vf_selected5.json`.

## Why the old names and spellings stay

The package imports `mppp.*` and uses British spellings in places. Both are kept so that this copy is what freeze 4
ran. `tests/test_rename.py` and `tests/test_spelling.py` leave this folder out for that reason only. When the deck
joint moves into `rpp_studies.calibration` proper (after freeze 4), it is ported, tested against these files'
results, and this folder is removed.
