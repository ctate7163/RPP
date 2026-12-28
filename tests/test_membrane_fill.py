"""4 Dec 2026 (Christian, the volume behind Betty's Rock): an unseen pocket behind a rock is pushed down to a membrane
from its ground rim; the rock's rim is no support of it; measured cells are not changed."""
import numpy as np

from rover_photogrammetry.ibr import station_mesh as sm

G = 0.05


def _scene(n=120):
    H = (0.02 * np.arange(n)[None, :] * G + np.zeros((n, n))).astype(np.float32)   # regolith on a gentle slope
    ok = np.ones((n, n), bool)
    synth = np.zeros((n, n), bool)
    H[40:80, 40:50] += 0.6                                   # the rock, measured, 0.6 m tall
    synth[45:75, 50:70] = True                               # the pocket behind it
    base = H.copy()
    base[40:80, 40:50] -= 0.6
    ramp = 0.6 * np.clip(1 - (np.arange(50, 70) - 50) / 20, 0, 1)
    H[45:75, 50:70] = base[45:75, 50:70] + ramp[None, :].astype(np.float32)        # the bubble: crest to ground
    return H, synth, ok, base


def test_the_pocket_behind_a_rock_goes_down_to_the_regolith():
    H, synth, ok, base = _scene()
    H2, rec = sm.membrane_fill(H, synth, ok, G)
    assert rec["lowered_pockets"] == 1 and rec["drop_m_max"] > 0.5
    assert (H2 - base)[synth].max() < 0.03                   # continuous with the ground on its three sides
    assert (H2 - base)[60, 50] < 0.03                        # ... and down at the rock's side too: nothing laid against it
    assert np.array_equal(H2[~synth], H[~synth])             # the measured cells, the rock included, as they were


def test_a_pocket_is_only_lowered():
    H, synth, ok, base = _scene()
    H[45:75, 50:70] = base[45:75, 50:70] - 0.3               # a hollow instead of a bubble: it stays
    H2, rec = sm.membrane_fill(H, synth, ok, G)
    assert rec["lowered_pockets"] == 0 and np.array_equal(H2, H)


def test_open_pockets_and_clefts_between_rocks_are_left():
    H, synth, ok, base = _scene()
    ok2 = ok.copy()
    ok2[45:75, 70:] = False                                  # open to where the sheet has nothing
    H2, rec = sm.membrane_fill(H, synth, ok2, G)
    assert rec["skipped_open"] == 1 and np.array_equal(H2, H)
    H3 = H.copy()
    H3[40:80, 70:80] += 0.6                                  # rock on the far side too, and
    H3[35:45, 40:80] += 0.6                                  # on both ends: a cleft between rocks,
    H3[75:85, 40:80] += 0.6                                  # no ground rim
    H4, rec = sm.membrane_fill(H3, synth, ok, G)
    assert rec["lowered_pockets"] == 0 and np.array_equal(H4, H3)


def test_a_channel_to_the_unseen_far_field_does_not_hide_the_pocket():
    H, synth, ok, base = _scene()
    synth[59:61, 70:] = True                                 # a crack of unseen cells from the pocket to the edge,
    synth[:, 110:] = True                                    # where the far field has no fused point either
    far = H[:, 110:].copy()
    H2, rec = sm.membrane_fill(H, synth, ok, G)
    assert rec["lowered_pockets"] == 1
    assert (H2 - base)[45:75, 50:70].max() < 0.04            # the pocket is lowered
    assert np.array_equal(H2[:, 110:], far)                  # the far field is not touched


def test_needles_of_measured_cells_in_the_pocket_go_down_with_it():
    """4 Dec 2026, evening (Sol0474, 719 needle-like triangles in the lowered pocket behind Betty's Rock): single
    measured cells of the bubble (its stray fused points) are lowered with the pocket; a measured cell a little over
    the membrane is seen ground and holds it (Sol0477's sparsely seen slope); a small rock whose top was seen stays;
    the big rock stays as it was."""
    H, synth, ok, base = _scene()
    needles = {(50, 55): 0.45, (60, 62): 0.35, (66, 58): 0.55, (58, 52): 0.5}
    for (i, j), h in needles.items():
        synth[i, j] = False                                 # measured: a stray point on the bubble's surface
        H[i, j] = base[i, j] + h
    seen = (70, 66)                                         # seen ground, 10 cm over the regolith's plane
    synth[seen] = False
    H[seen] = base[seen] + 0.10
    rock_small = (slice(52, 54), slice(64, 66))             # 11 cm across, 8 cm over the ground, its top seen
    H[rock_small] = base[rock_small] + 0.08
    synth[rock_small] = False
    H2, rec = sm.membrane_fill(H, synth, ok, G)
    assert rec["lowered_pockets"] == 1 and rec["islands_lowered"] == len(needles) and rec.get("islands_held", 0) >= 1
    for (i, j) in needles:
        assert H2[i, j] - base[i, j] < 0.06                 # down to the regolith, with the pocket
    assert H2[seen] == H[seen]                              # seen ground: as it was, and the membrane meets it
    assert abs(H2[seen[0], seen[1] - 1] - H[seen]) < 0.05
    assert np.allclose(H2[rock_small], H[rock_small])       # the small rock as it was
    assert np.array_equal(H2[40:80, 40:50], H[40:80, 40:50])  # Betty's Rock as it was
