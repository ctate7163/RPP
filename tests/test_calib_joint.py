"""The Navcam joint machinery and the consensus candidate (rpp_studies.calibration.joint, rpp_studies.calibration.fit)."""


def test_sol_epochs():
    from rover_photogrammetry.calib import sol_epochs
    assert sol_epochs([91, 95, 101, 360, 371, 365]) == [(91, 101), (360, 371)]
    assert sol_epochs([652, 660, 674]) == [(652, 674)]
    assert sol_epochs([]) == []
    assert sol_epochs([1, 20, 45], gap=30) == [(1, 45)]


def test_sol_epochs_cut_at_the_pitch_knot():
    from rover_photogrammetry.calib.constrain import sol_epochs, RIG_EPOCH_BREAK_SOLS
    from rover_photogrammetry.sfm.project import NAVCAM_RIG_EPOCH_GAP_SOLS, NAVCAM_RIG_EPOCH_BREAKS_SOLS
    assert NAVCAM_RIG_EPOCH_GAP_SOLS == 50.0 and tuple(NAVCAM_RIG_EPOCH_BREAKS_SOLS) == (300.0,) == RIG_EPOCH_BREAK_SOLS
    assert sol_epochs([280, 290, 305, 310], 50) == [(280, 310)]
    assert sol_epochs([280, 290, 305, 310], 50, (300,)) == [(280, 290), (305, 310)]
    assert sol_epochs([280, 290, 300, 310], 50, (300,)) == [(280, 290), (300, 310)]          # sol 300 is after
    assert sol_epochs([178, 185, 190, 341], 50, (300,)) == [(178, 190), (341, 341)]           # Rochette
    assert sol_epochs([91, 95, 101, 361, 378], 50, (300,)) == [(91, 101), (361, 378)]         # Chal Rocks Sid
    assert sol_epochs([1359, 1360, 1408, 1412], 50, (300,)) == [(1359, 1412)]                 # South Arm: one


def test_rig_epochs_at_most_25_sols():
    from rover_photogrammetry.calib.constrain import sol_epochs, RIG_EPOCH_MAX_SPAN_SOLS
    from rover_photogrammetry.sfm.project import NAVCAM_RIG_EPOCH_MAX_SPAN_SOLS
    assert RIG_EPOCH_MAX_SPAN_SOLS == NAVCAM_RIG_EPOCH_MAX_SPAN_SOLS == 25.0
    assert sol_epochs([652, 660, 680, 693], 50, (300,), 25) == [(652, 660), (680, 693)]      # split at the middle sol
    eps = sol_epochs(list(range(20, 100)) + [361, 378], 50, (300,), 25)
    assert eps == [(20, 39), (40, 59), (60, 79), (80, 99), (361, 378)] and all(b - a <= 25 for a, b in eps)
    assert sol_epochs([652, 693], 50, (300,), None) == [(652, 693)]
