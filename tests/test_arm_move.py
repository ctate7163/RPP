"""1.1.0 (Christian, 1 Dec 2026): the stowed arm moved per station - a rigid move about its own centroid."""
import numpy as np

from rover_photogrammetry.ibr import rover_model as RM


def test_arm_move_turns_and_moves_the_arm_alone():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 0], [6, 5, 0], [5, 6, 0]], float)
    F = np.array([[0, 1, 2], [3, 4, 5]])
    P = np.array([0, 1])
    meta = {"parts": ["body", "arm"]}
    mv = [0.01, 0.0, 0.0, 0.0, 0.0, np.radians(2.0)]
    W = RM.apply_moves(V, F, P, meta, {RM.ARM_GROUP: mv})
    assert np.allclose(W[:3], V[:3])                                   # the body stays
    c = V[3:].mean(axis=0)
    assert np.allclose(W[3:].mean(axis=0), c + [0.01, 0, 0])          # the centroid moves by the translation
    d0, d1 = V[4] - V[3], W[4] - W[3]
    assert abs(np.degrees(np.arctan2(d1[1], d1[0]) - np.arctan2(d0[1], d0[0])) - 2.0) < 1e-6
    assert np.allclose(RM.apply_moves(V, F, P, meta, {RM.ARM_GROUP: [0.01, 0, 0]}), V)   # not six numbers: no move
