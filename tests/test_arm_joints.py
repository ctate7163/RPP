"""rover_model ARM_JOINTS: zero corrections leave the stowed arm where it is; a correction turns only the arm."""
import numpy as np
import pytest

from rover_photogrammetry.ibr import rover_model as RM


@pytest.mark.skipif(not (RM.available() and RM.arm_chain_available()), reason="no rover model or arm chain")
def test_arm_joint_moves_turn_only_the_arm():
    V, F, P, meta = RM.load_with_parts(None)
    V0 = RM.apply_moves(V, F, P, meta, {RM.ARM_JOINTS_GROUP: [0, 0, 0, 0, 0]})
    assert np.allclose(V0, V, atol=1e-9)
    V1 = RM.apply_moves(V, F, P, meta, {RM.ARM_JOINTS_GROUP: [0, 0, 0, 0, 1.0]})
    arm = np.zeros(len(V), bool)
    arm[np.unique(F[RM.arm_group(F, P, meta)])] = True
    moved = np.linalg.norm(V1 - V, axis=1) > 1e-6
    assert moved.any() and not (moved & ~arm).any()
