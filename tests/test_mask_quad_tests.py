"""The quadrant tests of the mask experiment's run 2 (1.1.0; Christian, 2 Dec 2026): the arithmetic of the comparison
and the experiment's stage list."""
import csv

import numpy as np

from rpp_studies.mask_training import quad_tests as Q


def _audit(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "split", "error_pct", "interior_error_pct", "missed_pct", "false_pct", "width", "height"])
        w.writeheader()
        w.writerows(rows)


def test_an_arm_is_compared_on_the_frames_the_limit_splits(tmp_path):
    rng = np.random.default_rng(0)
    ref, arm = [], []
    for k in range(40):
        big = k < 20
        w, h = (5120, 3840) if big else (1648, 1200)
        e = 0.5 + 0.05 * rng.standard_normal()
        row = dict(name=f"f{k}", split="val", error_pct=e, interior_error_pct=0.1, missed_pct=0.2, false_pct=0.3, width=w, height=h)
        ref.append(row)
        arm.append(dict(row, error_pct=e - (0.15 if big else 0.0) + 0.002 * rng.standard_normal()))
    ref.append(dict(name="t", split="train", error_pct=9, interior_error_pct=1, missed_pct=1, false_pct=1, width=5120, height=3840))
    _audit(tmp_path / "ref.csv", ref)
    _audit(tmp_path / "arm.csv", arm)
    c = Q.compare_arms(Q.arm_rows(tmp_path / "arm.csv"), Q.arm_rows(tmp_path / "ref.csv"), 4000)
    assert c["shared_frames"] == 40 and c["groups"]["split"]["frames"] == 20 and c["groups"]["not split"]["frames"] == 20
    s, n = c["groups"]["split"]["boundary"], c["groups"]["not split"]["boundary"]
    assert abs(s["paired"]["mean"] + 0.15) < 0.01 and s["paired"]["ci"][1] < 0 and s["paired"]["better"] == 20
    assert abs(n["paired"]["mean"]) < 0.01 and n["paired"]["ci"][0] < 0 < n["paired"]["ci"][1]
    assert -45 < s["relative_pct"] < -30
    assert Q.compare_arms(Q.arm_rows(tmp_path / "arm.csv"), Q.arm_rows(tmp_path / "ref.csv"), 2000)["groups"]["split"]["frames"] == 20
    L = "\n".join(Q.summary_lines({"trained with quadrants over 4000 px": c}))
    assert "| split | 20 |" in L and "| not split | 20 |" in L and "20 / 0" in L
    assert Q.arm_rows(tmp_path / "missing.csv") == {} and Q.paired(np.array([0.1]))["frames"] == 1


def test_the_experiment_lists_the_quadrant_stages():
    import inspect

    from rpp_studies.mask_training import audit, experiment as E
    assert E.QUAD_LIMITS == (4000, 2000) and E.QUAD_EDGE_PX == 1
    assert E._kind("run_q4000") == "run" and E._kind("run_e1") == "run" and E._kind("quad_infer_base") == "quad_infer"
    assert E._kind("quad_summary") == "quad_summary" and {"quad_infer", "quad_summary"} <= set(E.STAGE_VERSIONS)
    src = inspect.getsource(E.main)
    assert '"quad_infer_e1", "quad_infer_base"' in src and "quad_summary" in src
    assert "quad_split_above" in inspect.signature(audit.audit_frames).parameters
