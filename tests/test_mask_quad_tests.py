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


def test_the_worst_labels_need_both_a_defect_and_a_disagreement(tmp_path):
    with open(tmp_path / "q.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "defect", "stair_frac"]); w.writeheader()
        for k in range(20):
            w.writerow(dict(name=f"NLF_0100_{k:010d}_000RAD_N0010000NCAM0{k % 3:04d}_0A.png", defect=k / 20, stair_frac=0.1))
        w.writerow(dict(name="sky.png", defect=0.99, stair_frac="nan"))
    with open(tmp_path / "a.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "split", "error_pct", "confident_error_pct"]); w.writeheader()
        for k in range(20):
            w.writerow(dict(name=f"NLF_0100_{k:010d}_000RAD_N0010000NCAM0{k % 3:04d}_0A.png", split="train", error_pct=k, confident_error_pct=k))
        w.writerow(dict(name="sky.png", split="train", error_pct=50, confident_error_pct=50))
    rows = Q.worst_labels(tmp_path / "q.csv", tmp_path / "a.csv", n=4)
    assert [r["name"][9:19] for r in rows] == ["0000000019", "0000000018", "0000000017", "0000000016"]   # two each of sequences 1 and 0
    assert all(r["name"] != "sky" for r in rows) and len(Q.worst_labels(tmp_path / "q.csv", tmp_path / "a.csv", n=50)) == 6


def test_the_decoder_report_reads():
    c = {"limit": 4000, "groups": {"split": {"frames": 180, "boundary": {"reference": 0.40, "arm": 0.34, "relative_pct": -15.0,
                                                                         "paired": {"mean": -0.06, "ci": [-0.07, -0.05], "better": 150, "worse": 30}},
                                             "interior": {"reference": 0.05, "arm": 0.05}}, "not split": {"frames": 2}}}
    t = {"stride 4 (1 px model)": {"navcam_s": 0.50, "zcam_s": 0.20}, "stride 2": {"navcam_s": 0.58, "zcam_s": 0.23},
         "ratio": {"navcam": 1.16, "zcam": 1.15}}
    L = "\n".join(Q.decoder_lines(c, t))
    assert "0.400 -> 0.340 | -15 %" in L and "+16 % on Navcam frames" in L and "150 / 30" in L


def test_the_stride_2_model_starts_as_its_stride_4_checkpoint(tmp_path):
    import pytest
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from rpp.mask.model import ConvNeXtSeg
    from rpp_studies.mask_training.train import STRIDE2_PREFIXES, TrainConfig, init_from_checkpoint
    torch.manual_seed(0)
    base = ConvNeXtSeg("convnext_tiny", pretrained=False, stride4=True).eval()
    torch.save({"model": base.state_dict()}, tmp_path / "b.pt")
    s2 = ConvNeXtSeg("convnext_tiny", pretrained=False, stride4=True, stride2=True)
    init_from_checkpoint(s2, tmp_path / "b.pt")
    s2.eval()
    x = torch.randn(1, 3, 192, 256)
    with torch.no_grad():
        a, b = base(x), s2(x)
    assert a.shape == b.shape == (1, 1, 192, 256) and float((a - b).abs().max()) < 0.05      # (two 2x upsamplings against one 4x)
    new = [n for n, _ in s2.named_parameters() if n.startswith(STRIDE2_PREFIXES)]
    assert new and float(s2.refine2[-1].weight.abs().sum()) == 0.0
    assert TrainConfig().stride2 is False and TrainConfig().stride2_lr_mult == 50.0


def test_a_stride_2_fine_tune_trains_and_reloads(tmp_path):
    import json
    import sys
    from pathlib import Path

    import pytest
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    sys.path.insert(0, str(Path(__file__).parent))
    from test_mask_train import _make_dataset
    from rpp.mask.model import load_model
    from rpp_studies.mask_training.train import TrainConfig, scan_dataset, train
    _make_dataset(tmp_path / "ds", n_scenes=6)
    kw = dict(backbone="convnext_tiny", canvas=None, input_size=64, epochs=1, batch_size=4, print_every=1, val_preview_every=1,
              n_val_preview=2, pretrained=False, val_ratio=0.34)
    base = train(scan_dataset(tmp_path / "ds"), tmp_path / "b.pt", TrainConfig(**kw), device="cpu")
    out = train(scan_dataset(tmp_path / "ds"), tmp_path / "s2.pt", TrainConfig(init_from=str(base), stride2=True, lr=1e-5, **kw), device="cpu")
    card = json.loads(out.with_suffix(".json").read_text())
    assert card["stride2"] is True and json.loads(base.with_suffix(".json").read_text())["stride2"] is False
    model, _ = load_model(out, "cpu")
    assert model.stride2 and float(model.refine2[-1].weight.detach().abs().sum()) > 0       # the new layers moved (their own rate)


def test_the_sun_vector_and_its_table(tmp_path):
    import math
    from rpp.mask import sun_input as S
    v = S.sun_vector([0.3, 0.2, -0.933], 18.5, 21.0)
    assert len(v) == S.SUN_DIM == 6 and v[0] == 1.0 and v[3] == 0.3
    assert v == S.sun_vector([-0.3, 0.2, -0.933], 18.5, 21.0)                       # a left-right flip changes nothing
    assert v[4] == math.sin(math.radians(18.5)) and v[5] == math.cos(math.radians(21.0))
    assert S.sun_vector(None, 10, 10) == S.NO_SUN and S.sun_vector([0, 0, float("nan")], 1, 1) == S.NO_SUN
    assert S.sun_vector_from_label({}) == S.NO_SUN
    (tmp_path / "g.csv").write_text("name,phase_deg,sun_elevation_deg,sun_cam_x,sun_cam_y,sun_cam_z,error\n"
                                    "a.png,21,18.5,0.3,0.2,-0.933,\nb,,,,,,ValueError\n")
    t = S.sun_table(tmp_path / "g.csv")
    assert list(t) == ["a"] and t["a"] == v


def test_the_sun_input_model_starts_as_its_checkpoint_and_trains(tmp_path):
    import json
    import sys
    from pathlib import Path

    import pytest
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    sys.path.insert(0, str(Path(__file__).parent))
    from test_mask_train import _make_dataset
    from rpp.mask.infer import predict_probability
    from rpp.mask.model import ConvNeXtSeg, load_model
    from rpp_studies.mask_training.train import TrainConfig, init_from_checkpoint, scan_dataset, train
    torch.manual_seed(0)
    base = ConvNeXtSeg("convnext_tiny", pretrained=False, stride4=True).eval()
    torch.save({"model": base.state_dict()}, tmp_path / "b0.pt")
    m = ConvNeXtSeg("convnext_tiny", pretrained=False, stride4=True, sun_input=True)
    init_from_checkpoint(m, tmp_path / "b0.pt")
    m.eval()
    x, sun = torch.randn(2, 3, 96, 128), torch.tensor([[1, .2, -.9, .3, .3, .9], [0, 0, 0, 0, 0, 0]], dtype=torch.float32)
    with torch.no_grad():
        assert torch.equal(base(x), m(x)) and torch.equal(base(x), m(x, sun))       # zero-initialized: the checkpoint's masks
    ds = tmp_path / "ds"
    _make_dataset(ds, n_scenes=6)
    stems = sorted(p.stem for p in (ds / "masks").glob("*.png"))
    (tmp_path / "geometry.csv").write_text("name,phase_deg,sun_elevation_deg,sun_cam_x,sun_cam_y,sun_cam_z\n"
                                           + "".join(f"{s},{10 + 9 * i},20,0.1,0.2,-0.97\n" for i, s in enumerate(stems[:-1])))
    kw = dict(backbone="convnext_tiny", canvas=None, input_size=64, epochs=1, batch_size=4, print_every=1, val_preview_every=1,
              n_val_preview=2, pretrained=False, val_ratio=0.34)
    b = train(scan_dataset(ds), tmp_path / "b.pt", TrainConfig(**kw), device="cpu")
    out = train(scan_dataset(ds), tmp_path / "sun.pt", TrainConfig(init_from=str(b), sun_geometry=str(tmp_path / "geometry.csv"), lr=1e-5, **kw), device="cpu")
    card = json.loads(out.with_suffix(".json").read_text())
    assert card["sun_input"] is True and card["stride2"] is False
    model, c2 = load_model(out, "cpu")
    assert model.sun_input and float(model.film[-1].weight.detach().abs().sum()) > 0
    img = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    p0, p1 = predict_probability(model, c2, img), predict_probability(model, c2, img, sun=[1, .2, -.9, .3, .3, .9])
    assert p0.shape == p1.shape == (64, 64) and np.isfinite(p1).all()


def test_the_sun_report_groups_frames_by_phase():
    rng = np.random.default_rng(1)
    names = [f"f{k}.png" for k in range(60)]
    phase = {f"f{k}": float(k * 2) for k in range(54)}                                # the last six: no geometry
    ref = {n: dict(error=0.5, interior=0.10, boundary=0.4, missed=0.2, false=0.3, long=5120.0) for n in names}
    arm = {n: dict(ref[n], interior=0.10 - (0.05 if phase.get(n[:-4], 0) >= 60 else 0.0) + 0.001 * rng.standard_normal()) for n in names}
    res = Q.compare_groups(arm, ref, phase)
    g = res["groups"]
    assert [v["frames"] for v in g.values()] == [60, 15, 15, 24, 6]
    big = g["phase over 60 deg (a shadow here is not the rover's)"]["interior"]["paired"]
    assert big["ci"][1] < 0 and abs(big["mean"] + 0.05) < 0.005
    assert abs(g["no geometry in the label"]["interior"]["paired"]["mean"]) < 0.005
    L = "\n".join(Q.sun_lines(res))
    assert "| all held-out frames | 60 |" in L and "| no geometry in the label | 6 |" in L
