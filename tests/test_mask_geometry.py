"""1.1.3: the mask model's geometry input (versions 1 to 3), the training options that came with mask v6.2 to v6.5
(gradual unfreezing, every epoch kept, the held-out frames back in training) and the staged run script."""
import csv
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
cv2 = pytest.importorskip("cv2")

from rpp.mask import sun_input as G  # noqa: E402


def test_geometry_versions_and_names():
    assert G.SUN_DIM == 6 and len(G.GEOM_V2_NAMES) == 33 and len(G.GEOM_V3_NAMES) == 42
    assert G.GEOM_V2_NAMES[:6] == G.SUN_NAMES and G.GEOM_V3_NAMES[:33] == G.GEOM_V2_NAMES
    assert G.names_for_version(1) == G.SUN_NAMES and G.names_for_version(3) == G.GEOM_V3_NAMES
    assert G.names_for_version(4) == G.GEOM_V3_NAMES + ("has_focus", "focus_count")       # 1.1.3: the Mastcam-Z focus count
    assert G.names_for_card({"sun_input": True}) == G.SUN_NAMES                    # a v1 card names nothing
    assert G.names_for_card({"sun_input": True, "geometry_names": list(G.GEOM_V3_NAMES)}) == G.GEOM_V3_NAMES
    assert not G.names_for_card({}) and not G.names_for_card(None)


def test_flip_vector_is_an_involution_and_leaves_version_1_alone():
    rng = np.random.default_rng(0)
    v = rng.normal(size=len(G.GEOM_V3_NAMES)).tolist()
    f = G.flip_vector(v, G.GEOM_V3_NAMES)
    assert f != v and G.flip_vector(f, G.GEOM_V3_NAMES) == pytest.approx(v)
    i = G.GEOM_V3_NAMES.index
    assert f[i("sun_ry")] == -v[i("sun_ry")] and f[i("cam_py")] == -v[i("cam_py")]
    assert f[i("left_bogie")] == v[i("right_bogie")] and f[i("right_diff")] == v[i("left_diff")]
    assert f[i("sun_rx")] == v[i("sun_rx")] and f[i("rover_m2020")] == v[i("rover_m2020")]
    v1 = rng.normal(size=6).tolist()
    assert G.flip_vector(v1, G.SUN_NAMES) == v1


def test_name_row_reads_rover_camera_and_zoom_from_the_file_name():
    nav = G.name_row("NLF_0070_0673174064_027RAD_N0032208NCAM00189_0M00LLJ01")
    assert nav["rover_m2020"] == 1 and nav["cam_navcam"] == 1 and nav["has_ifov"] == 1 and nav["rover_msl"] == 0
    z110 = G.name_row("ZR0_0478_0709364394_488RAD_N0261004ZCAM07101_1100LMA01.png")
    z34 = G.name_row("ZR0_0991_0754930127_069RAD_N0470094ZCAM07114_0340LMA02")
    assert z110["cam_mastcam_z"] == 1 and z34["cam_mastcam_z"] == 1 and z110["log_ifov"] < z34["log_ifov"] < nav["log_ifov"]
    assert math.exp(z34["log_ifov"]) / math.exp(z110["log_ifov"]) == pytest.approx(110 / 34, rel=0.05)
    msl = G.name_row("NLA_408775144RAD_F0051576NCAM00346M1")
    assert msl["rover_msl"] == 1 and msl["cam_navcam"] == 1 and msl["rover_m2020"] == 0
    assert G.name_row("FLA_408594407RAD_F0051398FHAZ00304M1")["cam_front_hazcam"] == 1
    assert G.name_row("SIF_0682_0727479600_000RAD_N0322222SRLC08040_0000LMJ01")["cam_watson"] == 1
    assert not any(G.name_row("holiday_photo").values())
    row = G.row_for({"scene": {**G.empty_row(), "has_rover": 1.0}}, "scene.png")
    assert row["has_rover"] == 1.0 and set(G.NAME_NAMES) <= set(row)


def test_rover_frame_sun_from_a_label():
    """Identity rover attitude (rover x north, y east, z down), Sun at azimuth 90 (east), elevation 30: the unit
    vector to the Sun in the rover frame is (0, cos 30, -sin 30)."""
    label = {"SITE_DERIVED_GEOMETRY_PARMS": {"SOLAR_AZIMUTH": 90.0, "SOLAR_ELEVATION": 30.0},
             "GEOMETRIC_CAMERA_MODEL": {"REFERENCE_COORD_SYSTEM_NAME": "ROVER_NAV_FRAME", "MODEL_COMPONENT_1": [0.8, 0.2, -1.9],
                                        "MODEL_COMPONENT_2": [1.0, 0.0, 0.0], "MODEL_COMPONENT_3": [2560.0, 2950.0, 0.0]},
             "ROVER_COORDINATE_SYSTEM": {"ORIGIN_ROTATION_QUATERNION": [1.0, 0.0, 0.0, 0.0]},
             "IMAGE": {"LINE_SAMPLES": 5120}}
    row = G.geometry_row_from_label(label)
    assert row["has_rover"] == 1.0
    assert (row["sun_rx"], row["sun_ry"], row["sun_rz"]) == pytest.approx((0.0, math.cos(math.radians(30)), -0.5), abs=1e-6)
    assert (row["cam_rx"], row["cam_ry"], row["cam_rz"]) == pytest.approx((1.0, 0.0, 0.0))
    assert (row["cam_px"], row["cam_py"], row["cam_pz"]) == pytest.approx((0.4, 0.1, -0.95))
    assert row["has_arm"] == 0.0 and row["has_chassis"] == 0.0
    v3 = G.vector_for_card({"sun_input": True, "geometry_names": list(G.GEOM_V3_NAMES)}, label,
                           stem="NLF_0070_0673174064_027RAD_N0032208NCAM00189_0M00LLJ01")
    assert len(v3) == 42 and v3[G.GEOM_V3_NAMES.index("cam_navcam")] == 1.0
    assert G.vector_for_card({}, label) is None and len(G.vector_for_card({"sun_input": True}, label)) == 6
    assert not G.geometry_row_from_label({})["has_rover"]                        # a label with nothing: zeros, no error


def test_sample_index_survives_pickling_and_the_unfreeze_plan():
    from rpp_studies.mask_training import train as T
    k = pickle.loads(pickle.dumps(T.SampleIndex(7, True)))
    assert k == 7 and k.flipped is True and not T.SampleIndex(3).flipped
    assert set(T.unfreeze_plan("").values()) == {1}
    plan = T.unfreeze_plan("1:none,4:stages_3,7:stages_2,10:all")
    assert plan["stages_3"] == 4 and plan["stages_2"] == 7 and plan["stem"] == 10 and plan["stages_0"] == 10
    with pytest.raises(ValueError):
        T.unfreeze_plan("2:nothing_like_this")


def _dataset(root, n=8, size=64):
    rng = np.random.default_rng(0)
    for d in ("images", "masks"):
        (root / d).mkdir(parents=True)
    names = []
    for k in range(n):
        img = rng.integers(0, 255, (size, int(size * 1.3), 3), dtype=np.uint8)
        m = np.zeros(img.shape[:2], np.uint8)
        m[size // 3:, :] = 255
        name = f"NLF_{k:04d}_0673174064_027RAD_N0032208NCAM00189_0M00LLJ01.png"
        cv2.imwrite(str(root / "images" / name), img)
        cv2.imwrite(str(root / "masks" / name), m)
        names.append(name)
    return names


def _geometry_csv(path, names):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", *G.TABLE_NAMES, "error"])
        w.writeheader()
        for i, n in enumerate(names):
            w.writerow({"name": Path(n).stem, **{**G.empty_row(), "has_geometry": 1, "has_rover": 1, "sun_ry": 0.1 * i}})


def test_training_with_geometry_v3_unfreezing_every_epoch_and_the_held_out_frames_back_in(tmp_path):
    from rpp.mask.model import load_model
    from rpp_studies.mask_training import train as T
    names = _dataset(tmp_path / "ds")
    _geometry_csv(tmp_path / "geometry_v2.csv", names)
    (tmp_path / "frozen.txt").write_text("\n".join(names[:2]) + "\n", encoding="utf-8")
    (tmp_path / "exclude.txt").write_text(names[1] + "\n" + names[5] + "\n", encoding="utf-8")
    base = dict(backbone="convnext_tiny", canvas=None, input_size=64, epochs=2, batch_size=2, pretrained=False, num_workers=0,
                stride2=True, sun_geometry=str(tmp_path / "geometry_v2.csv"), geometry_version=3, save_every_epoch=True,
                unfreeze="1:none,2:all", test_list=str(tmp_path / "frozen.txt"), exclude_list=str(tmp_path / "exclude.txt"))
    held = T.train(T.scan_dataset(tmp_path / "ds"), tmp_path / "held.pt", T.TrainConfig(**base), device="cpu")
    c = json.loads(held.with_suffix(".json").read_text())
    assert c["geometry_names"] == list(G.GEOM_V3_NAMES) and c["quad_split_above"] is None
    assert c["training"]["n_train_frames"] == 5 and sorted(c["training"]["val_masks"]) == sorted(names[:2])
    assert c["training"]["checkpoint_rule"] == "best held-out IoU" and c["training"]["held_out_frames_in_training"] == 0
    assert (tmp_path / "held_ep01.pt").is_file() and (tmp_path / "held_ep02.pt").is_file()
    model, card = load_model(held, "cpu")                                      # the FiLM is sized from the card: 42
    x = torch.zeros(1, 3, 64, 96)
    with torch.no_grad():
        a = model(x, sun=torch.zeros(1, 42))
        b = model(x)                                                           # runs without the vector too
    assert a.shape == b.shape == (1, 1, 64, 96)

    back = T.train(T.scan_dataset(tmp_path / "ds"), tmp_path / "back.pt", T.TrainConfig(**base, train_on_held_out=True), device="cpu")
    c = json.loads(back.with_suffix(".json").read_text())
    # the two held-out frames train too, except the one on the exclude list; nothing is listed as held out; last epoch
    assert c["training"]["n_train_frames"] == 6 and c["training"]["held_out_frames_in_training"] == 1
    assert c["training"]["val_masks"] == [] and c["training"]["checkpoint_rule"] == "last epoch" and c["epoch"] == 2
    split = json.loads(back.with_suffix(".split.json").read_text())
    assert split["val"] == [] and names[0] in split["train"] and names[1] not in split["train"] and names[5] not in split["train"]


def test_mask_run_trains_on_the_frozen_frames_and_scores_the_named_models(tmp_path, monkeypatch):
    from rpp_studies.mask_training import mask_run as R
    ck_dir = tmp_path / "ck"
    ck_dir.mkdir()
    for n in ("v5p2.pt", "v6p1.pt", "v3.pt", "v6p4.pt"):
        (ck_dir / n).write_bytes(b"x")
    monkeypatch.setattr(R, "BASE", ck_dir / "v5p2.pt")
    monkeypatch.setattr(R, "V61", ck_dir / "v6p1.pt")
    monkeypatch.setattr(R, "V3", ck_dir / "v3.pt")
    monkeypatch.setattr(R, "FROZEN", tmp_path / "frozen.txt")
    monkeypatch.setattr(R, "EXCLUDE", tmp_path / "none.txt")
    monkeypatch.setattr(R, "NEW_CK_DIRS", (ck_dir,))
    monkeypatch.setenv("RPP_CHECKPOINTS", str(ck_dir))
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = [str(c) for c in cmd]
        (ck_dir / "convnext_tiny_s4_seg_20261209_v6p5.pt").write_bytes(b"x")
        return type("P", (), {"returncode": 0})()
    monkeypatch.setattr(R.subprocess, "run", fake_run)
    out = tmp_path / "mask_v6p5"
    rc = R.main(["--out", str(out), "--tag", "v6p5", "--dataset", str(tmp_path / "ds"), "--init-from", "imagenet", "--lr", "5e-5",
                 "--epochs", "15", "--unfreeze", "1:none,3:stages_3,5:stages_2,8:all", "--train-on-frozen",
                 "--compare", f"v6.4={ck_dir / 'v6p4.pt'}", "--only", "train"])
    assert rc == 0
    cmd = seen["cmd"]
    assert "--train-on-held-out" in cmd and cmd[cmd.index("--epochs") + 1] == "15" and "--init-from" not in cmd
    assert cmd[cmd.index("--test-list") + 1] == str(tmp_path / "frozen.txt") and cmd[cmd.index("--geometry-version") + 1] == "3"
    assert json.loads((out / "train.done.json").read_text())["train_on_frozen"] is True
    r = R.Run(R.main.__globals__["argparse"].Namespace(out=str(out), dataset=str(tmp_path / "ds"), images="regen", tag="v6p5",
                                                      train_on_frozen=True, compare=[f"v6.4={ck_dir / 'v6p4.pt'}"],
                                                      score_epochs=False, redo=[]))
    m = r.models()
    assert list(m) == ["v5.2", "v6.1", "v3", "v6.4", "v6.5 last"] and m["v6.5 last"].name.endswith("_v6p5.pt")
    assert str(R.V64).endswith("convnext_tiny_s4_seg_20261208_v6p4.pt")
