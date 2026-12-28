"""1.1.3: the station runs' fix list (station_overrides.json) and the full 3D model in OBJ form."""
import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")


def test_station_overrides_are_laid_over_the_config(tmp_path):
    from rover_photogrammetry.ibr import single_sites as S
    cfg = S.load_config()
    lab = "Sol0474"
    before = list(cfg["stations"][lab].get("ods_exclude") or [])
    assert S.apply_overrides(cfg, tmp_path) == {}                                   # no file: nothing
    (tmp_path / S.OVERRIDES_FILE).write_text(json.dumps({
        lab: {"ods_exclude+": ["NLF_X"], "mesh_args": ["--a", "1"], "note": "fix"},
        "Sol1454": {"skip": True}, "Sol9999": {"skip": True}, "_doc": "ignored"}), encoding="utf-8")
    said = []
    out = S.apply_overrides(cfg, tmp_path, said.append)
    assert out == {lab: ["mesh_args", "note", "ods_exclude+"], "Sol1454": ["skip"], "_unknown": ["Sol9999"]}
    assert cfg["stations"][lab]["ods_exclude"] == before + ["NLF_X"] and cfg["stations"][lab]["mesh_args"] == ["--a", "1"]
    assert cfg["stations"]["Sol1454"]["experimental"] is True and said and "Sol0474" in said[0]
    (tmp_path / S.OVERRIDES_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        S.apply_overrides(cfg, tmp_path)


def test_a_fix_changes_only_the_keys_of_the_steps_it_touches(tmp_path):
    from rover_photogrammetry.ibr import single_sites as S
    a = S.step_key(["ods", "--x"], "meshkey", "code")
    assert S.step_key(["ods", "--x"], "meshkey", "code") == a and S.step_key(["ods", "--x", "--exclude", "F"], "meshkey", "code") != a


def test_full_3d_model_in_obj_form(tmp_path, monkeypatch):
    from rover_photogrammetry.ibr.obj import glb_to_obj, write_beside
    from rover_photogrammetry.ibr.station_mesh import glb_bytes
    jpg = cv2.imencode(".jpg", np.full((8, 8, 3), 128, np.uint8))[1].tobytes()
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32)
    F = np.array([[0, 1, 2], [1, 3, 2]], np.uint32)
    uv = np.array([[0, 0], [1, 0], [0, 0.25], [1, 1]], np.float32)
    g = tmp_path / "Sol0001_station_scape.glb"
    g.write_bytes(glb_bytes([("terrain", V, F, uv, jpg), ("rover", V + 2, F, uv, jpg), ("shell", V + 4, F, uv, "terrain")], {"x": 1}))
    r = glb_to_obj(g)
    d = tmp_path / "Sol0001_station_scape_obj"
    assert r["parts"] == ["terrain", "rover", "shell"] and r["triangles"] == 6 and r["vertices"] == 12 and len(r["textures"]) == 2
    text = (d / "Sol0001_station_scape.obj").read_text().splitlines()
    assert "mtllib Sol0001_station_scape.mtl" in text and text.count("o rover") == 1
    assert sum(l.startswith("v ") for l in text) == 12 and sum(l.startswith("f ") for l in text) == 6
    assert "vt 0.000000 0.750000" in text                                         # v flipped: glTF's runs down
    assert "f 5/5 6/6 7/7" in text                                                # the second part's indexes go on
    mtl = (d / "Sol0001_station_scape.mtl").read_text()
    assert "map_Kd Sol0001_station_scape_0.jpg" in mtl and (d / "Sol0001_station_scape_0.jpg").read_bytes() == jpg
    monkeypatch.setenv("RPP_SCAPE_OBJ", "0")
    assert write_beside(g) is None
    monkeypatch.delenv("RPP_SCAPE_OBJ")
    assert write_beside(tmp_path / "missing.glb") is None                         # a failure never stops the station
