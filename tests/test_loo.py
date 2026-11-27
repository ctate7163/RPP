import json
from pathlib import Path


def test_leave_one_block_out_runs_and_jackknife(tmp_path, monkeypatch):
    """1.0.8: the joint once over all blocks and once without each; the candidate files' numbers compared."""
    from rpp_studies.calibration import cli, loo
    blocks = {n: tmp_path / "blocks" / n for n in ("a", "b", "c", "d")}
    monkeypatch.setattr(cli, "_navcam_blocks", lambda ns: blocks)
    f_of = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 6.0}
    calls = []

    def runner(argv):
        calls.append(argv)
        out = Path(argv[argv.index("--out") + 1])
        use = [x.split("=")[0] for x in argv[argv.index("--blocks") + 1:argv.index("--root")]]
        out.mkdir(parents=True, exist_ok=True)
        (out / "M2020_ZCAM034_focus_model.json").write_text(json.dumps(
            {"ZL": {"f0": sum(f_of[n] for n in use) / len(use), "k": [0.5, 0.25]}, "note": "x", "made_date": 7}))
        (out / "zcam_joint.json").write_text(json.dumps({"big": 1}))
        return 0
    out = tmp_path / "loo"
    args = ["--which", "zcam", "--root", str(tmp_path), "--out", str(out)]
    assert loo.main(args, runner=runner) == 0 and len(calls) == 5
    assert "--no-promote" in calls[0] and calls[0][calls[0].index("calib") + 1] == "zcam"
    rec = json.loads((out / "loo_summary.json").read_text())
    row = {r["parameter"]: r for r in rec["rows"]}["M2020_ZCAM034_focus_model.json:ZL.f0"]
    xs = [11 / 3, 10 / 3, 9 / 3, 6 / 3]                          # without a, b, c, d
    m = sum(xs) / 4
    assert abs(row["full"] - 3.0) < 1e-12 and row["max_change_without"] == "d" and abs(row["max_change"] + 1.0) < 1e-12
    assert abs(row["jackknife_sd"] - (0.75 * sum((x - m) ** 2 for x in xs)) ** 0.5) < 1e-12
    assert not any("made_date" in k or "big" in k for k in (r["parameter"] for r in rec["rows"]))
    assert "| M2020_ZCAM034_focus_model.json:ZL.f0 |" in (out / "report.md").read_text() and (out / "loo_summary.csv").is_file()
    assert loo.main(args, runner=runner) == 0 and len(calls) == 5      # what is there is not made again
