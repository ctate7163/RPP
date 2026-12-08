"""1.1.3: the held-out Navcam law check runs each left-out block alone (two laws), not 13 laws on 12 blocks."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("loo_lawcheck", ROOT / "scripts" / "dev" / "pf3" / "loo_lawcheck.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_per_block_runs_two_laws_on_one_block_and_merges(tmp_path):
    m = _mod()
    loo, out = tmp_path / "loo", tmp_path / "out"
    blocks = {"alpha": "W/alpha", "beta": "W/beta", "gamma": "W/gamma"}
    for name in ["full"] + [f"without_{b}" for b in ("alpha", "beta")]:          # gamma has no leave-one-out law
        d = loo / name / "navcam_joint"
        d.mkdir(parents=True)
        (d / "M2020_N_rig.json").write_text("{}")
    (loo / "loo_plan.json").write_text(json.dumps({"blocks": blocks, "left_out": list(blocks), "root": "R"}))
    calls = []

    class Done:
        returncode = 0

    def run(cmd):
        calls.append(cmd)
        ob = Path(cmd[cmd.index("--out") + 1])
        b = ob.name
        laws = [c.split("=")[0] for c in cmd if c.startswith("full=") or c.startswith("without_")]
        assert laws == ["full", f"without_{b}"]
        listed = Path(cmd[cmd.index("--blocks-file") + 1]).read_text().splitlines()
        assert listed[0] == f"{b}={blocks[b]}" and len(listed) == (1 if "--one-block-ok" in cmd else 2)
        if b == "beta" or (b == "alpha" and "--one-block-ok" in cmd):             # beta fails; alpha only alone
            Done.returncode = 1
            return Done
        Done.returncode = 0
        held = {law: {"blocks": {b: {"median_px": 0.12 if law == "full" else 0.13, "rms_px": 0.25, "corner_median_px": 0.2,
                                     "observations": 100}}} for law in laws}
        dev = {law: {"cameras": [{"scape": b, "z_fx": 1.0, "z_k1": 0.5, "d_fx": 10.0}], "rigs": [{"scape": b, "z_pitch": 2.0}]}
               for law in laws}
        (ob / "law_validation.json").write_text(json.dumps({"held": held, "deviations": dev}))
        return Done
    rc = m.run_per_block(loo, out, 4000, run=run)
    assert rc == 3 and len(calls) == 4            # alpha alone, alpha with a companion, beta twice; gamma had no law
    v = json.loads((out / "law_validation.json").read_text())
    assert v["blocks_checked"] == ["alpha"] and v["blocks_failed"] == ["beta"]
    rec = m.summarize(out)
    assert [r["block"] for r in rec["rows"]] == ["alpha"]
    r = rec["rows"][0]
    assert r["heldout_median_px"] == 0.13 and r["insample_median_px"] == 0.12 and abs(r["median_ratio"] - 0.13 / 0.12) < 1e-9
    assert r["heldout_rmsz_pitch"] == 2.0 and r["insample_mean_dfx_ppm"] == 10.0
    # run again: alpha's result is there and is not run again
    calls.clear()
    m.run_per_block(loo, out, 4000, run=run)
    assert [Path(c[c.index("--out") + 1]).name for c in calls] == ["beta", "beta"]
