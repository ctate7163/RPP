"""1.2.1: the workflows parse, the macOS check stands alone, and only a job that never got a machine is run again."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
W = Path(__file__).resolve().parents[1] / ".github" / "workflows"
pytestmark = pytest.mark.skipif(not W.is_dir(), reason="no workflows beside the tests (an installed copy)")


def _load(name):
    return yaml.safe_load((W / name).read_text(encoding="utf-8"))


def test_macos_is_not_part_of_the_test_run():
    assert "macos-" not in re.sub(r"#.*", "", (W / "tests.yml").read_text(encoding="utf-8")).replace("wheel-macos", "")
    j = _load("wheel-macos.yml")["jobs"]["macos"]
    assert j["uses"] == "./.github/workflows/wheel.yml" and "macos-latest" in j["with"]["os"]
    assert _load("wheel.yml")[True]["workflow_call"]["inputs"]["os"]["required"] is True       # yaml reads "on" as True


def test_the_rerun_watches_workflows_that_exist():
    names = {_load(p.name)["name"] for p in W.glob("*.yml")}
    r = _load("rerun-unstarted.yml")
    assert set(r[True]["workflow_run"]["workflows"]) <= names
    assert r["jobs"]["rerun"]["permissions"] == {"actions": "write"} and "run_attempt < 4" in r["jobs"]["rerun"]["if"]


@pytest.mark.skipif(os.name == "nt" or not (shutil.which("jq") and shutil.which("bash")),
                    reason="the step runs on GitHub's Linux machines; it needs jq and bash (Windows may start the bash of WSL)")
@pytest.mark.parametrize("jobs, again", [
    ([("success", 9), ("failure", 0)], True),                 # 23 Dec 2026: the one macOS job never started
    ([("success", 9), ("cancelled", 0)], True),
    ([("failure", 7), ("failure", 0)], False),                # a test failed: that is the result
    ([("failure", 7)], False),
    ([("success", 9), ("skipped", 0)], False)])
def test_only_jobs_without_a_machine_are_run_again(tmp_path, jobs, again):
    run = _load("rerun-unstarted.yml")["jobs"]["rerun"]["steps"][0]["run"]
    rows = {"jobs": [{"name": f"job {i}", "conclusion": c, "steps": [{}] * n} for i, (c, n) in enumerate(jobs)]}
    (tmp_path / "answer.json").write_text(json.dumps(rows))
    stub = ('gh() { if [ "$1" = api ]; then cat answer.json; else echo "$@" >> reruns.txt; fi; }\nsleep() { :; }\n')
    p = subprocess.run(["bash", "-e", "-c", stub + run], cwd=tmp_path, capture_output=True, text=True,
                       env={"PATH": os.environ["PATH"], "GH_REPO": "o/r", "RUN": "7", "ATTEMPT": "1"})
    assert p.returncode == 0, p.stderr
    done = tmp_path / "reruns.txt"
    assert done.is_file() == again
    if again:
        assert re.match(r"run rerun 7 --failed", done.read_text())


def test_a_workflow_asks_for_no_mark_that_no_test_has():
    """pytest ends with exit code 5 when a mark selects nothing, and the job is a failure: the slow tests left with the studies."""
    tests = "".join(p.read_text(encoding="utf-8") for p in Path(__file__).parent.glob("test_*.py") if p.name != "test_workflows.py")
    for f in sorted(W.glob("*.yml")):
        for mark in re.findall(r"pytest [^\n]*-m [\"']?(?:not )?(\w+)", f.read_text(encoding="utf-8")):
            assert f"mark.{mark}" in tests, (f.name, mark)
