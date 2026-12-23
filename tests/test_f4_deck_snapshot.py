"""1.1.5.dev35: src/rpp_studies/calibration/f4_deck_v1 is the freeze-4 deck-joint code as the f4 queue runs it from
D:\\rover_blocks\\_transfer\\f4_deck_v1, copied byte for byte (RPP 1.2.0 build list, row 0).  The copy is the record of
what freeze 4 ran, so it must not drift: every file has the size and SHA-256 of SNAPSHOT.json, and no file is there
that the record does not name."""
import hashlib
import json
from pathlib import Path

import pytest

SNAP = Path(__file__).resolve().parents[1] / "src" / "rpp_studies" / "calibration" / "f4_deck_v1"
NOT_RECORDED = {"SNAPSHOT.json", "README.md"}

pytestmark = [pytest.mark.studies,
              # 1.1.5: the source distribution carries the tests without src/rpp_studies
              pytest.mark.skipif(not (SNAP / "SNAPSHOT.json").is_file(), reason="the studies are not in this tree")]


def _record():
    return json.loads((SNAP / "SNAPSHOT.json").read_text(encoding="utf-8"))


def test_every_recorded_file_is_there_unchanged():
    bad = []
    for rel, want in _record()["files"].items():
        p = SNAP / rel
        if not p.is_file():
            bad.append(f"{rel}: missing")
            continue
        raw = p.read_bytes()
        if len(raw) != want["bytes"] or hashlib.sha256(raw).hexdigest() != want["sha256"]:
            bad.append(f"{rel}: {len(raw)} bytes, not the recorded {want['bytes']} (or another checksum)")
    assert not bad, "the freeze-4 deck snapshot changed:\n  " + "\n  ".join(bad)


def test_no_file_is_there_that_the_record_does_not_name():
    have = {p.relative_to(SNAP).as_posix() for p in SNAP.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}
    extra = sorted(have - set(_record()["files"]) - NOT_RECORDED)
    assert not extra, f"files in the snapshot folder without a record: {extra}"


def test_the_data_left_on_the_pc_is_recorded_and_not_in_the_repository():
    left = _record()["data_left_on_the_pc"]
    assert set(left) == {"pkg/vic.jsonl", "pkg/vic_marks.json", "pkg/vf_candidates_f4.json", "pkg/vf_selected5.json"}
    for rel, rec in left.items():
        assert len(rec["sha256"]) == 64 and rec["bytes"] > 0
        assert not (SNAP / rel).exists(), f"{rel} is data kept on the PC, not in the repository"
