"""zdeck_prep.py (10 Dec 2026, RPP 1.1.3): the rover-deck block in the Mastcam-Z zoom joints - a test, nothing promoted.

  python zdeck_prep.py sites OUT            writes OUT\\sites_deck.json: the packaged site table plus a group
                                            deck_zjoint = [rover_deck] (the block is "in no group" in sites.json)
  python zdeck_prep.py check ZOOM GROUPS SITES ROOT [LEAVE_OUT...]
                                            lists the blocks the joint will take at ZOOM; exit 3 if rover_deck is not
                                            among them (its health FAIL at 26 / 110 mm is judged again per zoom)
"""
import argparse, json, sys
from pathlib import Path


def sites(out: Path) -> int:
    import rpp
    src = Path(rpp.__file__).parent / "data" / "sites.json"
    t = json.loads(src.read_text(encoding="utf-8"))
    if "rover_deck" not in t["sites"]:
        print(f"no rover_deck site in {src}")
        return 2
    t["groups"]["deck_zjoint"] = ["rover_deck"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "sites_deck.json").write_text(json.dumps(t, indent=1), encoding="utf-8")
    print(f"{out / 'sites_deck.json'}: group deck_zjoint = [rover_deck] added to {src}")
    return 0


def check(zoom: int, groups: str, sites_file: str, root: str, leave_out) -> int:
    from rpp_studies.calibration import cli
    a = argparse.Namespace(which="zcam", zoom=zoom, group=groups, root=root, sites_file=sites_file, blocks=None,
                           blocks_file=None, wait_h=0, variant="", include_failed=False, zcam_take=None,
                           zcam_leave_out=list(leave_out) or None, zcam_blocks=False)
    b = cli._navcam_blocks(a)
    print(f"{zoom} mm: {len(b)} blocks - " + ", ".join(sorted(b)))
    if "rover_deck" not in b:
        print(f"{zoom} mm: rover_deck is NOT taken (see 'left out' above)")
        return 3
    return 0


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if sys.argv[1] == "sites":
        sys.exit(sites(Path(sys.argv[2])))
    sys.exit(check(int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:]))
