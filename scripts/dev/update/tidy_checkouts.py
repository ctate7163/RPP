"""Moves the parallel RPP checkouts under D:\\code into D:\\code\\_to_delete (10 Dec 2026; Christian: "remove parallel
code versions").  Nothing is deleted.  A folder is moved only when all of this holds:

  * its name starts with RPP_ and is not in KEEP (the running zoom-joint run, the rpi skill, the freezes, the test);
  * it is a git checkout with no changed and no untracked file (git status --porcelain is empty);
  * its HEAD is a commit of D:\\code\\RPP's main, so no work exists only there.

Everything else is listed with the reason and left where it is.

    python tidy_checkouts.py            what would be moved
    python tidy_checkouts.py --move     move them
"""
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(r"D:\code")
MAIN = CODE / "RPP"
KEEP = {"RPP_zdeck", "RPP_rpi", "RPP_freeze", "RPP_direct"}


def git(folder, *args):
    r = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def main() -> int:
    move = "--move" in sys.argv
    dest = CODE / "_to_delete" / time.strftime("checkouts_%Y%m%d_%H%M")
    n = 0
    for d in sorted(p for p in CODE.iterdir() if p.is_dir() and p.name.startswith("RPP_")):
        if d.name in KEEP:
            print(f"kept   {d.name}: in use or not a spare checkout")
            continue
        if not (d / ".git").exists():
            print(f"left   {d.name}: not a git checkout")
            continue
        rc, dirty = git(d, "status", "--porcelain")
        if rc or dirty:
            print(f"left   {d.name}: {len(dirty.splitlines())} changed or untracked files")
            continue
        rc, head = git(d, "rev-parse", "HEAD")
        if rc or git(MAIN, "merge-base", "--is-ancestor", head, "main")[0]:
            print(f"left   {d.name}: its commit {head[:8]} is not in D:\\code\\RPP main")
            continue
        if not move:
            print(f"would move {d.name} ({head[:8]})")
            n += 1
            continue
        dest.mkdir(parents=True, exist_ok=True)
        try:
            d.rename(dest / d.name)
            print(f"moved  {d.name} -> {dest}")
            n += 1
        except OSError as e:
            print(f"left   {d.name}: in use ({e})")
    print(f"{n} {'moved' if move else 'would be moved'}" + ("" if move else " - run again with --move"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
