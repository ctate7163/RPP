"""The RPV station run of RPP 1.1.3 (Christian, 8 Dec 2026: "an rpv-process instance to test the new pipeline on the
five stations [with] the ability to update bundles in-between stations").

Loop, one station at a time:
  1. before every station: the newest rpp_v1p13_*.bundle of the transfer folder is fetched into the checkout
     (D:\\code\\RPP_rpv13); a bundle without the 1.1.3 station pipeline (rpp/ibr/obj.py) is waited out;
  2. the station is made in D:\\rover_stations\\<label> from its block under D:\\rover_blocks_f3 (mesh, per-image maps,
     panoramas, full 3D model as .glb and .obj; the block's dense depth maps are used as they are), then published
     and uploaded when its model check raises no flag;
  3. a station is made again when the bundle, the fix list (D:\\rover_stations\\station_overrides.json) or its own
     line of the station list changed since it was last made - steps whose inputs did not change are skipped by the
     station code itself.  A station that failed waits for one of those changes (or its name in rpv_process_retry.txt).
Files in the transfer folder:
  rpv_process_stations.txt   the stations, one a line, in order ("#" starts a comment; made with the five test
                             stations when missing; add a line and the station is made)
  rpv_process_stop.txt       any text but "run": ends after the station in hand
  rpv_process_status.txt     one line per event (what Claude reads)
  rpv_process_state.json     what was made with what (delete it to make everything again)
Standard library only.  Arguments: noupload (nothing published), once (ends when the list is done).
"""
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TR = Path(os.environ.get("RPP_TRANSFER") or r"D:\rover_blocks\_transfer")
CODE = Path(os.environ.get("RPV_CODE") or r"D:\code\RPP_rpv13")
MAIN = Path(r"D:\code\RPP")
ROOT = Path(os.environ.get("RPV_ROOT") or r"D:\rover_blocks_f3")
OUT = Path(os.environ.get("RPV_OUT") or r"D:\rover_stations")
STATIONS, STOP, STATUS, STATE, RETRY = (TR / n for n in ("rpv_process_stations.txt", "rpv_process_stop.txt", "rpv_process_status.txt",
                                                         "rpv_process_state.json", "rpv_process_retry.txt"))
FIVE = ("Sol0052", "Sol0474", "Sol1965", "Sol2022", "Sol1454")
NEEDS = "src/rpp/ibr/obj.py"                      # in the bundle from 1.1.3.dev5 (bundle e) on
POLL_S = 120


def say(text: str) -> None:
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {text}"
    print(line, flush=True)
    try:
        with open(STATUS, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def git(*args: str, cwd: Path = CODE) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)


def newest_bundle():
    b = [f for f in TR.glob("rpp_v1p13_*.bundle") if f.is_file()]
    return max(b, key=lambda f: (f.stat().st_mtime, f.name)) if b else None


def take_code(bundle: Path) -> str:
    """The bundle's v1p13 checked out in CODE; returns the short commit, or '' with the reason said."""
    if not (CODE / ".git").exists():
        r = subprocess.run(["git", "clone", "-q", str(MAIN), str(CODE)], capture_output=True, text=True)
        if r.returncode:
            say(f"could not clone {MAIN} to {CODE}: {r.stderr.strip()[:200]}")
            return ""
    r = git("fetch", "-q", str(bundle), "+v1p13:refs/remotes/bundle/v1p13")
    if r.returncode:
        say(f"fetch of {bundle.name} failed (still being written?): {r.stderr.strip()[:200]}")
        return ""
    r = git("checkout", "-q", "-f", "-B", "v1p13", "refs/remotes/bundle/v1p13")
    if r.returncode:
        say(f"checkout failed: {r.stderr.strip()[:200]}")
        return ""
    for n in ("rpp_python.txt", "rpp_pds.txt", "rpp_scapes.txt", "rpp_cmods.txt"):
        src = MAIN / "scripts" / "windows" / n
        if src.is_file():
            try:
                shutil.copyfile(src, CODE / "scripts" / "windows" / n)
            except OSError:
                pass
    return git("rev-parse", "--short", "HEAD").stdout.strip()


def stations() -> list:
    if not STATIONS.is_file():
        STATIONS.write_text("# the stations rpv_process_v1p13.cmd makes, in this order; add a line to add a station\n" + "\n".join(FIVE) + "\n",
                            encoding="utf-8")
    out = []
    for line in STATIONS.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.split("#", 1)[0].strip()
        if s and s not in out:
            out.append(s)
    return out


def stop_asked() -> bool:
    try:
        return (STOP.read_text(encoding="utf-8", errors="replace").split() or ["stop"])[0].lower() != "run"
    except OSError:
        return False


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def retry_names() -> set:
    try:
        names = set(RETRY.read_text(encoding="utf-8", errors="replace").split())
        RETRY.unlink()
        return names
    except OSError:
        return set()


def station_env() -> dict:
    env = dict(os.environ)
    env.update(PYTHONPATH=str(CODE / "src"), RPP_HOME=str(CODE), RPP_SCAPES=str(ROOT), RPP_VIEWER_SRC=str(CODE / "src" / "rpp" / "viewer"),
               RPP_NOPAUSE="1", KMP_DUPLICATE_LIB_OK="TRUE")
    env.setdefault("RPP_CMODS", r"D:\rover_blocks_f3\cmods_freeze3")       # the models the blocks were aligned with
    env.setdefault("RPP_CHECKPOINTS", r"D:\code\RPP\checkpoints")
    env.setdefault("RPP_PDS", r"D:\data\m2020")
    env.setdefault("RPP_VIEWER_DIR", r"D:\code\RPV")
    env.setdefault("RPP_IBR_WORKERS", "8")
    return env


def make(label: str, upload: bool) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"rpv_v1p13_log_{label}.txt"
    up = ["--upload", "--publish-passed", "--no-hf-record"] if upload else ["--no-upload"]
    cmd = [sys.executable, "-m", "rpp", "--log", str(log), "single-sites", label, "--root", str(ROOT), "--out", str(OUT),
           "--block-cameras", "NF", "--terrain", "regular", "--any-block", "--steps", "mesh", "depthmaps", "ods",
           "--instance", "rpv13", *up]
    try:
        return subprocess.run(cmd, cwd=str(CODE), env=station_env(), stdin=subprocess.DEVNULL).returncode
    except OSError as e:
        say(f"{label}: could not start ({e})")
        return 9009


def main(argv=None) -> int:
    args = [a.lower() for a in (argv if argv is not None else sys.argv[1:])]
    upload, once = "noupload" not in args, "once" in args
    say(f"rpv process started: stations into {OUT}, blocks under {ROOT}, upload {'on' if upload else 'off'}")
    waiting = ""
    while True:
        if stop_asked():
            say(f"{STOP.name} says stop - ended")
            return 0
        b = newest_bundle()
        commit = take_code(b) if b else ""
        if not commit or not (CODE / NEEDS).is_file():
            why = "no rpp_v1p13_*.bundle yet" if not b else (f"{b.name} has no 1.1.3 station pipeline yet ({NEEDS})" if commit else f"{b.name} could not be taken")
            if why != waiting:
                say(f"waiting: {why}")
                waiting = why
            time.sleep(POLL_S)
            continue
        waiting = ""
        ov = OUT / "station_overrides.json"
        stamp = f"{b.name}|{int(ov.stat().st_mtime) if ov.is_file() else 0}"
        state, again, did = load_state(), retry_names(), False
        for label in stations():
            rec = state.get(label) or {}
            if rec.get("stamp") == stamp and label not in again:
                continue
            say(f"{label}: start on {b.name} ({commit})")
            t0 = time.time()
            rc = make(label, upload)
            state[label] = {"stamp": stamp, "exit": rc, "commit": commit, "when": f"{datetime.datetime.now():%Y-%m-%d %H:%M}",
                            "minutes": round((time.time() - t0) / 60, 1)}
            STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
            say(f"{label}: {'done' if rc == 0 else 'FAILED (exit ' + str(rc) + ')'} after {state[label]['minutes']} min - log {OUT / ('rpv_v1p13_log_' + label + '.txt')}")
            did = True
            break                                    # one station, then the bundle, the stop file and the list are looked at again
        if not did:
            if once:
                say("the list is done - ended (once)")
                return 0
            time.sleep(POLL_S)


if __name__ == "__main__":
    sys.exit(main())
