"""The RPV station run of RPP 1.1.3, a NAMED LIST only (rpv_process3.py, 11 Dec 2026).  Christian, 13:26: "put rpv in the
special queue to just run just rockytop and belva crater."  As rpv_process2.py, with these differences: the stations are
the names in the environment variable RPV_ONLY (comma separated, in that order), its own checkout (D:\\code\\RPP_rpv13c),
instance name (rpv13c) and runner tag (only); it ends when every named station is made with the current stamp.  It shares
the state, the claims and the stop file with the other runners: a station one of them made on the same bundle is skipped,
and none takes a station another is making.

rpv_process2.py's own notes follow.

The RPV station run of RPP 1.1.3, second form (9 Dec 2026).  Christian, 11:00: "when there is a major change in the
build methods we should rebuild the six on the short list then start with oeb and go in chronological order.  If a
second rpv launcher starts, then it should start from the last block and go in reverse chronological order."

As rpv_process.py (the first lines there say what a run does and which files it keeps), with these differences:
  * the station list has two parts, marked by comment lines (rpv_process.py, which reads every name, still works):
        # --- short list ---       the six test stations
        # --- chronological ---    every station, OEB first, in block order (a Mastcam-Z station after the Navcam
                                   station of its stop)
  * forward (the first launcher): the short list, then the chronological part from the top;
    reverse (rpv_process2_reverse_v1p13.cmd): the chronological part from the bottom (the short list is the forward
    runner's).  Two runners never take the same station: each claims the one it makes (rpv_claims\\<station>.claim);
  * a station the station code skipped because another run seemed to be making it (its log written in the last
    15 minutes - a restart right after a station was cut off) is NOT recorded as made: it is tried again later.
    (rpv_process.py recorded it as made: Sol0461 on 9 Dec at 09:18 was never made.)
  * the reverse runner has its own checkout (D:\\code\\RPP_rpv13b) and instance name (rpv13b).
The state file is shared and merged on every write.  Standard library only.
Arguments: reverse, noupload, once.
"""
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ARGS = [a.lower() for a in sys.argv[1:]]
REVERSE = False
ME = "only"
ONLY = [x.strip() for x in (os.environ.get("RPV_ONLY") or "").split(",") if x.strip()]
TR = Path(os.environ.get("RPP_TRANSFER") or r"D:\rover_blocks\_transfer")
CODE = Path(os.environ.get("RPV_CODE") or r"D:\code\RPP_rpv13c")
MAIN = Path(r"D:\code\RPP")
ROOT = Path(os.environ.get("RPV_ROOT") or r"D:\rover_blocks_f3")
OUT = Path(os.environ.get("RPV_OUT") or r"D:\rover_stations")
STATIONS, STOP, STATUS, STATE, RETRY = (TR / n for n in ("rpv_process_stations.txt", "rpv_process_stop.txt", "rpv_process_status.txt",
                                                         "rpv_process_state.json", "rpv_process_retry.txt"))
CLAIMS = TR / "rpv_claims"
NEEDS = "src/rpp/ibr/obj.py"
POLL_S = 120
BUSY_WAIT_S = 16 * 60                  # the station code calls a station busy for 15 min after its log was written
SKIPPED_TEXT = "skipped - another run is making it"
INSTANCE = "rpv13c"


def say(text: str) -> None:
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} [{ME}] {text}"
    print(line, flush=True)
    try:
        with open(STATUS, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(CODE), *args], capture_output=True, text=True)


def newest_bundle():
    b = [f for f in TR.glob("rpp_v1p13_*.bundle") if f.is_file()]
    return max(b, key=lambda f: (f.stat().st_mtime, f.name)) if b else None


def take_code(bundle: Path) -> str:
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


def stations():
    """(short list, chronological) from the list file; a list without the markers is all chronological."""
    short, chrono, part = [], [], "chrono"
    try:
        lines = STATIONS.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return [], []
    for line in lines:
        mark = line.strip().lower()
        if mark.startswith("#") and "---" in mark:
            if "short" in mark:
                part = "short"
            elif "chrono" in mark:
                part = "chrono"
            continue
        s = line.split("#", 1)[0].strip()
        if s:
            (short if part == "short" else chrono).append(s)
    return short, chrono


def order():
    seq = list(ONLY)
    out = []
    for s in seq:
        if s not in out:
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


def save(label: str, rec: dict) -> None:
    """The state file merged: read again, this station's record set, written through a temporary file."""
    for _ in range(5):
        try:
            st = load_state()
            st[label] = rec
            tmp = STATE.with_name(STATE.name + f".{ME}.tmp")
            tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
            os.replace(tmp, STATE)
            return
        except OSError:
            time.sleep(1)


def retry_names() -> set:
    try:
        names = set(RETRY.read_text(encoding="utf-8", errors="replace").split())
        RETRY.unlink()
        return names
    except OSError:
        return set()


def claim(label: str) -> bool:
    CLAIMS.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(CLAIMS / f"{label}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{ME} {os.getpid()} {datetime.datetime.now():%Y-%m-%d %H:%M}".encode())
        os.close(fd)
        return True
    except OSError:
        return False


def unclaim(label: str) -> None:
    try:
        (CLAIMS / f"{label}.claim").unlink()
    except OSError:
        pass


def drop_my_old_claims() -> None:
    """This runner's claims from before its restart (it made nothing since)."""
    for f in CLAIMS.glob("*.claim") if CLAIMS.is_dir() else []:
        try:
            if f.read_text(encoding="utf-8", errors="replace").split()[0] == ME:
                f.unlink()
        except (OSError, IndexError):
            pass


def station_env() -> dict:
    env = dict(os.environ)
    env.update(PYTHONPATH=str(CODE / "src"), RPP_HOME=str(CODE), RPP_SCAPES=str(ROOT), RPP_VIEWER_SRC=str(CODE / "src" / "rpp" / "viewer"),
               RPP_NOPAUSE="1", KMP_DUPLICATE_LIB_OK="TRUE")
    env.setdefault("RPP_CMODS", r"D:\rover_blocks_f3\cmods_freeze3")
    env.setdefault("RPP_CHECKPOINTS", r"D:\code\RPP\checkpoints")
    env.setdefault("RPP_PDS", r"D:\data\m2020")
    env.setdefault("RPP_VIEWER_DIR", r"D:\code\RPV")
    env.setdefault("RPP_IBR_WORKERS", "8")
    return env


def make(label: str, upload: bool):
    """(exit code, skipped as busy)."""
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"rpv_v1p13_log_{label}.txt"
    up = ["--upload", "--publish-passed", "--no-hf-record"] if upload else ["--no-upload"]
    cmd = [sys.executable, "-m", "rpp", "--log", str(log), "single-sites", label, "--root", str(ROOT), "--out", str(OUT),
           "--block-cameras", "NF", "--terrain", "regular", "--any-block", "--steps", "mesh", "depthmaps", "ods",
           "--instance", INSTANCE, *up]
    size0 = log.stat().st_size if log.is_file() else 0
    try:
        rc = subprocess.run(cmd, cwd=str(CODE), env=station_env(), stdin=subprocess.DEVNULL).returncode
    except OSError as e:
        say(f"{label}: could not start ({e})")
        return 9009, False
    try:
        with open(log, "rb") as f:
            f.seek(size0)
            new = f.read().decode("utf-8", errors="replace")
    except OSError:
        new = ""
    return rc, SKIPPED_TEXT in new


def main() -> int:
    upload, once = "noupload" not in ARGS, True
    if not ONLY:
        say("RPV_ONLY names no station - ended")
        return 2
    drop_my_old_claims()
    say(f"rpv process (only {', '.join(ONLY)}) started: "
        f"stations into {OUT}, blocks under {ROOT}, code in {CODE}, upload {'on' if upload else 'off'}")
    waiting, busy_until = "", {}
    while True:
        if stop_asked():
            say(f"{STOP.name} says stop - ended")
            return 0
        b = newest_bundle()
        commit = take_code(b) if b else ""
        if not commit or not (CODE / NEEDS).is_file():
            why = "no rpp_v1p13_*.bundle yet" if not b else (f"{b.name} has no 1.1.3 station pipeline yet" if commit else f"{b.name} could not be taken")
            if why != waiting:
                say(f"waiting: {why}")
                waiting = why
            time.sleep(POLL_S)
            continue
        waiting = ""
        ov = OUT / "station_overrides.json"
        stamp = f"{b.name}|{int(ov.stat().st_mtime) if ov.is_file() else 0}"
        state, again, did, pending = load_state(), retry_names(), False, False
        for label in order():
            rec = state.get(label) or {}
            if rec.get("stamp") == stamp and label not in again:
                continue
            if busy_until.get(label, 0) > time.time():
                pending = True
                continue
            if not claim(label):                     # the other runner has it
                continue
            try:
                say(f"{label}: start on {b.name} ({commit})")
                t0 = time.time()
                rc, busy = make(label, upload)
                mins = round((time.time() - t0) / 60, 1)
                if busy:                             # not made: tried again when the station code would let it run
                    busy_until[label] = time.time() + BUSY_WAIT_S
                    say(f"{label}: skipped by the station code (another run seemed to be making it) - tried again in "
                        f"{BUSY_WAIT_S // 60} min; not recorded as made")
                    pending = True
                    continue
                save(label, {"stamp": stamp, "exit": rc, "commit": commit, "when": f"{datetime.datetime.now():%Y-%m-%d %H:%M}",
                             "minutes": mins, "runner": ME})
                say(f"{label}: {'done' if rc == 0 else 'FAILED (exit ' + str(rc) + ')'} after {mins} min - log "
                    f"{OUT / ('rpv_v1p13_log_' + label + '.txt')}")
                did = True
            finally:
                unclaim(label)
            break
        if not did:
            if once and not pending:
                say("the list is done - ended (once)")
                return 0
            time.sleep(POLL_S if not pending else 60)


if __name__ == "__main__":
    sys.exit(main())
