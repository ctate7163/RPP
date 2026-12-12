"""The RPV station run of RPP 1.1.4 (rpv_process5.py, 11 Dec 2026): rpv_process4.py with one fix.  After a restart,
rpv_process4.py recorded the cut-off station as made (Sol0369_Z34, 15:23: "done after 0.0 min"): the station code skips
a station whose own log (<station>\\single_site_log.txt) changed in the last 15 minutes and says so on the console,
which the runner does not read.  Here the runner looks at that file itself BEFORE it starts a station and waits; and a
station that ends with exit 0 in under a minute while that file is younger than its start is not recorded as made.
For the next restart: rpv_process5_v1p14.cmd.  rpv_process4.py's notes follow.

The RPV station run of RPP 1.1.4 (rpv_process4.py, 11 Dec 2026).  Christian, 15:13: "let's start new launchers and
have them idle until the new versions are running.  I can stop them now and start the new scripts."

One script for the three runners of 1.1.3 (rpv_process2.py forward and reverse, rpv_process3.py on a named list):
    python rpv_process4.py            the short list, then OEB onward in chronological order   (checkout D:\\code\\RPP_rpv14)
    python rpv_process4.py reverse    the chronological part from the bottom                   (D:\\code\\RPP_rpv14b)
    RPV_ONLY=Sol0461,Sol0474,...      only these stations, in that order; ends when they are made (D:\\code\\RPP_rpv14c)
Arguments: reverse, noupload, once.

What is different from 1.1.3's runners:
  * the code is the newest rpp_v1p14_*.bundle of the transfer folder, branch v1p14.  With no such bundle the runner
    idles ("waiting: no rpp_v1p14_*.bundle yet") and starts by itself when one is there;
  * NO REMAKE for the change of version: a station made on a bundle named in SAME_PRODUCTS (bundle q of 1.1.3) counts
    as made.  1.1.4.dev0 makes the same station products as 1.1.3.dev18 - rpp.ibr.single_sites.code_hash() is
    dd72a34dfaa14919 in both.  Take a name out of SAME_PRODUCTS, or deliver a bundle under a new name, only when every
    station is to be made again;
  * the state, the claims, the stop file, the station list and the stations' log names (rpv_v1p13_log_<station>.txt:
    the station code reads that file to tell whether another run is making the station) are those of 1.1.3, so the
    old and the new runners never make one station twice.
Standard library only.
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
ONLY = [x.strip() for x in (os.environ.get("RPV_ONLY") or "").split(",") if x.strip()]
REVERSE = "reverse" in ARGS and not ONLY
ME = "only14" if ONLY else ("rev14" if REVERSE else "fwd14")
TR = Path(os.environ.get("RPP_TRANSFER") or r"D:\rover_blocks\_transfer")
CODE = Path(os.environ.get("RPV_CODE") or (r"D:\code\RPP_rpv14c" if ONLY else r"D:\code\RPP_rpv14b" if REVERSE else r"D:\code\RPP_rpv14"))
BRANCH, BUNDLES = "v1p14", "rpp_v1p14_*.bundle"
SAME_PRODUCTS = ("rpp_v1p13_20261210q.bundle",)      # a station made on one of these is not made again (see the first lines)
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
INSTANCE = "rpv14c" if ONLY else ("rpv14b" if REVERSE else "rpv14")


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
    b = [f for f in TR.glob(BUNDLES) if f.is_file()]
    return max(b, key=lambda f: (f.stat().st_mtime, f.name)) if b else None


def take_code(bundle: Path) -> str:
    if not (CODE / ".git").exists():
        r = subprocess.run(["git", "clone", "-q", str(MAIN), str(CODE)], capture_output=True, text=True)
        if r.returncode:
            say(f"could not clone {MAIN} to {CODE}: {r.stderr.strip()[:200]}")
            return ""
    r = git("fetch", "-q", str(bundle), f"+{BRANCH}:refs/remotes/bundle/{BRANCH}")
    if r.returncode:
        say(f"fetch of {bundle.name} failed (still being written?): {r.stderr.strip()[:200]}")
        return ""
    r = git("checkout", "-q", "-f", "-B", BRANCH, f"refs/remotes/bundle/{BRANCH}")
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
    if ONLY:
        seq = list(ONLY)
    else:
        short, chrono = stations()
        seq = list(reversed(chrono)) if REVERSE else short + chrono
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


def alive(pid: int) -> bool:
    """Whether a process with this id runs (never signals it: on Windows os.kill(pid, 0) would end it)."""
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))            # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259                  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def drop_my_old_claims() -> None:
    """This runner's claims from before its restart (it made nothing since), and the claims of runners that no longer
    run (a 1.1.3 runner whose window was closed while it made a station leaves its claim behind)."""
    for f in CLAIMS.glob("*.claim") if CLAIMS.is_dir() else []:
        try:
            who = f.read_text(encoding="utf-8", errors="replace").split()
            if who[0] == ME or not alive(int(who[1])):
                say(f"{f.stem}: the claim of {who[0]} (process {who[1]}) removed - that runner is not making it")
                f.unlink()
        except (OSError, IndexError, ValueError):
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


def station_log_age_s(label: str):
    """Seconds since the station's own log was written (None: no such file)."""
    try:
        return max(0.0, time.time() - (OUT / label / "single_site_log.txt").stat().st_mtime)
    except OSError:
        return None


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
    upload, once = "noupload" not in ARGS, bool(ONLY) or "once" in ARGS
    drop_my_old_claims()
    how = f"only {', '.join(ONLY)}" if ONLY else ("reverse chronological" if REVERSE else "short list, then chronological")
    say(f"rpv process 1.1.4 ({how}) started: "
        f"stations into {OUT}, blocks under {ROOT}, code in {CODE}, upload {'on' if upload else 'off'}")
    waiting, busy_until, quick = "", {}, {}
    while True:
        if stop_asked():
            say(f"{STOP.name} says stop - ended")
            return 0
        b = newest_bundle()
        commit = take_code(b) if b else ""
        if not commit or not (CODE / NEEDS).is_file():
            why = f"no {BUNDLES} yet" if not b else (f"{b.name} has no station pipeline" if commit else f"{b.name} could not be taken")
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
            made_on, _, made_ov = str(rec.get("stamp") or "").partition("|")
            if label not in again and (rec.get("stamp") == stamp or (made_on in SAME_PRODUCTS and made_ov == stamp.partition("|")[2])):
                continue
            if busy_until.get(label, 0) > time.time():
                pending = True
                continue
            age = station_log_age_s(label)
            if age is not None and age < BUSY_WAIT_S:           # cut off or being made: the station code would skip it
                busy_until[label] = time.time() + (BUSY_WAIT_S - age)
                say(f"{label}: its log changed {age / 60:.0f} min ago (cut off, or another run makes it) - tried again in "
                    f"{(BUSY_WAIT_S - age) / 60:.0f} min; not recorded as made")
                pending = True
                continue
            if not claim(label):                     # the other runner has it
                continue
            try:
                say(f"{label}: start on {b.name} ({commit})")
                t0 = time.time()
                rc, busy = make(label, upload)
                mins = round((time.time() - t0) / 60, 1)
                age = station_log_age_s(label)
                if not busy and rc == 0 and mins < 1.0 and age is not None and age > time.time() - t0 + 1:
                    quick[label] = quick.get(label, 0) + 1     # it wrote nothing to its own log: skipped, or nothing to do
                    busy = quick[label] < 3                    # the third time it is taken as made (nothing to do)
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
