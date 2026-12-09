"""The task queue of D:\\rover_blocks\\_transfer (1.1.3; Christian, 8 Dec 2026: "a second script that can run things
like the mask training, block alignments ... idle when nothing is needed and be available with a queue of tasks
that we can run remotely").

A task is a text file ``queue\\<name>.task`` whose first line names a launcher of the transfer folder and its
arguments:      mask_v6p5_v1p13.cmd --redo score summary
Only launchers run: the name must be a .cmd / .bat file that is in the transfer folder, and the arguments may hold
letters, digits and  _ . : \\ / = + , -  only.  Anything else goes to queue\\refused with the reason.

Tasks run one at a time, in the order of their names.  A task moves  queue -> queue\\running -> queue\\done (exit 0)
or queue\\failed; its output is queue\\logs\\<name>.log.  A task found in queue\\running at the start was cut off
(the window was closed, the PC restarted): it moves to queue\\interrupted and is NOT started again by itself - copy it
back into queue\\ to run it again.  queue_stop.txt in the transfer folder (any text but "run") ends the runner after
the task in hand.  queue_status.txt: one line per event.  Standard library only: it does not need the RPP code.
"""
import datetime
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

TR = Path(os.environ.get("RPP_TRANSFER") or r"D:\rover_blocks\_transfer")
Q = TR / "queue"
STATUS, STOP = TR / "queue_status.txt", TR / "queue_stop.txt"
NAME = re.compile(r"^[A-Za-z0-9_.-]+\.(cmd|bat)$", re.I)
ARG = re.compile(r"^[A-Za-z0-9_.:\\/=+,-]+$")
IDLE_S = 30


def say(text: str) -> None:
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {text}"
    print(line, flush=True)
    try:
        with open(STATUS, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def parse(text: str, folder: Path = TR):
    """(launcher path, [arguments]) of a task's text, or a string saying why it is refused."""
    lines = [x.strip() for x in text.splitlines() if x.strip() and not x.strip().startswith("#")]
    if not lines:
        return "the task file is empty"
    parts = lines[0].split()
    if not NAME.match(parts[0]):
        return f"{parts[0]!r} is not a launcher name (a .cmd or .bat file of the transfer folder, no path)"
    f = folder / parts[0]
    if not f.is_file():
        return f"{parts[0]} is not in {folder}"
    bad = [a for a in parts[1:] if not ARG.match(a)]
    if bad:
        return f"argument {bad[0]!r} holds a character that is not allowed"
    return f, parts[1:]


def stop_asked() -> bool:
    try:
        return (STOP.read_text(encoding="utf-8", errors="replace").split() or ["stop"])[0].lower() != "run"
    except OSError:
        return False


def move(f: Path, sub: str) -> Path:
    d = Q / sub
    d.mkdir(parents=True, exist_ok=True)
    dst = d / f.name
    if dst.exists():
        dst = d / f"{f.stem}_{datetime.datetime.now():%Y%m%d_%H%M%S}{f.suffix}"
    shutil.move(str(f), str(dst))
    return dst


def run_one(task: Path) -> int:
    got = parse(task.read_text(encoding="utf-8", errors="replace"))
    if isinstance(got, str):
        say(f"REFUSED {task.name}: {got}")
        move(task, "refused")
        return -1
    launcher, args = got
    running = move(task, "running")
    (Q / "logs").mkdir(parents=True, exist_ok=True)
    log = Q / "logs" / (task.stem + ".log")
    say(f"START {task.name}: {launcher.name} {' '.join(args)}  (log {log})")
    t0 = time.time()
    with open(log, "a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"==== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {launcher.name} {' '.join(args)}\n")
        fh.flush()
        try:
            rc = subprocess.run(["cmd", "/c", str(launcher), *args], stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                cwd=str(TR)).returncode
        except OSError as e:
            fh.write(f"could not start: {e}\n")
            rc = 9009
    move(running, "done" if rc == 0 else "failed")
    say(f"{'DONE' if rc == 0 else 'FAILED'} {task.name}: exit {rc} after {(time.time() - t0) / 60:.1f} min")
    return rc


def main() -> int:
    for sub in ("running", "done", "failed", "interrupted", "refused", "logs"):
        (Q / sub).mkdir(parents=True, exist_ok=True)
    for f in sorted((Q / "running").glob("*.task")):
        move(f, "interrupted")
        say(f"INTERRUPTED {f.name}: it was running when the runner last ended - copy it from queue\\interrupted to queue\\ to run it again")
    say(f"queue runner started; tasks in {Q}")
    idle = False
    while True:
        if stop_asked():
            say(f"{STOP.name} says stop - ended")
            return 0
        tasks = sorted(Q.glob("*.task"))
        if not tasks:
            if not idle:
                say("idle - waiting for tasks")
                idle = True
            time.sleep(IDLE_S)
            continue
        idle = False
        run_one(tasks[0])


if __name__ == "__main__":
    sys.exit(main())
