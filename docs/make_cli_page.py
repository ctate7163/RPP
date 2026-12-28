"""The help texts of docs/cli.md, taken from the program itself.

The page is written by hand around them: what stands between ``<!-- help NAME -->`` and ``<!-- /help -->`` is what
``rpp NAME --help`` prints.  Run it after a change to a command's options; tests/test_docs_cli_page.py says when that was forgotten.

    python docs/make_cli_page.py            write the texts into the page
    python docs/make_cli_page.py --check    change nothing; name what differs (exit 1)
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "docs" / "cli.md"
BLOCK = re.compile(r"(<!-- help ([\w-]*) -->\n).*?(<!-- /help -->)", re.S)


def help_of(command: str = "") -> str:
    """What ``rpp COMMAND --help`` prints, 100 columns wide (``""``: ``rpp --help``)."""
    env = dict(os.environ, COLUMNS="100", PYTHONPATH=str(REPO / "src"), PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    run = ("import runpy, sys; sys.modules['rpp_studies'] = None; sys.argv[0] = 'rpp'; "          # (their commands are not on the page)
           "runpy.run_module('rover_photogrammetry', run_name='__main__', alter_sys=False)")
    r = subprocess.run([sys.executable, "-c", run] + ([command] if command else []) + ["--help"], capture_output=True, text=True,
                       encoding="utf-8", env=env)
    if r.returncode or not r.stdout.strip():
        raise RuntimeError(f"rpp {command} --help: exit {r.returncode}\n{r.stderr[-800:]}")
    return "\n".join(line.rstrip() for line in r.stdout.strip().splitlines())


def commands() -> list:
    """Every command of the program, in its own order."""
    return re.search(r"\{([a-z0-9,\-]+)\}", re.sub(r"\s", "", help_of())).group(1).split(",")


def options(text: str) -> set:
    return set(re.findall(r"(?<![\w-])(--[a-z][\w-]*)", text))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="change nothing; name what differs")
    a = ap.parse_args(argv)
    old = PAGE.read_text(encoding="utf-8")
    new = BLOCK.sub(lambda m: f"{m.group(1)}```text\n{help_of(m.group(2))}\n```\n{m.group(3)}", old)
    missing = sorted(set(commands()) - {m.group(2) for m in BLOCK.finditer(old)})
    if missing:
        print("no section in docs/cli.md: " + ", ".join(missing))
    if a.check:
        if new != old:
            print("docs/cli.md is not what the program prints: python docs/make_cli_page.py")
        return int(new != old or bool(missing))
    if new != old:
        PAGE.write_text(new, encoding="utf-8", newline="\n")
        print("written: docs/cli.md")
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
