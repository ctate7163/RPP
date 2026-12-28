"""
``%rpp`` in a Jupyter notebook: the command line, one command per cell.

::

    %load_ext rover_photogrammetry.notebook
    %rpp doctor
    %rpp run van_zyl_overlook --pds ~/rpp_van_zyl/pds --root ~/rpp_van_zyl/blocks

It does what ``!rpp ...`` does, with three differences that matter in a notebook that is run from top to bottom:

* the command runs in the notebook's own Python, not in whichever ``rpp`` comes first on ``PATH``;
* a command that fails raises :class:`RppCommandFailed`, so "Run All" stops there (``!rpp`` goes on to the next cell);
* ``~`` is the home folder on Windows too.

``%rpp view DIR`` serves the viewer from the notebook itself and gives the cell back (:func:`rover_photogrammetry.viewer.server.serve`).
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from typing import List


class RppCommandFailed(RuntimeError):
    """An ``rpp`` command ended with an exit code other than 0; its own message is in the cell's output."""

    def _render_traceback_(self) -> List[str]:           # IPython: the message alone, the command has said why
        return [str(self)]


def split_line(line: str) -> List[str]:
    """The arguments of a ``%rpp`` line: quotes and comments as in a shell, a Windows path's backslashes kept, and a
    leading ``~`` made the home folder."""
    lex = shlex.shlex(line, posix=True, punctuation_chars=False)
    lex.whitespace_split = True
    lex.commenters = "#"
    lex.escape = ""                                       # C:\data stays C:\data
    return [os.path.expanduser(a) if a.startswith("~") else a for a in lex]


def run_line(line: str) -> None:
    """Run ``rpp <line>`` with its output in the cell as it comes; raise when it fails."""
    args = split_line(line)
    if args[:1] == ["view"] and not {"-h", "--help"} & set(args):
        from . import cli
        from .viewer.server import serve
        a = cli.build_parser().parse_args(args)
        print(f"the viewer: {serve(a.dir, port=a.port).url}  (until the notebook's kernel stops)")
        return
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")        # Windows and conda: torch and pycolmap both bring Intel OpenMP
    p = subprocess.Popen([sys.executable, "-m", "rover_photogrammetry", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env=env, text=True, encoding="utf-8", errors="replace")
    try:
        for ln in p.stdout:
            sys.stdout.write(ln)
            sys.stdout.flush()
        rc = p.wait()
    except BaseException:                                 # the stop button: the command stops too
        p.terminate()
        p.wait()
        raise
    finally:
        p.stdout.close()
    if rc:
        raise RppCommandFailed(f"rpp {' '.join(args)}: failed (exit code {rc}). What went wrong is in the output above. "
                               "Finished work is kept: run the cell again to go on.")


def load_ipython_extension(ipython) -> None:
    """``%load_ext rover_photogrammetry.notebook``."""
    ipython.register_magic_function(run_line, magic_kind="line", magic_name="rpp")
