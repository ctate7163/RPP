"""
``rpp view DIR``: a local copy of the viewer, served to this computer's browser (1.2.0).

In a module of its own, and its command added by :func:`rover_photogrammetry.ibr.single_sites.add_parser`: every station step's process
builds the command line and may import :mod:`rover_photogrammetry.viewer`, so a change of ``rover_photogrammetry.cli.build_parser``, of ``COMMANDS``
there or of that module's imports would change the key of every station made so far (:mod:`rover_photogrammetry.code_trace`;
tests/test_station_keys.py).
"""
from __future__ import annotations

import argparse
import functools
import http.server
import os
import sys
import threading
import time
from pathlib import Path
from typing import Union

from . import PAGE

# the types the page needs, set here: Windows takes them from the registry, where .js is often text/plain, and a
# browser does not run a module of that type
TYPES = {".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
         ".wasm": "application/wasm", ".glb": "model/gltf-binary", ".ktx2": "image/ktx2"}


class _Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, **TYPES}

    def log_message(self, *args) -> None:                 # not a line per picture
        pass

    def end_headers(self) -> None:                        # a station made again shows at the next reload
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


class ViewerServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"                 # on Windows a second server would take over a port in use

    @property
    def url(self) -> str:
        return f"http://localhost:{self.server_address[1]}/"


def serve(folder: Union[str, Path], port: int = 8000) -> ViewerServer:
    """Serve a local copy of the viewer to this computer only, in the background; ``.url`` is its address and
    ``.shutdown()`` stops it.  A port in use is passed over for the next free one (``port`` 0: any)."""
    folder = Path(folder).expanduser()
    if not (folder / PAGE).is_file():
        raise FileNotFoundError(f"no viewer in {folder} (no {PAGE}): rpp single-sites STATION --publish {folder} makes it")
    handler = functools.partial(_Handler, directory=str(folder))
    for p in ([0] if not port else list(range(port, port + 20)) + [0]):
        try:
            s = ViewerServer(("127.0.0.1", p), handler)
            break
        except OSError:
            continue
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def add_parser(sub) -> None:
    from .. import cli
    p = sub.add_parser("view", help="serve a local copy of the viewer (made with rpp single-sites --publish DIR) to "
                                    "this computer's browser, until Ctrl+C")
    p.add_argument("dir", metavar="DIR", help="the folder with index.html and panos.json")
    p.add_argument("--port", type=int, default=8000, help="default 8000; the next free one when it is in use")
    cli.COMMANDS["view"] = cmd_view


def cmd_view(a: argparse.Namespace) -> int:
    try:
        s = serve(a.dir, port=a.port)
    except FileNotFoundError as e:
        print(f"rpp view: {e}", file=sys.stderr)
        return 1
    print(f"the viewer: {s.url}  (Ctrl+C stops it)", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        s.shutdown()
    return 0
