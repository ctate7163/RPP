"""rover_photogrammetry.ibr.review - a station whose new version fails a check keeps its last good version; the new one waits on a review list (1.2.1).

Christian, 22 Dec 2026, 12:08, "Yes to all three", the third: when a new version fails a check, the last good version stays
public and the new one goes on a review link.  Before 1.2.1 every finished station went live.

A publish (``rpp single-sites --publish``) asks each station's gates (:mod:`rover_photogrammetry.ibr.gates`) first:

* **fail**: its public entry is not touched - each entry names its own commit of the dataset, so its files stay as they are.  The
  new version's entry goes to ``review.json`` beside ``panos.json``, with why, and the page opens it:
  ``https://ctate7163.github.io/rpv/?index=review.json#Sol0422``.  A hidden station stays hidden.
* **the check breaks** (an error in it): the same, since nobody knows what it would have said.  Until 1.2.1.dev20 the station went live.
* **pass** or **not checked** (there is nothing to check it against): it goes live as before.  With "not checked", or with a place that a
  gate wants looked at, it also goes on a second list in ``review.json``, "look": public, and nobody has looked yet (1.2.1.dev20).

The public version that stays may be the worse of the two (Sol0369_Z34, 20 to 27 Dec 2026).  So the checks are asked about its picture too,
and the answer stands beside the new version's (1.2.1.dev20).

A later version that goes live takes the station off the lists.  Christian can publish a waiting version by name:

  python -m rover_photogrammetry.ibr.review list                      what waits, and why; what is public and should be looked at
  python -m rover_photogrammetry.ibr.review approve Sol0422 --upload  that version goes live as it is; nothing is made again
  python -m rover_photogrammetry.ibr.review seen Sol0009 --upload     looked at: off the second list

An approval is for that version: one made later asks its gates again."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

log = logging.getLogger(__name__)
PathLike = Union[str, Path]

REVIEW_FILE = "review.json"                # {"title", "panos": [entries], "look": [{"id", "why", "since", "made"}]}: the page's own form, each entry with "review"
APPROVED_FILE = "panos_approved.json"      # {"approved": {label: when}}
REVIEW_URL = "https://ctate7163.github.io/rpv/?index=review.json#{label}"


def _read(f: Path) -> Dict[str, Any]:
    try:
        v = json.loads(f.read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(web: PathLike, panos: Optional[List[Dict[str, Any]]] = None, look: Optional[List[Dict[str, Any]]] = None) -> None:
    """The file with one of its lists changed; the other stays."""
    f = Path(web) / REVIEW_FILE
    now = _read(f)
    lists = {"panos": now.get("panos") or [] if panos is None else panos, "look": now.get("look") or [] if look is None else look}
    if any(lists.values()) or f.is_file():                       # no file for a viewer in which nothing ever waited
        doc = {"title": "Stations to review (not public)", **{k: sorted(v, key=lambda p: str(p.get("id"))) for k, v in lists.items()}}
        f.parent.mkdir(parents=True, exist_ok=True)              # the first publish makes the viewer's folder only later
        f.write_text(json.dumps(doc, indent=1), encoding="utf-8")


def waiting(web: PathLike) -> Dict[str, Dict[str, Any]]:
    """{label: its entry} of the versions that wait."""
    return {str(p.get("id")): p for p in _read(Path(web) / REVIEW_FILE).get("panos") or []}


def to_look_at(web: PathLike) -> Dict[str, Dict[str, Any]]:
    """{label: {"id", "why", "since", "made"}} of the public versions that nobody has looked at yet though a check asks for it."""
    return {str(p.get("id")): p for p in _read(Path(web) / REVIEW_FILE).get("look") or []}


def note_look(web: PathLike, notes: Dict[str, Optional[Tuple[str, Optional[str]]]]) -> None:
    """``notes``: {label: (why, when it was made)} go on the list of public versions to look at, {label: None} leave it."""
    have = to_look_at(web)
    if not any(v or k in have for k, v in notes.items()):
        return
    rest = [p for k, p in have.items() if k not in notes]
    _write(web, look=rest + [{"id": k, "why": v[0], "since": time.strftime("%Y-%m-%dT%H:%M:%S"), "made": v[1]} for k, v in notes.items() if v])


def add(web: PathLike, entry: Dict[str, Any], why: str, made: Optional[str] = None) -> None:
    rec = {"why": why, "since": time.strftime("%Y-%m-%dT%H:%M:%S"), "made": made}
    rest = [p for k, p in waiting(web).items() if k != entry["id"]]
    _write(web, rest + [dict(entry, note=f"Not public: {why}", review=rec)])


def drop(web: PathLike, labels: Iterable[str]) -> List[str]:
    """The stations that are public now leave the list; returns those that were on it."""
    w, out = waiting(web), set(map(str, labels))
    gone = sorted(out & set(w))
    if gone:
        _write(web, [p for k, p in w.items() if k not in out])
    return gone


def approved(web: PathLike, label: str, made: Optional[str]) -> bool:
    """Was this version (made at ``made``, ISO time) approved?  One made after the approval, or at an unknown time, was not."""
    when = (_read(Path(web) / APPROVED_FILE).get("approved") or {}).get(label)
    return bool(when and made and str(made) <= str(when))


def ask(folder: PathLike, label: str) -> Tuple[str, str]:
    """(the gates' verdict on a finished station, one line saying why); the record goes to ``<label>_gates.json``.  A check that
    breaks is a failure: the station waits, and Christian can publish it by name (the audit of 27 Dec 2026)."""
    from . import gates
    try:
        rec = gates.station(folder)
    except Exception as e:                                       # noqa: BLE001
        log.warning("gates: the check of %s broke (%s: %s)", label, type(e).__name__, e)
        return gates.FAIL, f"the check broke, so nobody knows ({type(e).__name__}: {e})"
    try:
        (Path(folder) / f"{label}_gates.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    except OSError as e:
        log.warning("gates: %s: no record written (%s)", label, e)
    said = [g for g in rec["gates"] if g["answer"] == rec["verdict"] or g.get("look")]
    return rec["verdict"], "; ".join(gates.line(g) for g in said)


def public_picture(web: PathLike, entry: Dict[str, Any], timeout: float = 120.0):
    """The left eye's panorama (blue, green, red) of an entry of ``panos.json``: the upper half of its color picture without the rover."""
    import urllib.request

    import cv2
    import numpy as np
    views = [v.get("views") or {} for v in entry.get("variants") or [] if v.get("key") == "masked"]
    src = str(views[0].get("standard") or "") if views else ""
    if not src:
        raise ValueError("its entry names no color picture")
    if src.startswith("https://"):
        with urllib.request.urlopen(urllib.request.Request(src, headers={"User-Agent": "rpp-review"}), timeout=timeout) as r:
            raw = r.read()
    else:
        raw = (Path(web) / src).read_bytes()
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("its picture cannot be read")
    return im[:im.shape[0] // 2]


def ask_public(web: PathLike, entry: Dict[str, Any], folder: PathLike) -> str:
    """What the checks say of the version that is public now, in words: its picture held against the new version's frames and skyline."""
    from . import gates
    try:
        rec = gates.station(folder, picture=public_picture(web, entry))
    except Exception as e:                                       # noqa: BLE001 - a question more: without its answer the station still waits
        return f"nobody asked the checks about it ({type(e).__name__}: {e})"
    said = [g for g in rec["gates"] if g["gate"] in ("skyline", "land") and g["answer"] != gates.PASS]
    return f"the checks say of it: {'; '.join(gates.line(g) for g in said)}" if said else "it passes the checks of its picture"


def sort_out(web: PathLike, stations: Sequence[Tuple[str, PathLike, Optional[str]]], say=print) -> Tuple[List[str], List[Tuple[str, str, Optional[str]]]]:
    """``stations``: (label, folder, when it was made).  Returns (the labels that go live, [(label, why, made)] that wait)."""
    from . import gates
    live, held, notes = [], [], {}
    public = {str(p.get("id")): p for p in _read(Path(web) / "panos.json").get("panos") or []}
    for label, folder, made in stations:
        verdict, why = ask(folder, label)
        if verdict == gates.FAIL and approved(web, label, made):
            say(f"######## {label}: goes live by name although a check fails - {why}")
        elif verdict == gates.FAIL:
            now = f"the public version of {public[label].get('published') or 'an unknown day'} stays; {ask_public(web, public[label], folder)}" if label in public \
                else "it has no public version"
            held.append((label, f"{why}; {now}", made))
            say(f"######## {label}: NOT public - {why}; {now}; to look at: {REVIEW_URL.format(label=label)}")
            continue
        elif verdict != gates.PASS or why.count("look at"):
            say(f"######## {label}: goes live - {why}; on the list to look at")
            notes[label] = (why, made)
        notes.setdefault(label, None)
        live.append(label)
    note_look(web, notes)
    return live, held


def put(web: PathLike, held: Sequence[Tuple[str, str, Optional[str]]], doc: Dict[str, Any], files: PathLike, upload_one=None) -> List[str]:
    """The entries of ``held`` in ``doc`` (:func:`rover_photogrammetry.ibr.web.publish` into a folder of its own) to the review list.  ``files``: the
    folder with their pictures; ``upload_one(label, entry)`` puts them on the dataset and returns the entry with its addresses,
    else they are copied to ``web/review/panos``.  Returns the labels that could not be put there."""
    import shutil
    from .hf import refs, rewrite
    entries = {str(p.get("id")): p for p in doc.get("panos") or [] if not p.get("welcome")}
    bad = []
    for label, why, made in held:
        e = entries.get(label)
        if e is None:
            bad.append(label)
            continue
        try:
            if upload_one is not None:
                e = upload_one(label, e)
            else:
                dst = Path(web) / "review" / "panos"
                dst.mkdir(parents=True, exist_ok=True)
                for r in refs(e):
                    shutil.copy2(Path(files) / r[6:], dst / r[6:])
                e = rewrite(e, {r: f"review/{r}" for r in refs(e)})
            add(web, e, why, made)
        except Exception as ex:                                  # noqa: BLE001 - the public list is not touched either way
            log.warning("review: %s could not be put on the review list (%s: %s)", label, type(ex).__name__, ex)
            bad.append(label)
    return bad


def approve(web: PathLike, label: str) -> Dict[str, Any]:
    """The waiting version of ``label`` goes live: its entry takes the place of the public one, as it is.  The approval is noted, so
    that a publish of the same version does not hold it again."""
    from .stations_file import write_index
    w = Path(web)
    e = waiting(w).get(label)
    if e is None:
        raise KeyError(f"{label} does not wait: {', '.join(sorted(waiting(w))) or 'nothing does'}")
    e = {k: v for k, v in e.items() if k not in ("review", "note")}
    doc = _read(w / "panos.json") or {"panos": []}
    if not isinstance(doc.get("panos"), list):
        raise ValueError(f"{w / 'panos.json'} is not a list of stations")
    first = [p for p in doc["panos"] if p.get("welcome")]
    rest = {str(p.get("id")): p for p in doc["panos"] if not p.get("welcome")}
    rest[label] = e
    rec = _read(w / APPROVED_FILE)
    rec.setdefault("approved", {})[label] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (w / APPROVED_FILE).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    write_index(w, dict(doc, panos=first + [rest[k] for k in sorted(rest)]))
    drop(w, [label])
    return e


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    from . import web as W
    ap = argparse.ArgumentParser(prog="python -m rover_photogrammetry.ibr.review", description="Stations whose new version failed a check and waits, and "
                                 "public ones that somebody should look at.")
    ap.add_argument("do", choices=("list", "approve", "seen"))
    ap.add_argument("labels", nargs="*", metavar="STATION")
    ap.add_argument("--web", default=None, metavar="DIR", help="the viewer's folder (default: where single-sites --upload publishes)")
    ap.add_argument("--upload", action="store_true", help="approve, seen: push the changed lists to the viewer's repository")
    a = ap.parse_args(argv)
    web = Path(a.web) if a.web else W.viewer_dir()
    if a.do == "list":
        w = waiting(web)
        for k in sorted(w):
            r = w[k].get("review") or {}
            print(f"{k}: since {r.get('since')} - {r.get('why')}  {REVIEW_URL.format(label=k)}")
        print(f"{len(w)} waiting in {web / REVIEW_FILE}")
        look = to_look_at(web)
        for k in sorted(look):
            print(f"{k}: public since {look[k].get('since')}, to look at - {look[k].get('why')}  {REVIEW_URL.replace('?index=review.json', '').format(label=k)}")
        print(f"{len(look)} public ones to look at")
        return 0
    if not a.labels:
        ap.error(f"{a.do}: name the stations")
    if a.do == "seen":
        unknown = sorted(set(a.labels) - set(to_look_at(web)))
        if unknown:
            print(f"NOT on the list to look at: {', '.join(unknown)}")
            return 1
        note_look(web, {k: None for k in a.labels})
        print(f"{', '.join(a.labels)}: looked at")
    for k in a.labels if a.do == "approve" else ():
        try:
            approve(web, k)
        except (KeyError, ValueError) as e:
            print(f"NOT approved: {e.args[0]}")
            return 1
        print(f"{k}: public now")
    if a.upload:
        r = W.upload(web, a.labels)
        print(("uploaded: " if r["ok"] else "NOT uploaded: ") + r["message"])
        return 0 if r["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
