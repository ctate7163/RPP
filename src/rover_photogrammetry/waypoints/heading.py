"""The rover's heading at a stop (1.2.1), from the localization the package ships.

A module of its own: ``waypoints/table.py`` is in the key of every station step, and an added import there would make
every station again (``tests/test_station_keys.py``)."""
from __future__ import annotations

import functools
import json
from typing import Any, Dict, Optional

from .table import _int, _props, snapshot_path, station_alias


@functools.lru_cache(maxsize=4)
def _headings(mission: str = "m2020") -> Dict[tuple, float]:
    out: Dict[tuple, float] = {}
    for f in json.loads(snapshot_path(mission).read_text(encoding="utf-8")).get("features") or []:
        p = _props(f)
        s, d = _int(p, "site"), _int(p, "drive")
        try:
            out[(s, d)] = float(p["yaw"]) % 360.0
        except (KeyError, TypeError, ValueError):
            continue
    return out


def rover_heading_deg(site: Any, drive: Any, mission: str = "m2020") -> Optional[float]:
    """1.2.1: the rover's heading at a stop (degrees from north, clockwise), from the localization the package ships;
    None at a stop without one (between the ends of drives)."""
    try:
        key = (int(site), int(drive))
    except (TypeError, ValueError):
        return None
    h = _headings(mission)
    return h.get(key, h.get(station_alias(*key, mission)) if station_alias(*key, mission) else None)
