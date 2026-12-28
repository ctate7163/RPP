"""Steps that another package adds to RPP's work.

RPP goes from the archive's images to an aligned block and its 3D products by itself.  Two places have room for a step that is not RPP's
own; both work without one:

    deck_in_ba    ``f(project_folder, rec=, split=) -> dict``: one more adjustment after the alignment, with the surveyed targets on the rover's
                  deck in it (the setting of that name asks for it; :func:`rover_photogrammetry.pipeline.reconstruct_project`)
    info_map      ``f(png, dtm_files)``: draws the map of the viewer's information page, and beside it a ``.json`` with its extent
                  (:func:`rover_photogrammetry.ibr.web.render_dtm_map`)

RPP imports nobody for them: a package that has such a step adds it before the work starts, ``extra_steps.add("info_map", f)``.  So a fault in
a package that experiments with RPP can never reach RPP itself (``tests/test_layers.py``)."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

PLACES = ("deck_in_ba", "info_map")
_STEPS: Dict[str, Callable[..., Any]] = {}


def add(name: str, step: Optional[Callable[..., Any]]) -> None:
    """Puts ``step`` at one of the :data:`PLACES`; None takes it away again."""
    if name not in PLACES:
        raise KeyError(f"RPP has no place {name!r} for a step of another package: {', '.join(PLACES)}")
    if step is None:
        _STEPS.pop(name, None)
    else:
        _STEPS[name] = step


def get(name: str) -> Optional[Callable[..., Any]]:
    """The step at that place, or None."""
    return _STEPS.get(name)


def need(name: str) -> Callable[..., Any]:
    """The step at that place; an error that says what is missing when nobody has added one."""
    if name not in _STEPS:
        raise ValueError(f"{name} asks for a step that is not part of RPP, and nobody has added it (rover_photogrammetry.extra_steps)")
    return _STEPS[name]
