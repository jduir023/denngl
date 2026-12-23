"""Standalone architectural build-stage visibility rules for DennGL passes."""
from __future__ import annotations

BUILD_STAGES = (
    ("Framing", "framing"),
    ("Sheathing", "sheathing"),
    ("Exterior", "exterior"),
    ("Drywall", "drywall"),
    ("Furnished", "furnished"),
)

_STAGE_RANK = {
    "framing": 0,
    "sheathing": 1,
    "exterior": 2,
    "drywall": 3,
    "furnished": 4,
}

_FRAMING = {
    "joist", "post", "beam", "stud", "plate", "header", "roof_frame",
    "pole", "girt", "hurricane", "tji_flange", "tji_web", "osb_rim",
    "lvl", "footing",
}

_FIXTURES = {
    "cabinet", "appliance", "furniture", "plumb", "stair",
    "tree", "trunk", "shrub", "vehicle", "shape",
}

_STAGE_SPAN = {
    "stud": (0, 0), "plate": (0, 0), "header": (0, 0),
    "roof_frame": (0, 0), "joist": (0, 0), "pole": (0, 0), "girt": (0, 0),
    "hurricane": (0, 0), "tji_flange": (0, 0), "tji_web": (0, 0),
    "osb_rim": (0, 0), "lvl": (0, 0), "footing": (0, 0),
    "beam": (0, 4), "post": (0, 4), "foundation": (0, 4), "ground": (0, 4),
    "porch": (0, 4), "deck_frame": (0, 4), "cover_frame": (0, 4),
    "floor": (0, 4),
    "wall_ext": (1, 4), "roof": (1, 4), "gable": (1, 4),
}


def _stage_allows(mat: str, rank: int, ghost: bool = False, subfloor: bool = True) -> bool:
    if not subfloor and mat == "floor":
        return False
    if ghost and (mat in _FRAMING or (mat.endswith("_up") and mat[:-3] in _FRAMING)):
        return True
    if mat in _FIXTURES:
        lo, hi = 4, 4
    else:
        lo, hi = _STAGE_SPAN.get(mat, (0, 4))
    return lo <= rank <= hi
