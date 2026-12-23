#!/usr/bin/env python3
"""Verified world-frame arena coordinate map for the 9 m x 5 m Caterpillar arena.

Every value below is taken directly from the existing simulation assets, not
invented:

* ``worlds/arena.sdf`` (sand_terrain, arena_walls, rover initial pose, ArUco props)
* ``scripts/generate_arena_meshes.py`` (zone tints, painted boundary lines, craters)
* ``scripts/mission_state_machine.py`` (zone markers, berm target, zone entry tests)
* ``CAC 2027 PS Updated.pdf`` page 2 (arena diagram and berm midpoint)

Coordinate frame: ``world``, right-handed, +Z up. Origin (0, 0, 0) is the
south-west corner of the sand bed on the hall floor; nominal sand surface is
z = 0.30 m. +X runs along the 9 m length toward the Excavation Zone, +Y along
the 5 m width toward the north Starting Zone wall.

Mission order: STARTING ZONE -> EXCAVATION ZONE -> CONSTRUCTION ZONE.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


ARENA_LENGTH_X_M = 9.0
ARENA_WIDTH_Y_M = 5.0
SAND_SURFACE_Z_M = 0.30


@dataclass(frozen=True)
class Zone:
    """Axis-aligned region in the ``world`` XY plane (metres, inclusive bounds)."""

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def center(self) -> Tuple[float, float]:
        return (0.5 * (self.x_min + self.x_max), 0.5 * (self.y_min + self.y_max))

    @property
    def size(self) -> Tuple[float, float]:
        return (self.x_max - self.x_min, self.y_max - self.y_min)

    def contains(self, x: float, y: float) -> bool:
        return (self.x_min <= x <= self.x_max) and (self.y_min <= y <= self.y_max)


# Verified from generate_arena_meshes.py:410-436 and mission_state_machine.py:1115-1120.
STARTING_ZONE = Zone("starting", 0.0, 2.0, 1.5, 5.0)
CONSTRUCTION_ZONE = Zone("construction", 0.0, 2.0, 0.0, 1.5)
OBSTACLE_ZONE = Zone("obstacle", 2.0, 7.5, 0.0, 5.0)
# Excavation occupies the entire 5 m end section of the 9 m arena (1.5 m x 5.0 m).
EXCAVATION_ZONE = Zone("excavation", 7.5, 9.0, 0.0, 5.0)

ZONES: Tuple[Zone, ...] = (
    STARTING_ZONE,
    CONSTRUCTION_ZONE,
    OBSTACLE_ZONE,
    EXCAVATION_ZONE,
)
MISSION_ORDER: Tuple[str, ...] = ("starting", "excavation", "construction")

# Verified from worlds/arena.sdf:356 and state_estimator.py:79-81.
INITIAL_ROVER_X_M = 1.00
INITIAL_ROVER_Y_M = 3.25
INITIAL_ROVER_YAW_RAD = 0.0
INITIAL_ROVER_POSE = (INITIAL_ROVER_X_M, INITIAL_ROVER_Y_M, INITIAL_ROVER_YAW_RAD)

# Verified from mission_state_machine.py:49-51, 71-72, 1118 and PDF page 2.
BERM_CENTER_XY: Tuple[float, float] = (1.00, 0.75)
BERM_SIZE_XY: Tuple[float, float] = (1.25, 0.90)

# Verified zone transition boundaries.
STARTING_CONSTRUCTION_SPLIT_Y_M = 1.50
WEST_OBSTACLE_BOUNDARY_X_M = 2.00
EXCAVATION_BOUNDARY_X_M = 7.50

# Predefined destination coordinates used by the existing mission executive
# (mission_state_machine.py:703-715, 71-72). Both lie inside their verified zones.
EXCAVATION_DESTINATION_XY: Tuple[float, float] = (7.62, 3.10)
CONSTRUCTION_DESTINATION_XY: Tuple[float, float] = BERM_CENTER_XY

# Safety margins already used by obstacle_gap_mapper.py (kept here as verified
# derived values so zone-dependent logic shares one coordinate definition).
CRATER_EXCLUSION_WEST_X_MAX_M = 2.10
CRATER_EXCLUSION_EAST_X_MIN_M = 7.45
CLEAN_EXCAVATION_X_RANGE_M: Tuple[float, float] = (7.45, 8.80)


def in_starting_zone(x: float, y: float) -> bool:
    return STARTING_ZONE.contains(x, y)


def in_excavation_zone(x: float, y: float) -> bool:
    return EXCAVATION_ZONE.contains(x, y)


def in_construction_zone(x: float, y: float) -> bool:
    return CONSTRUCTION_ZONE.contains(x, y)


def in_obstacle_zone(x: float, y: float) -> bool:
    return OBSTACLE_ZONE.contains(x, y)


def which_zone(x: float, y: float) -> Optional[str]:
    """Return the name of the zone containing (x, y), or None outside the arena."""
    for zone in ZONES:
        if zone.contains(x, y):
            return zone.name
    return None


def next_mission_zone(current: str) -> Optional[str]:
    """Return the next zone in STARTING -> EXCAVATION -> CONSTRUCTION order."""
    try:
        idx = MISSION_ORDER.index(current)
    except ValueError:
        return None
    return MISSION_ORDER[idx + 1] if idx + 1 < len(MISSION_ORDER) else None
