"""Dimensions reused from the built-island bridge and tunnel sections."""

from contravia.structures import CONCRETE, COPING, DECK, PAINTS, PARAPET, PIER, PIER_EVERY, PIER_FOOT, ROOF, SHADE

CONCRETE_COLOR = PAINTS[CONCRETE]
UNDERSIDE_COLOR = PAINTS[SHADE]
PROFILE_GRADE = 0.18
CLEAR_PIER = 1.5
WALL = 0.30

# Ground-supported approaches merge back into the road's ordinary ground cover.
FILL_MIN_RISE = 0.30
FILL_CLEARANCE = 0.50
FILL_EMBED = 0.50
FILL_SNAP = 0.001
FILL_POINT_GAP = 0.02
FILL_COLOR = (0.32, 0.36, 0.21)
