"""What the streaming ground is drawn with: one flat tone per cover class, and the sea.

Slice 1 keeps the far colours cheap: each vertex takes the tone of the WorldCover class under it, from
the same palette the map paints its summaries with (`rules.cover`), until slice 2 brings the materials
and the trees. A cell with no class, or the sea, falls back to the game's ground tone.

The sea is the game's open water (`manifoldx.resources.SeaMaterial`) as one large plane at the water
level: ripples, the sky in it and the sun's glitter. A manifoldx without it still draws the plane, flat
and blue, so the app never depends on the shader being there.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from contravia.cover import CLASSES
from contravia.rules.cover import palette
from contravia.rules.ground import GROUND, WATER_Y

SEA_COLOUR = (0.03, 0.14, 0.22)  # the deep tone the old game's sea uses
SEA_SIZE = 4_000_000.0  # metres a side: past the horizon from the map's highest camera


def tone_table(when: datetime | None = None) -> np.ndarray:
    """(256, 3) float32: the tone of each WorldCover code, and the ground's for 0 and every other code."""
    table = np.zeros((256, 3), np.float32)
    table[:] = np.asarray(GROUND, np.float32)
    table[np.asarray(CLASSES, np.int64)] = np.asarray(palette(when or datetime.now()), np.float32)
    return table


def sea_mesh(half: float = SEA_SIZE / 2, y: float = WATER_Y) -> dict:
    """A square of sea facing +Y, centred on the origin, its corners `half` metres out."""
    positions = np.array([[-half, y, -half], [half, y, -half], [half, y, half], [-half, y, half]], np.float32)
    return {"positions": positions, "normals": np.tile(np.float32([0, 1, 0]), (4, 1)),
            "indices": np.array([0, 2, 1, 0, 3, 2], np.uint32)}


def sea_material():
    """The game's water, or a flat blue when this manifoldx has no sea shader."""
    from manifoldx.resources import StandardMaterial

    try:
        from manifoldx.resources import SeaMaterial
    except ImportError:
        return StandardMaterial("#0b2438", roughness=0.2)
    return SeaMaterial(color=SEA_COLOUR)
