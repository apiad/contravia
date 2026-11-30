"""What the streaming ground is drawn with: the sea, and the material the ground's vertices ask for.

The tone of a vertex is not here: `stream.cover` mixes the two classes its cell carries and hands the
ground's mottled surface to the material. The material is manifoldx's `StandardMaterial` with
`detail=True`, which draws grass, soil and tufts up close and fades to the flat tone with distance, the
same detail the game's cells use. A cell with no class falls back to the game's ground tone.

The sea is the game's open water (`manifoldx.resources.SeaMaterial`) as one large plane at the water
level: ripples, the sky in it and the sun's glitter. A manifoldx without it still draws the plane, flat
and blue, so the app never depends on the shader being there.
"""

from __future__ import annotations

import numpy as np

from contravia.rules.ground import WATER_Y

SEA_COLOUR = (0.03, 0.14, 0.22)  # the deep tone the old game's sea uses
SEA_SIZE = 4_000_000.0  # metres a side: past the horizon from the map's highest camera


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
