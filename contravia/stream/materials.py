"""Materials for the close terrain, its banks and the open sea."""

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


def ground_material(engine):
    """Four tileable scans in one mipmapped array, shared by every terrain node."""
    from importlib.resources import files

    from manifoldx.resources import StandardMaterial
    from manifoldx.textures import texture_array, write_layer

    with files("contravia.stream").joinpath("ground_tiles.npz").open("rb") as source, np.load(source) as pack:
        levels = [pack[key] for key in sorted(pack.files, key=int, reverse=True)]
    count, size = levels[0].shape[:2]
    tiles = texture_array(engine, count, size)
    for layer in range(count):
        write_layer(engine, tiles, layer, [level[layer] for level in levels])
    return StandardMaterial("#ffffff", roughness=0.95, vertex_colors=True, faded=True, baked=tiles)


def ground_weights(codes, field, x, z):
    """Linear weights for litter, grass, mud and sand. Underwater and rock retain the mesh colour."""
    from contravia.rules import shore

    forest = np.isin(codes, (10, 95))
    grass = np.isin(codes, (20, 30, 40, 90, 100))
    weights = np.zeros((len(codes), 4), np.float32)
    weights[:, 0] = forest
    weights[:, 1] = grass
    if field is not None:
        d = field.sample(field.d, x, z)
        kind = field.sample(field.w, x, z)
        land = sum(kind[:, i] * shore.smooth(a, b, d) for i, (a, b) in enumerate(shore.BAND))
        weights *= land[:, None]
        exposed = (1 - land) * shore.smooth(-0.2, 0.6, d)
        weights[:, 2] = exposed * (kind[:, shore.BANK] + kind[:, shore.MANGROVE])
        weights[:, 3] = exposed * kind[:, shore.BEACH]
    return weights
