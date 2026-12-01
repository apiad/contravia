"""Materials for the close terrain, its banks and the open sea."""

from __future__ import annotations

import numpy as np

from contravia.rules.ground import WATER_Y

SEA_COLOUR = (0.03, 0.14, 0.22)  # the deep tone the old game's sea uses
SEA_SIZE = 4_000_000.0  # metres a side: past the horizon from the map's highest camera


def sea_mesh(half: float = SEA_SIZE / 2, y: float = WATER_Y) -> dict:
    """A square of sea facing +Y, centred on the origin, its corners `half` metres out."""
    positions = np.array([[-half, y, -half], [half, y, -half], [half, y, half], [-half, y, half]], np.float32)
    from manifoldx.resources import SURFACE_WATER

    return {"positions": positions, "normals": np.tile(np.float32([0, 1, 0]), (4, 1)),
            "colors": np.tile(np.float32(SEA_COLOUR), (4, 1)), "surfaces": np.full(4, SURFACE_WATER, np.int32),
            "facade": np.tile(np.float32([0.8, 0.6, 100, 1]), (4, 1)),
            "indices": np.array([0, 2, 1, 0, 3, 2], np.uint32)}


def ground_material(engine):
    """Four tileable scans in one mipmapped array, shared by every terrain node."""
    from manifoldx.resources import StandardMaterial
    from manifoldx.textures import texture_array

    tiles = texture_array(engine, 9, 512)
    return StandardMaterial("#ffffff", roughness=0.95, vertex_colors=True, faded=True, baked=tiles)


def street_material():
    """Use the vertex-color pipeline without the ground's texture array."""
    from manifoldx.resources import StandardMaterial

    return StandardMaterial("#ffffff", roughness=0.95, vertex_colors=True)


def upload_ground_tiles(engine, tiles):
    """Upload once after the device opens, including on the Python backend."""
    from importlib.resources import files

    from manifoldx.textures import write_layer

    with files("contravia.stream").joinpath("ground_tiles.npz").open("rb") as source, np.load(source) as pack:
        levels = [pack[key] for key in sorted(pack.files, key=int, reverse=True)]
    for layer in range(levels[0].shape[0]):
        write_layer(engine, tiles, layer, [level[layer] for level in levels])
    with files("contravia.stream").joinpath("water_normals.npz").open("rb") as source, np.load(source) as pack:
        write_layer(engine, tiles, 8, [pack[key] for key in sorted(pack.files, key=int, reverse=True)])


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
