"""The stream's trees: the woods of a node, grown from its cover and the same on every visit."""

from datetime import date

import numpy as np

from contravia.stream.ctr import Writer
from contravia.stream.forest import Forest, bake
from contravia.stream.world import Terrain


def island(tmp_path, wood=(2, 6, 2, 6)):
    """A 40 x 40 level-0 grid at 90 m, 30 m high on land, grass with one block of woods."""
    heights = np.full((40, 40), 300, np.int16)
    heights[0, :] = heights[-1, :] = heights[:, 0] = heights[:, -1] = 0  # a rim of sea
    classes = np.where(heights > 0, 30, 0).astype(np.uint8)
    r0, r1, c0, c1 = wood
    classes[r0:r1, c0:c1] = 10
    mips = [heights]
    while len(mips) < 4:
        a = mips[-1]
        r, c = a.shape[0] // 2, a.shape[1] // 2
        mips.append(np.round(a[:2 * r, :2 * c].reshape(r, 2, c, 2).mean(axis=(1, 3))).astype(np.int16))
    cls = [np.where(m > 0, 30, 0).astype(np.uint8) for m in mips]
    cls[0][r0:r1, c0:c1] = 10
    path = tmp_path / "island.ctr"
    Writer((0.0, 0.0), 90.0, mips, cls).run(path, jobs=1)
    return path


def test_a_node_grows_the_same_trees_twice(tmp_path):
    terrain = Terrain(island(tmp_path), cell=200.0)
    try:
        forest = Forest(None, terrain, day=date(2026, 11, 30), workers=1)
        try:
            a = forest.rows(0, 1, 1)
            b = forest.rows(0, 1, 1)
            assert a is not None and b is not None
            assert len(a) == len(b) > 0
            order = np.lexsort((a.xz[:, 1], a.xz[:, 0]))
            want = np.lexsort((b.xz[:, 1], b.xz[:, 0]))
            assert np.allclose(a.xz[order], b.xz[want])
            assert np.array_equal(a.species[order], b.species[want])
            assert np.all(a.y > 0)  # never under the sea
            assert np.all((a.xz[:, 0] >= 200) & (a.xz[:, 0] < 400))
            assert np.all((a.xz[:, 1] >= 200) & (a.xz[:, 1] < 400))
            # four 90 m wood cells at one tree per 150 m2: about 216
            assert 100 < len(a) < 320
        finally:
            forest.close()
    finally:
        terrain.close()


def test_a_node_of_grass_has_no_trees(tmp_path):
    terrain = Terrain(island(tmp_path, wood=(20, 22, 20, 22)), cell=200.0)
    try:
        forest = Forest(None, terrain, day=date(2026, 11, 30), workers=1)
        try:
            assert forest.rows(0, 0, 0) is None
        finally:
            forest.close()
    finally:
        terrain.close()


def test_a_nodes_woods_bake_into_geometries_of_that_node(tmp_path):
    terrain = Terrain(island(tmp_path), cell=200.0)
    try:
        forest = Forest(None, terrain, day=date(2026, 11, 30), workers=1)
        try:
            from contravia.forest import Stand

            stand = Stand(forest.rows(0, 1, 1), date(2026, 11, 30))
            geos, lod = bake(stand, 200.0, 200.0, (300.0, 2.0, 300.0))
            assert geos and len(set(lod.tolist())) == len(set(lod.tolist()))
            for g in geos:
                assert len(g["positions"]) == len(g["normals"]) == len(g["colors"])
                assert g["indices"].max() < len(g["positions"])
                assert np.allclose(np.linalg.norm(g["normals"], axis=1), 1.0, atol=1e-4)
                # relative to the node's corner, within its square plus a crown's reach
                assert g["positions"][:, 0].min() > -30 and g["positions"][:, 0].max() < 230
                assert g["positions"][:, 2].min() > -30 and g["positions"][:, 2].max() < 230
                assert np.all(g["colors"] >= 0) and np.all(g["colors"] <= 1)
        finally:
            forest.close()
    finally:
        terrain.close()
