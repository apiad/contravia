"""The stream's trees: the woods of a node, grown from its cover and the same on every visit."""

from datetime import date

import numpy as np

from contravia.stream.ctr import Writer
from contravia.forest import Stand
from contravia.stream.forest import Forest, _prepare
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


def test_meadow_has_fewer_trees_and_more_grass_than_wood(tmp_path):
    with_wood = Terrain(island(tmp_path), cell=200.0)
    forest = Forest(None, with_wood, day=date(2026, 11, 30), workers=1)
    try:
        wood = forest.rows(0, 1, 1)
        meadow = forest.rows(0, 4, 4)
        assert 0 < len(meadow) < len(wood) / 3
        assert len(forest._grass((0, 4, 4), None)) > len(forest._grass((0, 1, 1), None))
    finally:
        forest.close()
        with_wood.close()


def test_vegetation_batches_share_meshes_and_select_lods(tmp_path):
    terrain = Terrain(island(tmp_path), cell=200.0)
    forest = Forest(None, terrain, day=date(2026, 11, 30), workers=1)
    try:
        stand = Stand(forest.rows(0, 1, 1), date(2026, 11, 30))
        grass = forest._grass((0, 1, 1), None)
        eye = stand.pos[0] + (0, 3, 0)
        near, lod, _, patches = _prepare((stand, grass), eye, None, None, None)
        far, far_lod, _, no_patches = _prepare((stand, grass), eye + (500, 0, 0), None, None, None)
        assert lod[0] == 0 and np.all(far_lod == 2)
        assert patches.any() and not no_patches.any()
        assert ("grass",) in near and ("grass",) not in far
        assert any(key[0] == "leaf" for key in near) and not any(key[0] == "leaf" for key in far)
        repeated, *_ = _prepare((stand, grass), eye, None, None, None)
        for key, batch in near.items():
            assert batch.geometry is repeated[key].geometry
            assert np.isfinite(batch.pos).all()
            if key[0] == "tree":
                assert np.array_equal(batch.pos, stand.pos[batch.ids])
                if batch.tint is None:
                    assert batch.tile[0] in ("frond", "spray")
                    assert batch.geometry["uvs"].shape[1] == 2
                else:
                    assert batch.tint.shape == batch.pos.shape
        wood = np.concatenate([b.ids for key, b in near.items() if key[-1] == "wood"])
        assert np.array_equal(np.sort(wood), np.arange(len(stand.t)))
        assert all(b.tile is None for b in far.values())
        assert sum(len(b.ids) for b in far.values()) == len(stand.t)
        assert all(key[-1] == "wood" for key in far)
    finally:
        forest.close()
        terrain.close()


def test_textured_crowns_keep_seasons_and_tree_contact():
    from PIL import Image

    from contravia.forest import linear
    from contravia.stream import canopy

    tint = np.array([.18, .4, .15])
    tone = np.array([0., .5, 1.])
    encoded = linear(tint[None, :] * (.85 + .3*tone[:, None]))
    assert np.all(canopy.palette(encoded, tone) == np.rint(tint*255))
    for species, tile in (("laurel", "spray"), ("palma", "frond")):
        with Image.open(canopy.TILES / (tile+".png")) as photo:
            mask = np.asarray(photo)[:, :, 3] >= 128
        assert .1 < mask.mean() < .9
        for level in (0, 1):
            assert not canopy.crowns(species, level, "bare", 0)
            leaf = canopy.crowns(species, level, "full", 0)["leaf"]
            assert leaf["uvs"].min() == 0 and leaf["uvs"].max() == 1
            assert np.isfinite(leaf["positions"][leaf["indices"]]).all()
        trunk = canopy.wood(species, "full", 0)["wood"]
        assert trunk["positions"][:, 1].min() < 0


def test_distant_mesh_preserves_silhouette_and_seasonal_pigments():
    from contravia.forest import linear
    from contravia.rules.treegrammar import meshes
    from contravia.stream import canopy

    leaf, accent = (52, 94, 39), (185, 74, 22)
    parts = meshes("almendro", 2, "full", 0)
    tree = canopy.distant("almendro", "full", leaf, accent)
    vertices = 0
    for part, geo in parts.items():
        end = vertices + len(geo["positions"])
        assert np.array_equal(tree["positions"][vertices:end], geo["positions"])
        target = linear(geo["colors"])
        if part != "wood":
            target *= linear(np.array(leaf if part == "leaf" else accent) / 255)
        assert np.allclose(linear(tree["colors"][vertices:end]), target, atol=1e-6)
        vertices = end
    assert len(tree["indices"]) == sum(len(geo["indices"]) for geo in parts.values())
