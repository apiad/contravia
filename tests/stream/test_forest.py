"""The stream's trees: the woods of a node, grown from its cover and the same on every visit."""

from datetime import date

import numpy as np

from contravia.forest import Stand
from contravia.stream.ctr import Writer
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


class _RecordingNative:
    """A native graphics stand-in that records streamed instance publication and transitions."""

    def __init__(self):
        self.published = {}
        self.transitions = []
        self.removed = []
        self.results = {}
        self.hidden = []
        self.discarded = []

    def stream_instances(self, identity, version, mesh, material, anchor, transforms, layer, tint,
                         initial_fade=None):
        self.published[(identity, version)] = {
            "rows": len(transforms) // 10, "initial_fade": initial_fade}
        return True

    def stream_result(self, version):
        return self.results.pop(version, None)

    def stream_transition(self, receipt, incoming, outgoing, duration):
        self.transitions.append((receipt, tuple(incoming), tuple(outgoing), duration))
        return True

    def stream_remove(self, identity, version):
        self.removed.append((identity, version))
        return True

    def stream_cancel(self, identity, version):
        return True

    def stream_hide(self, identity, version):
        self.hidden.append((identity, version))

    def stream_discard_results(self, versions):
        self.discarded.extend(versions)


class _FakeEngine:
    """Only what Forest's native publication path asks of an engine."""

    def __init__(self):
        import itertools
        from types import SimpleNamespace

        self._graphics = _RecordingNative()
        self._cell_versions = itertools.count(1)
        self.camera = SimpleNamespace(layers=None)

    def _register_component(self, component):
        self.registered = component

    def _mesh(self, geometry):
        return geometry

    def _material(self, material):
        return material


def test_native_streamed_vegetation_fades_in_crossfades_and_holds_coverage():
    from contravia.stream.forest import FADE_SECONDS, Batch, Forest, Plot

    engine = _FakeEngine()
    forest = Forest(engine, terrain=None, day=date(2026, 11, 30), workers=1)
    node = (0, 0, 0)

    def batch(ids, row):
        return Batch(np.asarray(ids), {"row": row}, np.zeros((len(ids), 3)),
                     native_rows=((0.0, 0.0, 0.0), [0.0] * (10 * len(ids)), None))

    def step():
        forest._step_native([node])

    try:
        assert forest.material.faded and forest.grass_material.faded
        assert engine.registered.__name__ == "Fade"

        plot = forest.plots[node] = Plot()
        plot.plants = (None, np.empty((0, 3)))
        plot.batches = {("tree", "old"): batch([0, 1], "old")}
        step()
        first = next(iter(plot.pending.values()))
        assert engine._graphics.published[(first[1], first[2])]["initial_fade"] == 0.0
        assert first[1][2] == first[2]  # the identity carries its own version

        engine._graphics.results[first[2]] = True
        step()
        receipt, incoming, outgoing, duration = engine._graphics.transitions[-1]
        assert duration == FADE_SECONDS and incoming == ((first[1], first[2]),) and outgoing == ()
        assert set(plot.live) == {("tree", "old")}
        engine._graphics.results[receipt] = True
        step()
        assert plot.transition is None

        # A LOD swap keeps the old group resident until the new group is acknowledged.
        plot.batches = {("tree", "new"): batch([0], "new")}
        step()
        new = plot.pending[("tree", "new")]
        assert ("tree", "old") in plot.live
        engine._graphics.results[new[2]] = True
        step()
        receipt, incoming, outgoing, duration = engine._graphics.transitions[-1]
        assert incoming == ((new[1], new[2]),) and outgoing == ((first[1], first[2]),)
        assert ("tree", "new") in plot.live and ("tree", "old") not in plot.live
        assert (first[1], first[2]) not in engine._graphics.removed

        # The old group is only removed after the complementary fade completes.
        engine._graphics.results[receipt] = True
        step()
        assert (first[1], first[2]) in engine._graphics.removed

        # A reversal during a fade queues the opposite transition behind it.
        plot.batches = {("tree", "old"): batch([0, 1], "old")}
        step()
        back = plot.pending[("tree", "old")]
        engine._graphics.results[back[2]] = True
        step()
        pending_receipt, incoming, outgoing, _ = engine._graphics.transitions[-1]
        assert incoming == ((back[1], back[2]),) and outgoing == ((new[1], new[2]),)
        assert plot.transition is not None
        step()  # still fading: nothing new is admitted
        assert len(engine._graphics.transitions) == 3
        engine._graphics.results[pending_receipt] = True
        step()
        assert (new[1], new[2]) in engine._graphics.removed

        # Retiring the node fades its remaining coverage out before removal.
        plot.wanted = False
        step()
        receipt, incoming, outgoing, _ = engine._graphics.transitions[-1]
        assert incoming == () and outgoing == ((back[1], back[2]),)
        engine._graphics.results[receipt] = True
        step()
        assert (back[1], back[2]) in engine._graphics.removed
        assert node not in forest.plots
    finally:
        forest.close()
