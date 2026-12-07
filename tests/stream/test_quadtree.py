"""Visible terrain survives missing uploads and moves through adjacent levels."""

import gc
import weakref
from types import SimpleNamespace

import numpy as np

from contravia.stream.quadtree import StreetStreamer, TerrainStreamer


def streamer():
    s = object.__new__(TerrainStreamer)
    s.levels, s.cell, s.origin, s.root_fallback, s.focus_radius = 6, 200., (0., 0.), True, 600.
    s.exists = lambda *_: True
    s.error = lambda level: 2**level
    camera = SimpleNamespace(fov=60., position=np.array([0., 1000., 0.]), target=np.zeros(3))
    s.engine = SimpleNamespace(h=720, w=1280, camera=camera)
    s._ready, s._kids, s._drawn, s._fading = {}, {}, {}, {}
    s._on_gpu = s._ready.__contains__
    return s


def plan(s, target):
    s._selected = set(target)
    return s._plan(list(target), 100., 100., 1000.)[:2]


def test_cut_plan_releases_its_working_sets_without_cyclic_gc():
    s = streamer()
    root = (6, 0, 0)
    s._drawn[root] = s._ready[root] = object()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        show, _ = plan(s, (root,))
        assert show == {root}
        cut = weakref.ref(show)
        del show
        assert cut() is None
    finally:
        if was_enabled:
            gc.enable()


def test_coarse_cache_prioritizes_expensive_spares_within_the_byte_budget(monkeypatch):
    from contravia.stream import quadtree

    monkeypatch.setattr(quadtree, "COARSE_CACHE_BYTES", 8)
    terrain = streamer()
    expensive, oversized, cheap, visible = ((4, a, 0) for a in range(4))

    def cell(size, milliseconds):
        mesh = SimpleNamespace(geo={"positions": np.empty(size, dtype=np.uint8)}, vbytes=None, ibytes=None)
        return SimpleNamespace(parts=((mesh, 0),), prepare_ms=milliseconds)

    terrain._ready.update({expensive: cell(8, 2000), oversized: cell(9, 3000),
                           cheap: cell(8, 10), visible: cell(8, 2000)})
    terrain._touch_coarse_cache({visible})
    assert list(terrain._ready) == [oversized, cheap, visible, expensive]


def test_coarsening_keeps_visible_detail_when_another_branch_is_missing():
    s = streamer()
    old, root = (3, 0, 0), (6, 0, 0)
    near, elsewhere = (4, 0, 0), (4, 2, 0)
    s._drawn[old] = s._ready[old] = object()
    s._ready[root] = object()
    show, wanted = plan(s, (near, elsewhere))
    assert show == {old}
    assert near in wanted
    s._ready[near] = object()
    assert plan(s, (near, elsewhere))[0] == {near}


def test_only_one_level_changes_during_each_fade_in_either_direction():
    s = streamer()
    root = (6, 0, 0)
    children = set(s._children(root))
    grandchildren = {n for c in children for n in s._children(c)}
    s._ready.update(dict.fromkeys({root} | children | grandchildren, object()))
    s._drawn[root] = object()
    assert plan(s, grandchildren)[0] == children
    s._drawn = dict.fromkeys(children, object())
    s._fading[root] = (object(), 0, True)
    assert plan(s, grandchildren)[0] == children
    s._fading.clear()
    assert plan(s, grandchildren)[0] == grandchildren
    s._drawn = dict.fromkeys(grandchildren, object())
    assert plan(s, (root,))[0] == children
    s._drawn = dict.fromkeys(children, object())
    s._fading[next(iter(grandchildren))] = (object(), 0, True)
    assert plan(s, (root,))[0] == children
    s._fading.clear()
    assert plan(s, (root,))[0] == {root}


def test_cold_streets_prioritize_selected_edge_neighbors():
    terrain = streamer()
    roads = object.__new__(StreetStreamer)
    roads.cell, roads.origin = terrain.cell, terrain.origin
    focus = (0, 7, 7)
    edge = (0, 7, 8)
    diagonal = (0, 8, 8)
    coarse = (1, 4, 3)
    plan(terrain, (focus, coarse, edge, diagonal))
    assert terrain.street_prefetch[:2] == (focus, edge)
    roads._terrain_cut = {focus, coarse}
    roads._prefetch = terrain.street_prefetch
    roads._priority = terrain.street_focus
    roads._show_cut = True
    roads.ready = lambda node: node == focus
    selected = list(dict.fromkeys([focus, coarse, edge, diagonal, *roads._prefetch]))
    show, wanted, _ = roads._plan(selected, 1400., 1400., 5.)
    assert show == {focus}
    assert wanted[:2] == [edge, coarse]


def test_cold_local_cut_publishes_matched_cover_before_fine_streets():
    terrain = streamer()
    focus, neighbor = (0, 7, 7), (0, 6, 7)
    local, parent = (focus, neighbor), (1, 3, 3)
    terrain._ready.update(dict.fromkeys(local, object()))
    drawn = set()
    terrain._streets = SimpleNamespace(opaque=lambda nodes: set(nodes) <= drawn)

    show, wanted = plan(terrain, local)
    assert show == set()
    assert wanted[0] == parent
    assert terrain.street_prefetch[:3] == (parent, *local)
    assert terrain.street_focus is None and terrain._street_blocked

    terrain._ready[parent] = object()
    assert plan(terrain, local)[0] == set()
    assert terrain.street_startup == (parent,)

    drawn.add(parent)
    assert plan(terrain, local)[0] == {parent}
