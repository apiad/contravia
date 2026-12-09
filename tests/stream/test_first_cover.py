from types import SimpleNamespace

import numpy as np
from manifoldx.streaming import MeshData

from contravia.rules.ground import SEA, WATER_Y
from contravia.stream import first_cover
from contravia.stream.first_cover import FirstMapCover
from contravia.stream.sea import SeaStream


def test_map_cover_keeps_coast_faces_below_detail(monkeypatch):
    node = (7, 11, 2)
    mesh = MeshData(
        np.array([[0., 8., 2.], [3., 9., 4.], [5., 7., 6.]]),
        np.array([[0., 1., 0.]] * 3), np.ones((3, 3)), np.array([0, 1, 2]),
    )
    monkeypatch.setattr(first_cover, "_tiles", lambda *_: [node])
    monkeypatch.setattr(first_cover, "metres_per_pixel", lambda *_: 1.0)
    terrain = SimpleNamespace(mesh=lambda *_, **_options: mesh)

    ((_, ground),) = first_cover._build(terrain, None, (1920, 1080), True, None, None, map_only=True)[node]

    np.testing.assert_array_equal(ground["positions"][:, (0, 2)], mesh.positions[:, (0, 2)])
    np.testing.assert_array_equal(ground["indices"], mesh.indices)
    assert np.all((WATER_Y < ground["positions"][:, 1]) & (ground["positions"][:, 1] < SEA))
    np.testing.assert_array_equal(mesh.positions[:, 1], [8., 9., 7.])


def test_first_cover_publishes_the_aperture_and_geometry_together():
    cover = object.__new__(FirstMapCover)
    land = (2, 1, 2)
    old_sea, new_sea = ((4, 0, 0, 0), 10), ((4, 0, 0, 1), 11)
    ready = set()
    transitions = []
    accepted = []

    def transition(*args):
        transitions.append(args)
        return True

    cover.engine = SimpleNamespace(_cell_versions=iter([22]))
    cover.graphics = SimpleNamespace(stream_result=lambda version: version in ready,
                                     stream_transition=transition)
    cover.patches = {}
    cover.road_material = None
    cover.pending = {12}
    cover.live = {land: (12, ())}
    cover.closed = cover.visible = False
    cover.priming = True
    cover.transition = None
    cover.centre = (30, 40)
    water_ready = False
    sea = SimpleNamespace(stage_aperture=lambda *_: ((new_sea,), (old_sea,)) if water_ready else None,
                          accept_aperture=lambda: accepted.append(new_sea))

    cover.reveal(None, sea)
    ready.add(12)
    cover.reveal(None, sea)
    assert transitions == []
    water_ready = True
    cover.reveal(None, sea)
    assert transitions == [(22, [((id(cover), *land), 12), new_sea], (old_sea,), 0.0)]
    assert not cover.visible
    ready.add(22)
    cover.reveal(None, sea)
    assert cover.visible and accepted == [new_sea]


def test_initial_driving_cover_only_publishes_for_a_real_aperture():
    cover = object.__new__(FirstMapCover)
    cover.closed = cover.visible = cover.entered = False
    cover.transition = None
    cover.priming = True
    cover.centre = (30, 40)
    sea = SimpleNamespace(stage_aperture=lambda *_: ((), ()))
    assert cover.preparing
    cover.reveal(None, sea, driving=True)
    assert not cover.preparing
    assert not cover.entered


def test_sea_stages_an_aperture_with_fade_zero_and_keeps_old_water():
    sea = object.__new__(SeaStream)
    cell = (11, 42, {}, (30, 40))
    commits = []
    ready = set()

    def commit(*args):
        commits.append(args)
        return True

    sea.engine = SimpleNamespace(_material=lambda _: 17)
    sea.graphics = SimpleNamespace(stream_commit=commit, stream_result=lambda version: version in ready)
    sea.cell = 200
    sea.material = object()
    sea.warmup = SimpleNamespace(focus=lambda *_: SimpleNamespace(is_empty=False))
    sea._prepare = lambda _: cell
    sea.location = sea.pending = sea.queued = sea.staged = None
    sea.staged_submitted = sea.staged_ready = False
    sea.live = (10, 41, {}, (0, 0))
    sea.key = (id(sea), 0, 0, 0)
    new_key = (id(sea), 0, 0, 1)

    assert sea.stage_aperture(30, 40) is None
    assert commits == [(new_key, 11, [(42, 17, 0.0, None)], (30, 0.0, 40), [], [], True)]
    ready.add(11)
    assert sea.stage_aperture(30, 40) == (((new_key, 11),), ((sea.key, 10),))
    assert sea.live[0] == 10


def test_first_cover_waits_for_confirmed_terrain_and_streets():
    cover = object.__new__(FirstMapCover)
    tile = (1, 1, 2)
    cover.live = {tile: object()}
    cover._hide = cover.live.pop
    ground = SimpleNamespace(drawn=lambda: {tile}, _results={}, _fade_receipt=None,
                             _ancestors=lambda _: (), _children=lambda _: ())
    street = SimpleNamespace(drawn=lambda: {tile}, _results={tile: 17}, _fade_receipt=None)
    cover.retire_covered(ground, street)
    assert tile in cover.live
    street._results.clear()
    street._fade_receipt = 8
    cover.retire_covered(ground, street)
    assert tile in cover.live
    street._fade_receipt = None
    cover.retire_covered(ground, street)
    assert tile not in cover.live
