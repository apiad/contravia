from types import SimpleNamespace

from contravia.stream.first_cover import FirstMapCover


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
