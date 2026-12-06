"""Verify the mapped building layer through the CLI and per-cell reader."""

import numpy as np
import pytest
import shapely

from contravia.geo import to_latlon
from contravia.stream.building_store import BuildingStore, FILENAME
from contravia.stream.cli import main
from contravia.stream.pack import pack, pack_streets
from tests.stream.test_pack import province


def _write_osm(path):
    nodes, ways = [], []

    def way(ident, points, tags, *, closed=True):
        refs = []
        for x, z in points:
            lat, lon = to_latlon([x, z])
            refs.append(len(nodes) + 1)
            nodes.append(f'<node id="{refs[-1]}" lat="{lat:.8f}" lon="{lon:.8f}"/>')
        if closed:
            refs.append(refs[0])
        refs = "".join(f'<nd ref="{ref}"/>' for ref in refs)
        tags = "".join(f'<tag k="{key}" v="{value}"/>' for key, value in tags.items())
        ways.append(f'<way id="{ident}">{refs}{tags}</way>')

    way(10, [(150, 40), (250, 40), (250, 120), (150, 120)], {"building": "yes"})
    way(11, [(185, 60), (215, 60), (215, 100), (185, 100)], {})
    way(12, [(65, 60), (85, 60), (85, 80), (65, 80)], {})
    way(20, [(320, 40), (345, 40), (345, 100), (320, 100)], {"building": "barn"})
    way(21, [(100, 145), (140, 145), (140, 165), (100, 165)], {"building": "house"})
    way(30, [(120, 0), (120, 190)], {"highway": "residential"}, closed=False)
    way(31, [(335, 0), (335, 150)], {"highway": "primary", "bridge": "yes", "layer": "1"}, closed=False)
    relation = """
      <relation id="10">
        <member type="way" ref="10" role="outer"/>
        <member type="way" ref="11" role="inner"/>
        <member type="way" ref="12" role="outer"/>
        <tag k="type" v="multipolygon"/>
        <tag k="building" v="yes"/>
        <tag k="height" v="40 ft"/>
        <tag k="min_height" v="2 m"/>
      </relation>
    """
    path.write_text(f'<osm version="0.6">{"".join(nodes)}{"".join(ways)}{relation}</osm>')


def test_buildings_cli_preserves_courtyard_and_seam_identity(tmp_path):
    source, base, out, another = (tmp_path / name for name in ("source", "terrain", "out", "second"))
    source.mkdir()
    osm = source / "fixture.osm"
    _write_osm(osm)
    province(source / "la-habana.npz", (0, 0), 30, np.full((20, 20), 11))
    pack(source, base / "island.ctr", step=30, levels=2, jobs=1, verbose=False)
    pack_streets(osm, base, verbose=False)

    with BuildingStore.discover(base) as old:
        assert old.at(0, 0, 0) == ()
    for output in (out, another):
        main(["buildings", "--osm", str(osm), "--data", str(base), "--out", str(output)])
    assert (out / FILENAME).read_bytes() == (another / FILENAME).read_bytes()
    assert not (base / FILENAME).exists()
    assert not list(base.glob("streets.sidewalk-*"))

    with BuildingStore.discover(out) as reader:
        left, right = reader.at(0, 0, 0), reader.at(0, 1, 0)
        assert [row.id for row in left] == ["relation/10", "way/21"]
        assert [row.id for row in right] == ["relation/10", "way/20"]
        record = left[0]
        assert record == right[0]
        assert record.ground_m == 11
        assert record.base_m == 2
        assert record.height_m == pytest.approx(10.192)
        assert len(record.polygons) == 2
        for polygon in record.polygons:
            assert all(ring[0] == ring[-1] for ring in polygon)
            assert shapely.is_ccw(shapely.LinearRing(polygon[0]))
            assert all(not shapely.is_ccw(shapely.LinearRing(hole)) for hole in polygon[1:])
        assert reader.around((195, 70, 205, 90)) == ()
        assert [r.id for r in reader.around((333, 60, 337, 75))] == ["way/20"]
        # The ground road splits way/21, while the elevated deck leaves way/20 in place.
        assert len(left[1].polygons) == 2
        assert reader.around((119, 150, 121, 160)) == ()
        assert [r.id for r in reader.around((101, 150, 103, 160))] == ["way/21"]
