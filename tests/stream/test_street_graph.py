"""Street sidecar tests through the public pack and terrain reader."""

import gzip
import json

import numpy as np
import pytest

from contravia.stream.pack import pack, pack_streets
from contravia.stream.street_graph import NAME, StreetGraph
from contravia.stream.world import Terrain
from contravia.street_alignment import Alignment


@pytest.fixture
def roads(tmp_path):
    path = tmp_path / "roads.osm"
    coords = [
        (-82.8, 21.88), (-82.9, 21.88), (-82.7, 21.88), (-82.8, 21.89),
        (-82.8, 21.87), (-82.79, 21.89), (-82.801, 21.877), (-82.8, 21.88),
        (-82.798, 21.878), (-82.799, 21.879), (-82.81, 21.87), (-82.81, 21.89),
    ]
    ways = [
        (10, [2, 1, 3], {"highway": "primary", "lanes": "2", "width": "9 m"}),
        (11, [4, 1], {"highway": "residential", "oneway": "-1"}),
        (12, [1, 5], {"highway": "service", "access": "private"}),
        (13, [1, 6], {"highway": "residential"}),
        (14, [1, 7], {"highway": "residential"}),
        (15, [8, 9, 10, 8], {"highway": "secondary", "junction": "circular"}),
        (16, [11, 12], {"highway": "primary", "bridge": "yes", "layer": "2"}),
        (17, [7, 5], {"highway": "service"}),
    ]
    nodes = "".join(f'<node id="{i}" lon="{lon}" lat="{lat}"/>' for i, (lon, lat) in enumerate(coords, 1))
    streets = []
    for ident, refs, tags in ways:
        nd = "".join(f'<nd ref="{n}"/>' for n in refs)
        props = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
        streets.append(f'<way id="{ident}">{nd}{props}</way>')
    restriction = """
      <relation id="20"><member type="way" ref="13" role="from"/>
        <member type="node" ref="1" role="via"/><member type="way" ref="11" role="to"/>
        <tag k="type" v="restriction"/><tag k="restriction" v="only_right_turn"/>
      </relation>
      <relation id="21"><member type="way" ref="99" role="from"/>
        <member type="node" ref="1" role="via"/><member type="way" ref="11" role="to"/>
        <tag k="type" v="restriction"/><tag k="restriction" v="no_right_turn"/>
      </relation>"""
    path.write_text(f'<osm version="0.6">{nodes}{"".join(streets)}{restriction}</osm>')
    return path


def test_packed_graph_keeps_topology_properties_and_original_direction(tmp_path, roads):
    pack_streets(roads, tmp_path)
    path = tmp_path / NAME
    g = StreetGraph(path)
    pack_streets(roads, tmp_path / "second")
    assert path.read_bytes() == (tmp_path / "second" / NAME).read_bytes()
    assert len(g.nodes["1"]["mouths"]) == 6
    assert g.nodes["1"]["xz"] == g.nodes["8"]["xz"]
    assert g.nodes["8"]["mouths"] != g.nodes["1"]["mouths"]
    ring = g.edge("15/8/8/0")
    assert ring["osm_nodes"] == ["8", "9", "10", "8"]
    assert g.profile("15/8/8/0")["backward"] is False
    assert g.profile("16/11/12/0")["layer"] == 2
    private = g.profile("12/1/5/0")
    assert private["motor_access"] == "private" and not private["general_access"]
    assert private["width_source"] == "inferred" and private["lanes_osm"] is None
    primary = g.profile("10/2/1/0")
    assert (primary["width_m"], primary["width_source"], primary["lanes_osm"]) == (9, "osm", 2)
    only, unresolved = g.turn_rules
    assert only["effect"] == "only" and only["arrival"] < 0 and only["departure"] < 0
    assert g.edge(only["departure"])["a"] == "4"
    assert unresolved["reason"] == "missing_way"
    assert len(g.nodes["7"]["mouths"]) == 2  # explicit short link, separate from the adjacent mouth


def test_long_edge_cell_queries_and_station_cuts(tmp_path, roads):
    pack_streets(roads, tmp_path)
    g = StreetGraph(tmp_path / NAME)
    edge = g.edge("10/2/1/0")
    a = g.alignment(edge["id"])
    x, z = a.position(a.length / 2)
    left = (x - 100, z - 10, x, z + 10)
    right = (x, z - 10, x + 100, z + 10)
    assert all(any(g.edge(ref) is edge for ref in g.query(box, 3)) for box in (left, right))
    assert not g.query(left, 6)
    (l0, l1), = a.spans(left)
    (r0, r1), = g.alignment(edge["id"]).spans(right)
    assert l0 < l1 == r0 < r1
    assert a.stations(7, l0, l1)[-1] == a.stations(11, r0, r1)[0]
    np.testing.assert_allclose(a.position(l1), (x, z), atol=0.001, rtol=0)


def test_curved_station_length_and_exact_cut():
    a = Alignment([(0, 0), (10, 7), (20, 2)])
    assert a.length > np.hypot(10, 7) + np.hypot(10, 5)
    assert a.position(0.0) == (0, 0)
    assert a.position(a.length) == (20, 2)
    (_, s), = a.spans((0, -1, 12, 10))
    (t, _), = a.spans((12, -1, 20, 10))
    assert s == t
    assert abs(a.position(s)[0] - 12) < 0.001


def test_normal_pack_discovery_old_pack_and_invalid_sidecars(tmp_path, roads):
    terrain = tmp_path / "terrain"
    terrain.mkdir()
    np.savez(terrain / "artemisa.npz", heights=np.ones((8, 8)),
             heights_origin=(0, 0), heights_step=(90, 90))
    out = tmp_path / "stream" / "island.ctr"
    pack(terrain, out, levels=2, jobs=1, verbose=False)
    world = Terrain(out)
    assert world.streets is None
    world.close()
    info = pack(terrain, out, levels=2, jobs=1, verbose=False, osm=roads)
    path = out.with_name(NAME)
    with gzip.open(path, "rt") as source:
        payload = json.load(source)
    world = Terrain(out)
    assert len(world.streets.edges) == info["streets"]["edges"]
    world.close()
    payload["version"] = -1
    with gzip.open(path, "wt") as target:
        json.dump(payload, target)
    with pytest.raises(ValueError, match="unsupported format or version"):
        StreetGraph.discover(out.parent)
    payload["version"] = 1
    payload["index"][0][2].append(0)
    with gzip.open(path, "wt") as target:
        json.dump(payload, target)
    with pytest.raises(ValueError, match="invalid cell posting"):
        StreetGraph.discover(out.parent)
    path.write_bytes(b"CTG")
    with pytest.raises(ValueError, match="invalid streets.ctg"):
        StreetGraph.discover(out.parent)


def test_batched_stations_and_tangents_agree_at_reverse_bend_and_cuts():
    alignment = Alignment([(0, 0), (12, 0), (2, 0), (2, 0), (1.9, 0.1), (12, 10)])
    stations = alignment.stations(0.31)
    points, tangents = alignment.sample(stations)
    assert np.array_equal(points[0], (0, 0))
    assert np.array_equal(points[-1], (12, 10))
    np.testing.assert_allclose(np.linalg.norm(tangents, axis=1), 1.0)
    np.testing.assert_allclose(points, [alignment.position(s) for s in stations], atol=1e-9, rtol=0)
    for start, end in alignment.spans((0, -1, 5, 11)):
        samples = alignment.stations(0.5, start, end)
        first, _ = alignment.sample(samples)
        second, _ = alignment.sample(samples[::-1])
        np.testing.assert_allclose(first, second[::-1], atol=1e-9, rtol=0)


def test_curve_along_cell_boundary_is_available_to_both_cells():
    x = 117200.0
    alignment = Alignment([(x, -200), (x, -173), (x, 600)])
    left = alignment.spans((x - 200, -100, x, 100))
    right = alignment.spans((x, -100, x + 200, 100))
    assert left == right and len(left) == 1
    positions, _ = alignment.sample(left[0])
    np.testing.assert_array_equal(positions[:, 0], [x, x])
    np.testing.assert_allclose(positions[:, 1], [-100, 100], atol=0.001, rtol=0)
