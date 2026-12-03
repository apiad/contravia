"""Street sidecar tests through the public pack and terrain reader."""

import gzip
import json
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np
import pytest

from contravia.stream.pack import pack, pack_streets
from contravia.stream.street_graph import (
    ALIGNMENT,
    INDEX_CELL,
    NAME,
    PROJECTION,
    STATIONING,
    VERSION,
    StreetGraph,
    _cells,
)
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


def test_existing_pack_derives_identical_sidewalk_profiles(tmp_path, roads, monkeypatch):
    from contravia.stream import sidewalk_profile

    pack_streets(roads, tmp_path)
    path = tmp_path / NAME
    with closing(StreetGraph(path)) as packed:
        expected = packed.sidewalk_profiles()
    cache = tmp_path / f"streets.sidewalk-v{sidewalk_profile.VERSION}"
    assert not cache.exists()
    with closing(sqlite3.connect(path)) as db:
        manifest = json.loads(db.execute("SELECT record FROM manifest").fetchone()[0])
        del manifest["sidewalks"]
        db.execute("UPDATE manifest SET record = ?", (json.dumps(manifest),))
        db.commit()
    with closing(StreetGraph(path)) as installed:
        assert installed.sidewalk_profiles() == expected
    assert cache.read_bytes().endswith(expected)

    def unexpected(*args):
        pytest.fail("A valid cache must avoid walking the graph")

    monkeypatch.setattr(sidewalk_profile, "resolve", unexpected)
    with closing(StreetGraph(path)) as reopened:
        assert reopened.sidewalk_profiles() == expected


def test_long_edge_cell_queries_and_station_cuts(tmp_path, roads):
    pack_streets(roads, tmp_path)
    g = StreetGraph(tmp_path / NAME)
    edge = g.edge("10/2/1/0")
    a = g.alignment(edge["id"])
    x, z = a.position(a.length / 2)
    left = (x - 100, z - 10, x, z + 10)
    right = (x, z - 10, x + 100, z + 10)
    assert all(any(g.edge(ref)["id"] == edge["id"] for ref in g.query(box, 3)) for box in (left, right))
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
    world = Terrain(out)
    with ThreadPoolExecutor(max_workers=4) as threads:
        graphs = list(threads.map(lambda _: world.streets, range(16)))
        assert all(g is graphs[0] for g in graphs)
        g = graphs[0]
        assert len(g.edges) == info["streets"]["edges"]
        assert g.edges[-1] == g.edges[::-1][0]
        assert g.nodes.get("missing") is None
        bounds = g.edges[0]["bbox"]
        expected = g.query(bounds), g.alignment(1).length
        assert list(threads.map(lambda _: (g.query(bounds), g.alignment(-1).length), range(32))) == [
            expected
        ] * 32
    assert sorted(p.name for p in out.parent.glob("streets.ctg*")) == [NAME]
    world.close()
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        g.edge(1)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (VERSION,)
        db.execute("PRAGMA user_version = 999")
    with pytest.raises(ValueError, match="unsupported format or version"):
        StreetGraph.discover(out.parent)
    path.write_bytes(b"CTG")
    with pytest.raises(ValueError, match="invalid streets.ctg"):
        StreetGraph.discover(out.parent)


def test_open_reader_keeps_original_pack_after_atomic_replacement(tmp_path, roads):
    pack_streets(roads, tmp_path)
    old = StreetGraph(tmp_path / NAME)
    roads.write_text(roads.read_text().replace('v="9 m"', 'v="10 m"'))
    pack_streets(roads, tmp_path)
    new = StreetGraph(tmp_path / NAME)
    ref = "10/2/1/0"
    assert old.profile(ref)["width_m"] == 9
    assert new.profile(ref)["width_m"] == 10
    assert old.source_sha256 != new.source_sha256
    old.close()
    new.close()


def test_legacy_and_indexed_queries_match_including_exact_bbox(tmp_path, roads):
    pack_streets(roads, tmp_path)
    indexed = StreetGraph(tmp_path / NAME)
    cells = defaultdict(list)
    for ref, edge in enumerate(indexed.edges, 1):
        for cell in _cells(edge["bbox"]):
            cells[cell].append(ref)
    payload = {
        "format": "CTG", "version": 1, "projection": PROJECTION, "alignment": ALIGNMENT, "stationing": STATIONING,
        "index_cell": INDEX_CELL, "source_sha256": indexed.source_sha256, "bounds_wsen": indexed.source_bounds,
        "nodes": dict(indexed.nodes), "edges": list(indexed.edges), "profiles": list(indexed.profiles),
        "turn_rules": list(indexed.turn_rules), "index": [[x, z, refs] for (x, z), refs in cells.items()],
    }
    path = tmp_path / "legacy.ctg"
    with gzip.open(path, "wt") as target:
        json.dump(payload, target)
    legacy = StreetGraph(path)
    for ref, edge in enumerate(legacy.edges, 1):
        assert indexed.edge(edge["id"]) == indexed.edge(-ref) == edge
        assert indexed.profile(ref) == legacy.profile(ref)
        _x0, z0, x1, z1 = edge["bbox"]
        for bounds in (edge["bbox"], (x1, z0, x1, z1), (x1 + 1e-6, z0, x1 + 1e-6, z1)):
            for level in range(7):
                assert indexed.query(bounds, level) == legacy.query(bounds, level)
                assert sorted(indexed.map_edges(bounds, level)) == sorted(legacy.map_edges(bounds, level))
    indexed.close()
    payload["version"] = -1
    with gzip.open(path, "wt") as target:
        json.dump(payload, target)
    with pytest.raises(ValueError, match="unsupported format or version"):
        StreetGraph(path)
    payload["version"] = 1
    payload["index"][0][2].append(0)
    with gzip.open(path, "wt") as target:
        json.dump(payload, target)
    with pytest.raises(ValueError, match="invalid cell posting"):
        StreetGraph(path)

def test_country_map_keeps_narrow_connectors_between_major_roads(tmp_path, roads):
    # Link the two primary ways through a narrow secondary, a bridge, an
    # originally isolated ring and a narrow motorway link.
    extra = """
        <node id="13" lon="-82.79" lat="21.87"/>
        <node id="14" lon="-82.78" lat="21.88"/>
        <way id="30"><nd ref="3"/><nd ref="13"/>
            <tag k="highway" v="secondary"/><tag k="width" v="4"/>
            <tag k="surface" v="gravel"/><tag k="layer" v="8"/></way>
        <way id="31"><nd ref="13"/><nd ref="8"/>
            <tag k="highway" v="tertiary"/><tag k="width" v="3"/>
            <tag k="bridge" v="yes"/><tag k="layer" v="2"/></way>
        <way id="32"><nd ref="9"/><nd ref="11"/>
            <tag k="highway" v="motorway_link"/><tag k="width" v="4"/></way>
        <way id="33"><nd ref="3"/><nd ref="14"/>
            <tag k="highway" v="secondary"/></way>
    """
    # The direct gap is about 20 m. The second connector is about 830 m
    # and is split into two physical edges at the residential side street.
    connector_nodes = (
        (20, -81.0000, 22.0), (21, -81.0010, 22.0), (22, -81.0012, 22.0),
        (23, -81.0020, 22.0), (24, -81.0022, 22.0), (25, -81.0100, 22.0),
        (26, -81.0021, 21.999), (27, -81.0110, 22.0), (28, -81.0010, 22.001),
        (29, -81.0030, 22.001),
    )
    extra += "".join(f'<node id="{i}" lon="{lon}" lat="{lat}"/>' for i, lon, lat in connector_nodes)
    connector_ways = (
        (40, [20, 21], "primary"), (41, [21, 22], "tertiary"), (42, [22, 23], "primary"),
        (43, [23, 24, 25], "tertiary"), (44, [24, 26], "residential"), (45, [25, 27], "trunk"),
        (46, [21, 28, 29], "tertiary"),
    )
    for ident, refs, highway in connector_ways:
        points = "".join(f'<nd ref="{ref}"/>' for ref in refs)
        extra += f'<way id="{ident}">{points}<tag k="highway" v="{highway}"/></way>'
    roads.write_text(roads.read_text().replace("</osm>", extra + "</osm>"))
    pack_streets(roads, tmp_path)
    g = StreetGraph(tmp_path / NAME)
    bounds = (-2e6, -2e6, 2e6, 2e6)
    rows = {ref: (points, width, surface, layer, start, end)
            for ref, points, width, surface, layer, start, end in g.map_edges(bounds, 12)}
    assert {g.edge(ref)["id"].split("/")[0] for ref in rows} == {
        "10", "15", "16", "30", "31", "32", "40", "41", "42", "43", "45",
    }
    assert sum(g.edge(ref)["id"].startswith("43/") for ref in rows) == 2
    secondary = next(ref for ref in rows if g.edge(ref)["id"].startswith("30/"))
    edge = g.edge(secondary)
    assert rows[secondary] == ((tuple(g.nodes[edge["a"]]["xz"]), tuple(g.nodes[edge["b"]]["xz"])),
                               4.0, "gravel", 0, True, True)
    bridge = next(ref for ref in rows if g.edge(ref)["id"].startswith("31/"))
    assert rows[bridge][1:] == (3.0, None, 2, True, True)
    assert not list(g.map_edges((1e6, 1e6, 1e6, 1e6), 12))
    with pytest.raises(ValueError, match="nonnegative"):
        list(g.map_edges(bounds, -1))
    with pytest.raises(ValueError, match="ordered world bounds"):
        list(g.map_edges((0, 0, -1, 0), 9))
    with ThreadPoolExecutor(max_workers=4) as threads:
        actual = threads.map(lambda _: {r[0] for r in g.map_edges(bounds, 12)}, range(16))
        assert all(refs == rows.keys() for refs in actual)
    g.close()


def test_v2_map_batch_reads_match_v3_width_bands(tmp_path, roads):
    pack_streets(roads, tmp_path)
    g = StreetGraph(tmp_path / NAME)
    bounds = (-2e6, -2e6, 2e6, 2e6)
    rows = {level: sorted(g.map_edges(bounds, level)) for level in range(2, 9)}
    assert all(tuple(row[0] for row in rows[level]) == g.query(bounds, level) for level in rows)
    country = list(g.map_edges(bounds, 9))
    # Strip the v3-only tables to exercise the v2 schema with the same records.
    g.close()
    with closing(sqlite3.connect(tmp_path / NAME)) as db:
        manifest = json.loads(db.execute("SELECT record FROM manifest").fetchone()[0])
        manifest.update(version=3, road_rules=0)
        db.execute("PRAGMA user_version=3")
        db.execute("UPDATE manifest SET record = ?", (json.dumps(manifest),))
        db.commit()
    with closing(StreetGraph(tmp_path / NAME)) as old:
        assert list(old.map_edges(bounds, 9)) == country
    with closing(sqlite3.connect(tmp_path / NAME)) as db:
        db.executescript("DROP TABLE country_boxes; DROP TABLE map_lines; PRAGMA user_version = 2;")
        manifest = json.loads(db.execute("SELECT record FROM manifest").fetchone()[0])
        manifest["version"] = 2
        db.execute("UPDATE manifest SET record = ?", (json.dumps(manifest),))
        db.commit()
    with closing(StreetGraph(tmp_path / NAME)) as old:
        assert all(sorted(old.map_edges(bounds, level)) == rows[level] for level in rows)
        assert any(row[1][0] == row[1][-1] and row[-2:] == (False, False) for row in old.map_edges(bounds, 9))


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


def test_compatible_ways_form_one_corridor_and_keep_the_access_anchor():
    from contravia.street_source import pack

    nodes = [(str(i), -82.8 + i / 1000, 21.88) for i in range(5)]
    tags = {"highway": "residential", "width": "6"}
    roads = [(i, tags, nodes[j:j + 2]) for j, i in enumerate((10, 11, 12, 13))]
    controls = {"2": {"barrier": "gate"}}
    graph = pack(roads[::-1], controls, [], None, preserve_ways=True, merge_compatible=True)
    assert graph == pack(roads, controls, [], None, preserve_ways=True, merge_compatible=True)
    assert [edge["osm_ways"] for edge in graph["edges"]] == [[10, 11], [12, 13]]
    assert [edge["osm_nodes"] for edge in graph["edges"]] == [["0", "1", "2"], ["2", "3", "4"]]
    assert graph["nodes"]["2"]["osm"] == controls["2"]


def test_country_connector_uses_source_way_at_the_departure_end():
    from contravia.stream.street_graph import _short_connectors

    nodes = {
        "a": {"xz": (0, 0), "mouths": [1]},
        "b": {"xz": (50, 0), "mouths": [-1, -2]},
        "c": {"xz": (100, 0), "mouths": [2]},
    }
    edges = [
        {"a": "a", "b": "b", "profile": 0, "knots": [(25, 0)], "osm_ways": [10, 11]},
        {"a": "c", "b": "b", "profile": 0, "knots": [(75, 0)], "osm_ways": [12, 11]},
    ]
    profiles = [{"osm": {"highway": "tertiary"}, "general_access": True}]
    assert _short_connectors({"a", "c"}, set(), edges, profiles, nodes) == {1, 2}
    edges[1]["osm_ways"].reverse()
    assert _short_connectors({"a", "c"}, set(), edges, profiles, nodes) == set()


def test_clipped_alignment_uses_the_canonical_last_station():
    from contravia.street_alignment import Alignment

    curve = Alignment([(0, 7), (10, 5), (20, -3), (30, -9)])
    interval, = curve.spans((-100, -100, 100, 100))
    assert interval == (0, curve.length)
    assert curve.stations(0.25, *interval)[-1] == curve.length
