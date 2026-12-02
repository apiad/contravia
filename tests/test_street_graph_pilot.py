import itertools

import numpy as np

from bench.street_graph_pilot import clipped, cubics, load, movement_rules, pack, save

BOUNDS = (-83, 21, -82, 22)
ROAD = {"highway": "residential"}


def point(n, dx, dy=0):
    return str(n), -82.8 + dx / 10000, 21.88 + dy / 10000


def test_topology_metadata_and_signed_turn_roundtrip(tmp_path):
    a, b, c, d, e = [point(i, i) for i in range(5)]
    spur = point(7, 3, 2)
    road = dict(ROAD, oneway="-1")
    ways = [(10, road, [a, b, c]), (20, road, [c, d]), (30, ROAD, [d, e]), (40, ROAD, [d, spur])]
    # The first edge runs backward; traffic arriving from e can only leave toward a.
    relation = {
        "id": 9,
        "tags": {"type": "restriction", "restriction": "only_right_turn"},
        "members": [["from", "w", 30], ["via", "n", 3], ["to", "w", 20]],
    }
    g = pack(ways, {}, [relation], BOUNDS)
    path = tmp_path / "roads.gz"
    save(g, path)
    g = load(path)
    assert "1" not in g["nodes"] and "3" in g["nodes"]
    assert len(g["edges"]) == 4 and g["edges"][0]["knots"]
    (rule,) = g["turn_rules"]
    assert rule["status"] == "resolved" and rule["arrival"] < 0 and rule["departure"] < 0
    assert rule["effect"] == "only"
    conditioned = dict(relation, tags={**relation["tags"], "except": "motorcar"})
    assert movement_rules(g["edges"], g["profiles"], [conditioned])[0]["status"] == "unresolved"


def test_replaced_osm_via_preserves_raw_relation_and_requires_unique_directed_members():
    via = "13338706906"
    edges = [
        {"a": "start", "b": via, "profile": 0, "osm_ways": [132558259]},
        {"a": via, "b": "end", "profile": 0, "osm_ways": [450135908]},
    ]
    profiles = [{"forward": True, "backward": False}]
    source = {"id": 13042070, "tags": {"type": "restriction", "restriction": "only_right_turn"},
              "members": [["from", "w", 132558259], ["to", "w", 450135908]]}
    rule, = movement_rules(edges, profiles, [source])
    assert rule["source"] == source
    assert rule["via_node_replacement"] == {"node": int(via), "changeset": 175244276}
    assert (rule["status"], rule["effect"], rule["via"], rule["arrival"], rule["departure"]) == (
        "resolved", "only", via, 1, 2)

    ambiguous, = movement_rules([*edges, {**edges[1], "b": "other"}], profiles, [source])
    assert ambiguous["reason"] == "incomplete_members"
    assert "via_node_replacement" not in ambiguous


def test_clipping_ports_preserve_identity_across_direction():
    a, b = ("1", -84, 21.5), ("2", -81, 21.5)
    first, last = clipped(a, b, BOUNDS)
    assert (first[1], last[1]) == (-83, -82) and first[0] != last[0]
    assert clipped(b, a, BOUNDS) == (last, first)


def test_same_position_without_shared_id_is_not_a_junction():
    a, b = point(1, -1), point(2, 1)
    c, d = point(3, 0, -1), point(4, 0, 1)
    g = pack(
        [(10, ROAD, [a, point(6, 0), b]), (12, dict(ROAD, bridge="yes"), [c, point(7, 0), d])], {}, [], BOUNDS
    )
    assert len(g["nodes"]) == 4 and len(g["edges"]) == 2
    assert sum(bool(e["knots"]) for e in g["edges"]) == 2


def test_fit_caps_handles_and_preserves_tangent_on_an_uneven_bend():
    points = np.array([[0, 0], [100, 0], [101, 3], [103, 22], [250, 23]], float)
    cs = cubics(points)
    np.testing.assert_array_equal(cs[:, 0], points[:-1])
    np.testing.assert_array_equal(cs[:, -1], points[1:])
    for c in cs:
        v = c[-1] - c[0]
        for h in c[1:3] - c[0]:
            assert np.linalg.norm(h - v * np.clip(np.dot(h, v) / np.dot(v, v), 0, 1)) <= 1.000001
    for a, b in itertools.pairwise(cs):
        left = a[3] - a[2]
        right = b[1] - b[0]
        assert np.dot(left, right) > 0
        np.testing.assert_allclose(left / np.linalg.norm(left), right / np.linalg.norm(right))
