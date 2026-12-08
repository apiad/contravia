"""Exercise the normal player wiring against a real terrain/graph pack."""

import re
from time import monotonic, sleep

import numpy as np
import pytest

from contravia.geo import to_latlon
from contravia.stream.ctr import Writer
from contravia.stream.pack import pack_streets
from contravia.stream.routing import Router
from contravia.stream.street_graph import StreetGraph


@pytest.fixture
def island(tmp_path):
    heights = np.full((32, 32), 200, np.int16)
    Writer((0.0, 0.0), 90.0, [heights], [np.full(heights.shape, 30, np.uint8)]).run(
        tmp_path / "island.ctr", jobs=1)
    return tmp_path


@pytest.fixture
def junction(island):
    coords = [(1100, 1300), (1300, 1300), (1500, 1300), (1300, 1500)]
    nodes = ""
    for i, (lat, lon) in enumerate(to_latlon(np.asarray(coords)), 1):
        nodes += f'<node id="{i}" lat="{lat}" lon="{lon}"/>'
    ways = ""
    for i, (a, b) in enumerate(((1, 2), (2, 3), (2, 4)), 10):
        ways += (f'<way id="{i}"><nd ref="{a}"/><nd ref="{b}"/><tag k="width" v="12"/>'
                 '<tag k="highway" v="primary"/><tag k="oneway" v="yes"/></way>')
    restriction = """
      <relation id="20"><member type="way" ref="10" role="from"/>
        <member type="node" ref="2" role="via"/><member type="way" ref="12" role="to"/>
        <tag k="type" v="restriction"/><tag k="restriction" v="no_right_turn"/>
      </relation>
      <relation id="21"><member type="way" ref="99" role="from"/>
        <member type="node" ref="2" role="via"/><member type="way" ref="11" role="to"/>
        <tag k="type" v="restriction"/><tag k="restriction" v="no_left_turn"/>
      </relation>"""
    source = island / "streets.osm"
    source.write_text(f'<osm version="0.6">{nodes}{ways}{restriction}</osm>')
    pack_streets(source, island)
    return island


def test_route_obeys_directions_and_signed_turn(junction):
    graph = StreetGraph.discover(junction)
    router = Router(graph)
    source, through, forbidden = (1150, 1300), (1450, 1300), (1300, 1450)
    point, tangent = router.spawn_near((1150, 1315))
    np.testing.assert_allclose(point, source, atol=0.01)
    np.testing.assert_allclose(tangent, (1, 0), atol=0.01)
    route = router.route(source, through)
    np.testing.assert_allclose(route[[0, -1]], [source, through], atol=0.01)
    assert router.route(source, forbidden) is None
    assert router.route((1300, 1300), forbidden) is not None
    assert router.route(source, (1300, 1300)) is not None
    assert router.route(through, source) is None
    assert any(rule["status"] == "unresolved" for rule in graph.turn_rules)


@pytest.mark.parametrize("override, permitted", [("", False), ('<tag k="motorcar" v="yes"/>', True)])
def test_packed_node_motor_access(junction, override, permitted):
    osm = junction / "streets.osm"
    osm.write_text(re.sub(r'(<node id="2" [^>]*)/>',
                          r'\1><tag k="access" v="private"/>' + override + '</node>', osm.read_text()))
    pack_streets(osm, junction)
    graph = StreetGraph.discover(junction)
    route = Router(graph).route((1150, 1300), (1450, 1300))
    assert (route is not None) == permitted


class ElevatedSurface:
    """Return a small colored level-0 payload and a raised contact strip."""

    def __init__(self, terrain, graph):
        self.terrain, self.graph = terrain, graph
        self.rendered = []

    def height(self, x, z, near=None):
        on = (np.abs(np.asarray(z) - 1300.0) < 10) & (1100 <= np.asarray(x)) & (np.asarray(x) <= 1500)
        return self.terrain.height(x, z, near=near) + 2 * on

    def route_height(self, ref, stations, positions):
        if self.graph.profile(ref)["structure"] == "bridge":
            return np.full_like(stations, 32.0)
        return self.height(positions[:, 0], positions[:, 1])

    def mesh(self, level, a, b):
        from manifoldx.streaming import MeshData

        self.rendered.append((level, a, b))
        if not self.graph.cell(level, a, b, origin=self.terrain.origin, cell=self.terrain.cell):
            return None
        _, _, side = self.terrain.node_box(level, a, b)
        return MeshData(positions=np.float32([[0, 22, 0], [side, 22, 0], [0, 22, side]]),
                        normals=np.float32([[0, 1, 0]] * 3), colors=np.float32([[1, 0, 0]] * 3),
                        indices=np.uint32([0, 2, 1]))


def test_navigation_draws_on_the_routed_bridge_grade(junction):
    from threading import Event
    from types import SimpleNamespace

    from manifoldx.lines import Lines

    from contravia import mapview
    from contravia.stream.navigation import ROUTE, Navigation
    from contravia.stream.world import Terrain

    osm = junction / "streets.osm"
    span = '<way id="11"><nd ref="2"/><nd ref="3"/>'
    osm.write_text(osm.read_text().replace(span, span + '<tag k="bridge" v="yes"/>'))
    pack_streets(osm, junction)
    terrain = Terrain(junction / "island.ctr")
    engine = SimpleNamespace(origin=(0.0, 0.0), h=360, lines=Lines())
    surface = ElevatedSurface(terrain, terrain.streets)
    gps = Navigation(engine, terrain, terrain.streets, surface)
    try:
        gps.points = gps._route((1150, 1300), (1450, 1300), Event())
        gps.update(mapview.MapCam(1300, 1300, 200, 0))
        segments = engine.lines.layers[ROUTE]
        above_deck = segments[segments[:, 0] > 1375]
        assert len(above_deck) > 0
        assert np.all(above_deck[:, 1] > 32.0)
        assert np.all(segments[segments[:, 0] < 1225, 1] == 25.0)
    finally:
        gps.close()
        terrain.close()


def until(step, condition):
    deadline = monotonic() + 8
    while monotonic() < deadline:
        step()
        if condition():
            return
        sleep(0.005)
    assert condition()


def test_player_follows_terrain_cut_and_clears_teleport(junction, monkeypatch):
    import manifoldx as mx
    from manifoldx import resources

    if not hasattr(resources, "SURFACE_WATER"):
        pytest.skip("requires the streaming engine with the native water material")

    from contravia.stream.entry import StreamApp
    from contravia.stream.navigation import ROUTE

    engine = mx.Engine("street play", width=160, height=90)
    app = StreamApp(engine, junction, at=(1150, 1300), surface_factory=ElevatedSurface)
    try:
        assert app.street_surface.terrain is app.terrain
        assert app.street_surface is app.driven.ground.surface
        assert app.car.y == pytest.approx(22, abs=0.1)
        assert app.layers.enabled("streets") and app.layers.key(4) == "streets"
        app._layers_event({"nature": 0})
        monkeypatch.setattr("contravia.stream.entry.upload_ground_tiles", lambda *_: None)
        app._started()

        def frame():
            engine.input._begin_frame()
            app.frame(None, 1 / 60)
            if app.streamer is not None and app.street_streamer is not None:
                terrain_cut = app.streamer.drawn() or set(app.streamer.street_startup)
                assert app.street_streamer.drawn() <= terrain_cut

        until(frame, lambda: app.street_streamer.visible_levels().get(0))
        app._layers_event({"streets": 0})
        assert app.street_streamer is None and app.car.y == pytest.approx(22, abs=0.1)
        app.driven.launch(8)
        until(frame, lambda: app.car.x > 1151)
        assert app.car.y == pytest.approx(22, abs=0.1)
        app._layers_event({"only": "streets"})
        assert app.streamer is None and app.sea is None
        until(frame, lambda: app.street_streamer.visible_levels().get(0))
        app._layers_event({"only": "terrain,cover,streets"})
        until(frame, lambda: app.streamer.settled and app.street_streamer.settled)
        app._fly_up()
        until(frame, lambda: app.flight is None)
        app.map = type(app.map)(1450, 1300, 200, 0)
        engine.input._record_key_down("p", ())
        frame()
        engine.input._record_key_up("p", ())
        until(frame, lambda: app.navigation.status == "ready")
        assert ROUTE in engine.lines.layers
        assert app.nav_panel in engine.gui
        app._fly_down()
        until(frame, lambda: app.flight is None)
        assert ROUTE not in engine.lines.layers
        assert app.nav_panel not in engine.gui
        assert app.car.y == pytest.approx(22, abs=0.1)
        streets = app.street_streamer
        app._teleport_event({"x": 35000, "z": 35000})
        assert app.street_streamer is streets and not streets.drawn()
        assert app.navigation.status == "idle"
        assert app.car.y == pytest.approx(0, abs=0.1)
    finally:
        app.close()
        engine.close()


def test_existing_pack_starts_without_a_street_sidecar(island):
    import manifoldx as mx
    from manifoldx import resources

    if not hasattr(resources, "SURFACE_WATER"):
        pytest.skip("requires the streaming engine with the native water material")

    from contravia.stream.entry import StreamApp

    engine = mx.Engine("terrain play", width=160, height=90)
    app = StreamApp(engine, island, at=(1150, 1300))
    try:
        assert app.surface is app.terrain
        assert app.street_streamer is None and app.navigation is None
        assert app.driven is None
        until(lambda: app.frame(None, 1 / 60), lambda: app.contact_status == "ready")
        assert app.car.y == pytest.approx(20, abs=0.1)
    finally:
        app.close()
        engine.close()


def test_cold_contact_does_not_wait_or_place_at_a_cancelled_destination(island, monkeypatch):
    from threading import Event

    import manifoldx as mx
    from manifoldx import resources

    if not hasattr(resources, "SURFACE_WATER"):
        pytest.skip("requires the streaming engine with the native water material")

    from contravia.stream.contact import ContactWorker
    from contravia.stream.entry import StreamApp

    entered, release = Event(), Event()
    build = ContactWorker._build

    def blocked(worker, *key):
        entered.set()
        assert release.wait(5)
        return build(worker, *key)

    monkeypatch.setattr(ContactWorker, "_build", blocked)
    engine = mx.Engine("contact readiness", width=160, height=90)
    app = StreamApp(engine, island, at=(1150, 1300), layers="none")
    try:
        assert entered.wait(5)
        engine.input._record_key_down("w", ())
        for x in (35000, 1250):
            app._teleport_event({"x": x, "z": 1300})
            app.frame(None, 1 / 60)
            assert app.contact_status == "loading contact"
            assert app.driven is None
        release.set()
        until(lambda: app.frame(None, 1 / 60), lambda: app.contact_status == "ready")
        assert app.car.x == pytest.approx(1250, abs=0.1)
        assert app.car.y == pytest.approx(20, abs=0.1)
        assert engine.state.teleport["to"] == [1250, 1300]
    finally:
        release.set()
        app.close()
        engine.close()


def test_player_keeps_the_map_street_cut_until_near_roads_are_ready(junction, monkeypatch):
    from threading import Event

    import manifoldx as mx
    from manifoldx import resources

    if not hasattr(resources, "SURFACE_WATER"):
        pytest.skip("requires the streaming engine with the native water material")

    from contravia import mapview
    from contravia.stream.entry import StreamApp
    from contravia.stream.street_map import MIN_LEVEL, map_style
    from contravia.stream.streets import StreetSurface

    entered, release = Event(), Event()
    build = StreetSurface.mesh

    def delayed(surface, level, a, b):
        assert level < MIN_LEVEL
        entered.set()
        assert release.wait(12)
        return build(surface, level, a, b)

    monkeypatch.setattr(StreetSurface, "mesh", delayed)
    engine = mx.Engine("street map cut", width=160, height=90)
    x, z = 1150, 1300
    app = StreamApp(engine, junction, at=(x, z), layers="terrain,streets", screen="map", height=300_000)
    has_road = False

    def road_here():
        streets = app.street_streamer
        return [level for level, a, b in streets.drawn()
                if streets._drawn[level, a, b] is not None
                and a == int(x // (app.terrain.cell * (1 << level)))
                and b == int(z // (app.terrain.cell * (1 << level)))]

    def frame():
        engine.input._begin_frame()
        app.frame(None, 1 / 60)
        streets = app.street_streamer
        assert streets.drawn() <= app.streamer.drawn()
        if app._street_staging is not None:
            assert not app._street_staging.drawn()
        assert len(road_here()) <= 1
        if has_road:
            assert road_here()

    try:
        until(frame, lambda: any(level > 6 for level in road_here()))
        country = app.street_streamer
        assert country.style == map_style(mapview.metres_per_pixel(app.map, engine.h)) > 0
        has_road = True
        app.map = type(app.map)(x, z, 32, 0)

        def near_ground_ready():
            side = app.terrain.cell * (1 << MIN_LEVEL)
            parent = (MIN_LEVEL, int(x // side), int(z // side))
            return (entered.is_set() and all(node in app.streamer._ready and app.streamer._on_gpu(node)
                                             for node in app.streamer._children(parent)))

        until(frame, near_ground_ready)
        # Give the terrain time to switch after any previous crossfade finishes.
        deadline = monotonic() + 2 * app.streamer.crossfade
        while monotonic() < deadline:
            frame()
            assert road_here()[0] >= MIN_LEVEL
            sleep(0.01)
        release.set()
        until(frame, lambda: road_here() == [0] and app.street_streamer.style == 0)
        assert not country.drawn()
        app.map = type(app.map)(x, z, 300_000, 0)
        until(frame, lambda: any(level > 6 for level in road_here()) and app.street_streamer.style == country.style)
        last = app.street_streamer
        app._layers_event({"streets": 0})
        assert not last.drawn() and app._street_staging is None
        app._layers_event({"streets": 1})
        has_road = False
        until(frame, lambda: road_here() and app.street_streamer.style == country.style)
    finally:
        release.set()
        app.close()
        engine.close()


def test_via_way_rule_depends_on_actual_route_prefix(island):
    coords = [(1100, 1300), (1300, 1300), (1500, 1300), (1700, 1300), (1300, 1500)]
    nodes = "".join(f'<node id="{i}" lat="{lat}" lon="{lon}"/>'
                    for i, (lat, lon) in enumerate(to_latlon(coords), 1))
    ways = "".join(f'<way id="{i}"><nd ref="{a}"/><nd ref="{b}"/>'
                   '<tag k="highway" v="residential"/><tag k="oneway" v="yes"/></way>'
                   for i, (a, b) in enumerate(((1, 2), (2, 3), (3, 4), (5, 2)), 10))
    relation = """
      <relation id="20"><member type="way" ref="10" role="from"/>
        <member type="way" ref="11" role="via"/><member type="way" ref="12" role="to"/>
        <tag k="type" v="restriction"/><tag k="restriction" v="no_straight_on"/>
      </relation>"""
    osm = island / "street.osm"
    osm.write_text(f'<osm version="0.6">{nodes}{ways}{relation}</osm>')
    pack_streets(osm, island)
    graph = StreetGraph.discover(island)
    try:
        assert graph.turn_rules[0]["status"] == "path"
        route = Router(graph).route
        assert route((1150, 1300), (1650, 1300)) is None
        assert route((1150, 1300), (1450, 1300)) is not None
        turning = route((1300, 1450), (1650, 1300))
        assert turning is not None
        movement, = [move for move in graph.nodes["2"]["junction"]["movements"] if move[0] == 4]
        controls = np.asarray(movement[4])
        midpoint = np.array([1, 3, 3, 1]) @ controls / 8
        assert np.min(np.linalg.norm(turning - midpoint, axis=1)) < 0.6
        assert np.min(np.linalg.norm(turning - [1300, 1300], axis=1)) > 1
        assert route((1400, 1300), (1650, 1300)) is not None
    finally:
        graph.close()


def test_public_service_exception_still_restricts_the_private_car(junction):
    osm = junction / "streets.osm"
    source = osm.read_text()
    restriction = '<tag k="restriction" v="no_right_turn"/>'
    start, turn = (1150, 1300), (1300, 1450)
    osm.write_text(re.sub(r'<relation id="20">.*?</relation>', '', source, flags=re.DOTALL))
    pack_streets(osm, junction)
    graph = StreetGraph.discover(junction)
    try:
        assert Router(graph).route(start, turn) is not None
    finally:
        graph.close()

    osm.write_text(source.replace(restriction, restriction + '<tag k="except" v="psv"/>'))
    pack_streets(osm, junction)
    graph = StreetGraph.discover(junction)
    try:
        rule = next(rule for rule in graph.turn_rules if rule["source"]["id"] == 20)
        assert rule["status"] == "resolved"
        assert rule["source"]["tags"]["except"] == "psv"
        assert Router(graph).route(start, turn) is None
    finally:
        graph.close()


def test_packed_public_bus_route_checks_posted_height(junction):
    osm = junction / "streets.osm"
    start, end = (1150, 1300), (1450, 1300)
    graph = StreetGraph.discover(junction)
    try:
        assert graph.vehicle_classes == ("motorcar", "bus", "hgv")
        assert Router(graph, "bus").route(start, end) is not None
    finally:
        graph.close()

    osm.write_text(re.sub(r'(<way id="11"><nd ref="2"/><nd ref="3"/>)',
                          r'\g<1><tag k="maxheight" v="2.5"/>', osm.read_text()))
    pack_streets(osm, junction)
    graph = StreetGraph.discover(junction)
    try:
        assert Router(graph).route(start, end) is not None
        assert Router(graph, "bus").route(start, end) is None
        (outgoing,) = (ref for ref in graph.nodes["2"]["mouths"] if 11 in graph.edge(ref)["osm_ways"])
        assert graph.profile(outgoing)["osm"]["maxheight"] == "2.5"
        moves = graph.nodes["2"]["junction"].get("vehicle_movements", {}).get("bus", [])
        assert all(row[2] != outgoing for row in moves)
    finally:
        graph.close()


class RouteFeed:
    """A bounded map feed that records every route it was asked to draw."""

    def __init__(self):
        self.routes = []

    def publish_route(self, points):
        self.routes.append(points)
        return True


def _navigation(junction):
    from types import SimpleNamespace

    from manifoldx.lines import Lines

    from contravia.stream.navigation import Navigation
    from contravia.stream.world import Terrain

    terrain = Terrain(junction / "island.ctr")
    engine = SimpleNamespace(origin=(0.0, 0.0), h=360, lines=Lines(), _desktop_ran=False)
    gps = Navigation(engine, terrain, terrain.streets, ElevatedSurface(terrain, terrain.streets))
    feed = RouteFeed()
    gps.map_feed = feed
    return gps, feed, terrain


def _settle(gps, timeout=5.0):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        gps.update(None)
        if gps.job is None:
            return
        sleep(0.01)
    raise AssertionError(f'route job did not settle: {gps.state()}')


def test_navigation_keeps_a_same_target_route_and_clears_a_changed_one(junction):
    from threading import Event

    gps, feed, terrain = _navigation(junction)
    start, accepted, changed = (1150, 1300), (1450, 1300), (1300, 1450)
    entered, release = Event(), Event()

    def route(from_point, to_point, cancelled):
        entered.set()
        release.wait(5)
        return np.array([[accepted[0], 11.0, accepted[1]], [1400.0, 11.0, accepted[1]]], float)

    gps._route = route
    try:
        gps.request(start, accepted, 'P')
        assert entered.wait(2)
        release.set()
        _settle(gps)
        assert gps.status == 'ready' and gps.points is not None
        kept = gps.points

        entered.clear()
        release.clear()
        gps.request(start, accepted, 'P')
        assert gps.status == 'searching'
        assert gps.points is kept, 'a recalculation for the same target must keep its accepted line'

        gps.request(start, changed, None)
        assert gps.points is None, 'a changed target must drop an incompatible line at once'
        assert feed.routes[-1] == [], 'the changed target must clear the drawn line even while searching'
        gps.clear()
        assert gps.status == 'idle' and gps.points is None
    finally:
        release.set()
        gps.close()
        terrain.close()


def test_navigation_ignores_a_zero_length_route_instead_of_failing(junction):
    gps, feed, terrain = _navigation(junction)
    gps._route = lambda *_: np.array([[1150.0, 11.0, 1300.0]], float)
    try:
        gps.request((1150, 1300), (1150, 1300), None)
        _settle(gps)
        assert gps.points is None
        assert gps.status == 'ready'
        assert gps.state()['segments'] == 0
        assert feed.routes[-1] == []
    finally:
        gps.close()
        terrain.close()


def test_navigation_discards_an_outdated_worker_result(junction):
    from threading import Event

    gps, _, terrain = _navigation(junction)
    start, first, second = (1150, 1300), (1450, 1300), (1300, 1450)
    first_entered, second_entered = Event(), Event()
    release_first, release_second = Event(), Event()

    def route(from_point, to_point, cancelled):
        if to_point == first:
            first_entered.set()
            release_first.wait(5)
            return np.array([[first[0], 11.0, first[1]], [first[0] + 1, 11.0, first[1]]], float)
        second_entered.set()
        release_second.wait(5)
        return np.array([[second[0], 11.0, second[1]], [second[0] + 1, 11.0, second[1]]], float)

    gps._route = route
    try:
        gps.request(start, first, None)
        assert first_entered.wait(2)
        gps.request(start, second, None)
        assert gps.points is None
        release_first.set()
        assert second_entered.wait(2)
        release_second.set()
        _settle(gps)
        assert gps.status == 'ready'
        np.testing.assert_allclose(gps.points[0], [second[0], 11.0, second[1]])
        assert gps.destination == second
        assert not any(row[0] == first[0] and row[2] == first[1] for row in gps.points), \
            'the outdated worker result must never become the drawn route'
    finally:
        release_first.set()
        release_second.set()
        gps.close()
        terrain.close()
