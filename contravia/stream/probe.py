"""Check consecutive wheel contacts over every structure intersecting a province."""

from contextlib import closing
from pathlib import Path

import numpy as np
import shapely

from contravia.geo import PROVINCES, to_local

STEP = 0.1
MAX_STEP = 0.05


def province_shapes(pbf):
    """Read the same OSM province relations as the built-island packer."""
    import osmium

    names = dict(PROVINCES)
    shapes = {}

    def ring(nodes):
        lat, lon = zip(*((n.lat, n.lon) for n in nodes), strict=True)
        return to_local(lat, lon)

    class Boundaries(osmium.SimpleHandler):
        def area(self, area):
            name = area.tags.get("name")
            if name not in names or area.from_way() or area.tags.get("admin_level") != "4":
                return
            if area.tags.get("boundary") != "administrative":
                return
            polygons = [shapely.Polygon(ring(outer), [ring(inner) for inner in area.inner_rings(outer)])
                        for outer in area.outer_rings()]
            shapes.setdefault(name, []).extend(polygons)

    Boundaries().apply_file(str(pbf), locations=True)
    return {name: shapely.union_all(shapely.make_valid(polys)) for name, polys in shapes.items()}


def wheel_steps(surface, ref, spacing=STEP):
    """Measure the rendered road at intervals no longer than the probe spacing."""
    curve = surface._alignment(ref)
    stations = np.linspace(0, curve.length, max(2, int(np.ceil(curve.length / spacing)) + 1))
    points, _ = curve.sample(stations)
    expected = surface.route_height(ref, stations, points)
    heights = np.array([surface._contact_height(x, z, y) for (x, z), y in zip(points, expected)], dtype=float)
    if np.any(~np.isfinite(heights)):
        return float("inf")
    # Detect a continuous run on the wrong deck as well as a lost contact.
    if np.max(abs(heights - expected)) > 1:
        return float("inf")
    return float(np.max(abs(np.diff(heights))))


def run(folder, province, pbf=None):
    """Print every failed link and return the probe's exit code."""
    from contravia.stream.streets import StreetSurface
    from contravia.stream.world import Terrain

    with closing(Terrain(Path(folder) / "island.ctr")) as terrain:
        graph = terrain.streets
        if graph is None:
            raise ValueError("The stream data has no streets.ctg")
        if pbf is None:
            packed = graph.province_shapes.get(province)
            if packed is None:
                raise ValueError("The street graph has no province boundaries. Pass --osm with the source PBF.")
            boundary = shapely.from_wkb(packed)
        else:
            boundary = province_shapes(pbf).get(province)
            if boundary is None:
                raise ValueError(f"No boundary for {province} in {pbf}")
        surface = StreetSurface(terrain, graph)
        count, failed, worst = 0, 0, 0.0
        for ref in graph.query(boundary.bounds):
            if not surface._layer(ref):
                continue
            curve = surface._alignment(ref)
            if curve.length <= 1e-8:
                continue
            points, _ = curve.sample(curve.stations(4.0))
            if not shapely.intersects(boundary, shapely.LineString(points)):
                continue
            delta = wheel_steps(surface, ref)
            count += 1
            worst = max(worst, delta)
            if delta > MAX_STEP:
                failed += 1
                print(f"{graph.edge(ref)['id']} ({graph.profile(ref)['structure']}): {delta:.4f} m", flush=True)
        print(f"{count} structures, {failed} over {MAX_STEP:.2f} m, worst step {worst:.4f} m")
        return int(bool(failed))
