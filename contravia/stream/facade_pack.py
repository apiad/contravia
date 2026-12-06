"""Compile the facade grammar into the mapped building layer before play."""

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import shapely

from contravia import buildingtags, regions
from contravia.rules import detail, facades
from contravia.stream.building_pack import MASK_CELL, StreetSurface, Terrain, _area, _levels, _mask
from contravia.stream.building_store import FACADE_VERSION
from contravia.stream.street_graph import StreetGraph


def _zones(pbf):
    """Read the same municipio boundaries and shaped regions as the facade grammar."""
    import osmium

    shapes, _ = regions.read(pbf, regions.named())
    zones = regions.Regions.load(src=shapes)
    names, polygons = [], []

    class Boundaries(osmium.SimpleHandler):
        def area(self, area):
            tags = area.tags
            name = tags.get("name")
            if (not area.from_way() and tags.get("boundary") == "administrative"
                    and tags.get("admin_level") == "6" and name in zones.by_muni):
                names.append(name)
                polygons.append(_area(area))

    Boundaries().apply_file(str(pbf), locations=True)
    tree = shapely.STRtree(polygons)

    def at(x, z):
        hits = tree.query(shapely.Point(x, z), predicate="within")
        muni = names[min(hits)] if len(hits) else None
        return zones.at(x, z, muni)

    return at


def _plan(ident, height, provenance, params, area):
    tags = provenance["tags"]
    source = provenance["height"]
    levels = _levels(tags.get("building:levels"))
    min_level = _levels(tags.get("building:min_level"))
    occupied = levels - (min_level or 0) if levels is not None else 0
    attrs = (buildingtags.kind(tags.get("building")), occupied if occupied > 0 else np.nan,
             height if source == "height" else np.nan,
             sum(bit for key, bit in buildingtags.USE.items() if key in tags))
    plan = facades.plan(int(ident.split("/")[1]), attrs, params, area)
    if source == "height":
        scale = height / plan.roof
        plan = replace(plan, ground=plan.ground * scale, floor=plan.floor * scale)
    return plan


def _edge(polygon, a, b, bays, street, eligible, style, neighbors, clearance):
    """Check the inward recess and the outward envelope of potential trim."""
    length = np.linalg.norm(b - a)
    if length < 2:
        return 0.0, False, False
    along = (b - a) / length
    out = np.array((-along[1], along[0]))

    def strip(margin, depth):
        first, last = a + along * margin, b - along * margin
        return shapely.Polygon((first, last, last + out * depth, first + out * depth))

    def intersects(footprint, obstacles):
        return any(footprint.intersects(n) and footprint.intersection(n).area > 1e-5 for n in obstacles)

    party = intersects(strip(0.04, 0.08), neighbors)
    depths = {0.0}
    if not party:
        depths.update(cornice[0] for cornice in (style.floor_cornice, style.roof_cornice) if cornice)
        if style.coping or (street and style.sills):
            depths.add(0.16)
        if street and style.balconies:
            depths.add(0.8 if style.balconies == "bay" else 0.9)
    depth = next(d for d in sorted(depths, reverse=True)
                 if not d or not intersects(strip(0.04, d), (*neighbors, *clearance())))
    portal = False
    if eligible and street and not party and (length - 1.6 - facades.COLUMN) / bays - facades.COLUMN >= 2.25:
        recess = strip(0.8, -facades.PORTAL_DEPTH)
        portal = polygon.buffer(1e-6).covers(recess) and not intersects(recess, neighbors)
    return depth, bool(portal), party


def _sides(ident, shape, roads, plan, neighbors, clearance, *, grounded):
    components = []
    for component, polygon in enumerate(shape.geoms):
        rings = []
        for index, boundary in enumerate((polygon.exterior, *polygon.interiors)):
            ring = np.asarray(boundary.coords)[:-1]
            lengths = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
            street = facades.portal_walls(ring, roads, min_width=0, outward_only=True) if index == 0 else np.zeros(len(ring), bool)
            eligible = (facades.portal_walls(ring, roads, outward_only=True) if index == 0 and plan.portal
                        and grounded and plan.ground >= 2.7 else np.zeros(len(ring), bool))
            spans = []
            style = detail.STYLES[plan.type]
            for side, (bays, front, portal) in enumerate(zip(
                    np.maximum(1, np.rint(lengths / plan.bay)), street, eligible, strict=True)):
                depth, opened, party = (0.0, False, False) if index else _edge(
                    polygon, ring[side], ring[(side + 1) % len(ring)], int(bays), front,
                    portal, style, neighbors, clearance)
                kind = "courtyard" if index else "party" if party else "street" if front else "outer"
                spans.append((f"{ident}:{component}:{index}:{side}", int(bays), kind, depth, opened))
            rings.append(spans)
        components.append(rings)
    return components


def compile_plans(db, pbf, streets, mask):
    """Replace the plans transactionally in a private building database."""
    zone = _zones(pbf)
    graph = StreetGraph(streets)

    @lru_cache(maxsize=256)
    def road(ref):
        profile = graph.profile(ref)
        if profile["layer"]:
            return ()
        edge = graph.edge(ref)
        points = [graph.nodes[edge["a"]]["xz"], *edge["knots"], graph.nodes[edge["b"]]["xz"]]
        return tuple((*a, *b, profile["width_m"]) for a, b in pairwise(points))

    @lru_cache(maxsize=32)
    def roads(a, b):
        refs = graph.query((a * 200 - 40, b * 200 - 40, a * 200 + 240, b * 200 + 240))
        return np.array([segment for ref in refs for segment in road(ref)]).reshape(-1, 5)

    try:
        db.execute("DROP TABLE IF EXISTS facade_plans")
        db.execute("CREATE TABLE facade_plans (id TEXT PRIMARY KEY, version INTEGER, roof REAL, top REAL, plan TEXT)")
        rows = db.execute("SELECT rowid, id, x, z, base, height, shape, provenance FROM buildings ORDER BY rowid")
        count = 0
        for rowid, ident, x, z, base, height, wkb, provenance in rows:
            shape = shapely.from_wkb(wkb)
            provenance = json.loads(provenance)
            params = zone(x, z)
            plan = _plan(ident, height, provenance, params, shape.area)
            payload = asdict(plan)
            payload["details"] = True
            payload["regions"] = params.regions
            payload["height_source"] = provenance["height"]
            x0, z0, x1, z1 = shape.bounds
            neighbors = [shapely.from_wkb(wkb) for wkb, in db.execute("""
                SELECT b.shape FROM bounds i JOIN buildings b ON b.rowid = i.rowid
                WHERE i.x0 < ? AND i.x1 > ? AND i.z0 < ? AND i.z1 > ? AND i.rowid != ?
            """, (x1 + 1, x0 - 1, z1 + 1, z0 - 1, rowid))]
            payload["tanks"] = not any(shape.intersection(n).area > 1e-5 for n in neighbors)
            nearby = roads(int(x // 200), int(z // 200))
            @lru_cache(maxsize=1)
            def clearance():
                return tuple(mask(i, j)
                             for i in range(int((x0 - 1) // MASK_CELL), int((x1 + 1) // MASK_CELL) + 1)
                             for j in range(int((z0 - 1) // MASK_CELL), int((z1 + 1) // MASK_CELL) + 1))

            payload["sides"] = _sides(ident, shape, nearby, plan, neighbors, clearance, grounded=base <= 0)
            db.execute("INSERT INTO facade_plans VALUES (?, ?, ?, ?, ?)",
                       (ident, FACADE_VERSION, plan.roof, plan.height, json.dumps(payload, separators=(",", ":"))))
            count += 1
            if count % 25_000 == 0:
                print(f"Compiled {count} facade plans", flush=True)
        return count
    finally:
        graph.close()


def derive(pbf, streets, source, out):
    """Publish a new facade-enabled copy without modifying the source building layer."""
    from os import replace
    from tempfile import NamedTemporaryFile

    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".facade-buildings-", dir=output, delete=False) as temp:
        path = Path(temp.name)
    try:
        uri = Path(source).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as original, closing(sqlite3.connect(path)) as db:
            original.backup(db)
            terrain = Terrain(Path(streets).parent / "island.ctr")
            try:
                surface = StreetSurface(terrain, terrain.streets)

                @lru_cache(maxsize=256)
                def mask(i, j):
                    x, z = i * MASK_CELL, j * MASK_CELL
                    return _mask(surface, (x, z, x + MASK_CELL, z + MASK_CELL))

                with db:
                    count = compile_plans(db, pbf, streets, mask)
            finally:
                terrain.close()
        replace(path, output / "buildings.sqlite")
        return {"facades": count}
    finally:
        path.unlink(missing_ok=True)
