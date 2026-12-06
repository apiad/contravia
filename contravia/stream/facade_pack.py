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
from contravia.rules import facades
from contravia.stream.building_pack import _area, _levels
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


def _sides(ident, shape, roads, plan):
    components = []
    for component, polygon in enumerate(shape.geoms):
        rings = []
        for index, boundary in enumerate((polygon.exterior, *polygon.interiors)):
            ring = np.asarray(boundary.coords)[:-1]
            lengths = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
            street = facades.portal_walls(ring, roads, min_width=0) if index == 0 else np.zeros(len(ring), bool)
            rings.append([
                (f"{ident}:{component}:{index}:{side}", int(bays), "courtyard" if index else
                 ("street" if front else "outer"))
                for side, (bays, front) in enumerate(zip(np.maximum(1, np.rint(lengths / plan.bay)), street, strict=True))
            ])
        components.append(rings)
    return components


def compile_plans(db, pbf, streets):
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
        rows = db.execute("SELECT id, x, z, height, shape, provenance FROM buildings ORDER BY rowid")
        count = 0
        for ident, x, z, height, wkb, provenance in rows:
            shape = shapely.from_wkb(wkb)
            provenance = json.loads(provenance)
            params = zone(x, z)
            plan = _plan(ident, height, provenance, params, shape.area)
            payload = asdict(plan)
            del payload["portal"]
            payload["regions"] = params.regions
            payload["height_source"] = provenance["height"]
            payload["sides"] = _sides(ident, shape, roads(int(x // 200), int(z // 200)), plan)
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
            with db:
                count = compile_plans(db, pbf, streets)
        replace(path, output / "buildings.sqlite")
        return {"facades": count}
    finally:
        path.unlink(missing_ok=True)
