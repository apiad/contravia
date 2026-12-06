"""Pack mapped OSM building areas against the installed streaming street geometry."""

import json
import math
import os
import re
import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import shapely

from contravia import buildingtags
from contravia.geo import to_local
from contravia.landmarks import capitolio, focsa, gran_teatro, habana_libre, morro, nacional, plaza
from contravia.prepare import GREEN, NO_PARK, NOT_BUILT
from contravia.stream import sidewalks
from contravia.stream.building_store import FILENAME, VERSION
from contravia.stream.sidewalk_profile import VERSION as SIDEWALK_VERSION
from contravia.stream.streets import StreetSurface, _expand
from contravia.stream.world import Terrain

STOREY = 3.0
MASK_CELL = 800
LANDMARKS = {module.OSM_ID: module.NAME for module in (capitolio, focsa, gran_teatro, habana_libre, nacional)}
LANDMARKS.update({morro.CASTLE: morro.NAME, morro.ANNEX: morro.NAME,
                  plaza.TOWER: plaza.NAME, plaza.BASE: plaza.NAME, plaza.MINCOM: plaza.NAME})
PARK_POLICY = GREEN | NOT_BUILT | NO_PARK


def _scalar(value):
    """Parse a single nonnegative dimension, retaining the supplied units."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(.*?)\s*", value or "")
    return (float(match[1]), match[2].lower()) if match else (None, "")


def _metres(value):
    amount, units = _scalar(value)
    factors = {"": 1, "m": 1, "metre": 1, "metres": 1, "meter": 1, "meters": 1,
               "ft": 0.3048, "feet": 0.3048, "foot": 0.3048, "'": 0.3048}
    if amount is not None and units in factors:
        return amount * factors[units]
    imperial = re.fullmatch(r"\s*(\d+)\s*'\s*(\d+(?:\.\d+)?)\s*\"\s*", value or "")
    if imperial and float(imperial[2]) < 12:
        return float(imperial[1]) * 0.3048 + float(imperial[2]) * 0.0254
    return None


def _levels(value):
    number, units = _scalar(value)
    return number if not units else None


def _dimensions(tags):
    base = _metres(tags.get("min_height"))
    if base is not None:
        base_source = "min_height"
    elif (levels := _levels(tags.get("building:min_level"))) is not None:
        base, base_source = levels * STOREY, "building:min_level"
    else:
        base, base_source = 0.0, "ground"
    top = _metres(tags.get("height"))
    if top is not None and top > base:
        return base, top - base, base_source, "height"
    levels = _levels(tags.get("building:levels"))
    if levels is not None and levels * STOREY > base:
        return base, levels * STOREY - base, base_source, "building:levels"
    return base, STOREY, base_source, "default"


def _polygonal(shape):
    polygons = []
    for part in shapely.get_parts(shape):
        if part.geom_type == "Polygon" and part.area > 0:
            polygons.append(part)
        elif part.geom_type.startswith(("Multi", "GeometryCollection")):
            polygons.extend(_polygonal(part).geoms)
    return shapely.MultiPolygon(polygons)


def _area(area):
    """Read the same libosmium areas used by prepare, including every inner ring."""
    def project(ring):
        return to_local(*np.asarray([(node.lat, node.lon) for node in ring]).T)

    polygons = [shapely.Polygon(project(outer), [project(ring) for ring in area.inner_rings(outer)])
                for outer in area.outer_rings()]
    shape = shapely.MultiPolygon(polygons)
    if not shape.is_valid:
        shape = _polygonal(shapely.make_valid(shape))
    return shape


def _mask(surface, bounds):
    """Use normalized station ribbons, junction plates, sidewalks and portal cuts."""
    edges, nodes = [], set()
    pieces = surface._pieces(_expand(bounds, sidewalks.HALO), 0, detailed=True,
                             sidewalk_edges=edges, sidewalk_nodes=nodes)
    ground = [shape for shape, _, layer, _ in pieces if layer == 0]
    corners = list(surface._sidewalk_corners(nodes)) if edges else []
    bands, road = sidewalks.bands(ground, edges, corners, bounds)
    if road is None:
        road = shapely.union_all(shapely.make_valid(ground))
    opening = surface.structures.opening(bounds, 0)
    return shapely.intersection(
        shapely.union_all([road, opening, *(shape for shape, _ in bands)]), shapely.box(*bounds)
    )


def build(pbf, terrain_folder, out_folder, *, around=None, facades=False):
    """Write an atomic building layer, optionally limited to a pilot cell neighborhood."""
    import osmium

    source, output = Path(terrain_folder).resolve(), Path(out_folder)
    output.mkdir(parents=True, exist_ok=True)
    # Older graphs may generate a sidewalk cache. Give that cache a private folder.
    with TemporaryDirectory(prefix=".building-input-", dir=output) as cache:
        folder = Path(cache)
        files = ("island.ctr", "streets.ctg", "shore.src", "water.src", "causeways.src",
                 f"streets.sidewalk-v{SIDEWALK_VERSION}")
        for name in files:
            if (source / name).is_file():
                (folder / name).symlink_to(source / name)
        terrain = Terrain(folder / "island.ctr")
        try:
            if terrain.streets is None or not terrain.streets.road_rules:
                raise ValueError("the building layer requires a normalized streets.ctg")
            return _build(osmium, pbf, terrain, output, around, facades)
        finally:
            terrain.close()


def _build(osmium, pbf, terrain, folder, around, facades):
    surface = StreetSurface(terrain, terrain.streets)
    origin = tuple(value * terrain.cell for value in terrain.origin)
    pilot = None
    if around is not None:
        x, z = to_local(*around)
        x, z = math.floor(x / terrain.cell) * terrain.cell, math.floor(z / terrain.cell) * terrain.cell
        pilot = shapely.box(x - terrain.cell, z - terrain.cell, x + 2 * terrain.cell, z + 2 * terrain.cell)

    @lru_cache(maxsize=256)
    def mask(x, z):
        x, z = x * MASK_CELL, z * MASK_CELL
        return _mask(surface, (x, z, x + MASK_CELL, z + MASK_CELL))

    counts = Counter()

    candidates = {}
    areas, policies = [], []
    outer_ways = {}

    class Areas(osmium.SimpleHandler):
        def relation(self, relation):
            if relation.tags.get("building") not in (None, "", "no"):
                outer_ways[relation.id] = tuple(member.ref for member in relation.members
                                                if member.type == "w" and member.role in ("", "outer"))

        def area(self, area):
            building = area.tags.get("building") not in (None, "", "no")
            policy = sorted((key, value) for key, value in PARK_POLICY if area.tags.get(key) == value)
            if not (building or policy):
                return
            counts["mapped"] += building
            shape = _area(area)
            if shape.is_empty:
                counts["empty_geometry"] += building
                return
            if pilot is not None and not shape.intersects(pilot):
                return
            if policy:
                areas.append(shape)
                policies.append(policy)
            if building:
                tags = buildingtags.kept(area.tags)
                for name in ("min_height", "building:min_level"):
                    if name in area.tags:
                        tags[name] = area.tags[name]
                source = "way" if area.from_way() else "relation"
                candidates[source, area.orig_id()] = (shape, tags)

    Areas().apply_file(str(pbf), locations=True)
    for relation, ways in outer_ways.items():
        member = candidates.get(("relation", relation))
        if member is None:
            continue
        shape, _ = member
        # A separately tagged closed outline is the same building only if
        # the relation covers its shell. Independent building outlines survive.
        shells = shapely.union_all([shapely.Polygon(poly.exterior) for poly in shape.geoms])
        for way in ways:
            member = candidates.get(("way", way))
            if member is not None and shells.covers(member[0]):
                del candidates["way", way]
                counts["duplicate_outer_way"] += 1
    tree = shapely.STRtree(areas)

    def bucket(key):
        shape, _ = candidates[key]
        x, z, _, _ = shape.bounds
        return math.floor(x / MASK_CELL), math.floor(z / MASK_CELL), key

    def write_record(db, key):
        shape, tags = candidates.pop(key)
        source, osm_id = key
        x0, z0, x1, z1 = (math.floor(v / MASK_CELL) for v in shape.bounds)
        exclusions = [mask(x, z) for x in range(x0, x1 + 1) for z in range(z0, z1 + 1)]
        overlaps = [exclusion for exclusion in exclusions if exclusion.intersects(shape)]
        if overlaps:
            counts["road_clipped"] += 1
            shape = _polygonal(shape.difference(shapely.union_all(overlaps)))
        if shape.is_empty:
            counts["road_removed"] += 1
            return
        shape = shapely.orient_polygons(shapely.normalize(shape), exterior_cw=True)
        point = shape.representative_point()
        x, z = point.x, point.y
        base, height, base_source, height_source = _dimensions(tags)
        ident = f"{source}/{osm_id}"
        policy = sorted({f"{tag}={value}" for index in tree.query(point, predicate="within")
                         for tag, value in policies[index]})
        provenance = {"tags": tags, "base": base_source, "height": height_source, "landuse": policy}
        style = buildingtags.KINDS[buildingtags.kind(tags["building"])]
        landmark = LANDMARKS.get(osm_id)
        payload = (ident, x, z, float(terrain.height(x, z)), base, height,
                   shapely.to_wkb(shape, byte_order=1), json.dumps(provenance, sort_keys=True),
                   style, landmark)
        rowid = db.execute("INSERT INTO buildings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", payload).lastrowid
        x0, z0, x1, z1 = shape.bounds
        db.execute("INSERT INTO bounds VALUES (?, ?, ?, ?, ?)", (rowid, x0, x1, z0, z1))
        counts["written"] += 1
        counts[source] += 1
        counts["multipolygon"] += len(shape.geoms) > 1
        counts["courtyard"] += any(poly.interiors for poly in shape.geoms)
        counts["landmark"] += landmark is not None
        counts["height_source:" + height_source] += 1

    with NamedTemporaryFile(prefix=".buildings-", dir=folder, delete=False) as temp:
        path = Path(temp.name)
    try:
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(f"""
                PRAGMA user_version = {VERSION};
                CREATE TABLE grid (x REAL, z REAL, cell REAL);
                CREATE TABLE buildings (id TEXT UNIQUE, x REAL, z REAL, ground REAL, base REAL, height REAL,
                                        shape BLOB, provenance TEXT, style TEXT, landmark TEXT);
                CREATE VIRTUAL TABLE bounds USING rtree(rowid, x0, x1, z0, z1);
            """)
            db.execute("INSERT INTO grid VALUES (?, ?, ?)", (*origin, terrain.cell))
            keys = sorted(candidates, key=bucket)
            for index, key in enumerate(keys, 1):
                write_record(db, key)
                if index % 10_000 == 0:
                    print(f"Processed {index} / {len(keys)} building footprints", flush=True)
            if facades:
                from contravia.stream.facade_pack import compile_plans

                counts["facades"] = compile_plans(db, pbf, terrain.path.parent / "streets.ctg", mask)
        os.replace(path, folder / FILENAME)
    finally:
        path.unlink(missing_ok=True)
    return dict(counts)
