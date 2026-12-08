"""Build roofs and facade segments from the same mapped contours."""

from itertools import chain
from math import floor
from zlib import crc32

import numpy as np
import shapely
from manifoldx.streaming import MeshData
from shapely.geometry import Polygon

from contravia.landmarks import capitolio
from contravia.mesh import MeshBuilder, signed_area
from contravia.rules import detail, facades
from contravia.stream.quadtree import StreetStreamer
from contravia.terrain import seat

MAX_LEVEL = 2

# Aperture width, sill and head as fractions of a bay or storey, and trim brightness.
APERTURES = {
    "colonial": (0.46, 0.14, 0.80, 1.24),
    "eclectic": (0.44, 0.16, 0.78, 1.28),
    "vedado": (0.56, 0.25, 0.75, 1.15),
    "tower": (0.92, 0.27, 0.82, 1.07),
    "prefab": (0.42, 0.30, 0.72, 1.10),
    "suburban": (0.42, 0.30, 0.75, 1.18),
    "warehouse": (0.55, 0.76, 0.88, 1.10),
}


class BuildingStreamer(StreetStreamer):
    """Follow the close terrain cut and leave more distant nodes to the map."""

    def follow(self, terrain, x, z, height, *, view=None):
        if terrain is None:
            super().follow(None, x, z, height, view=view)
            return
        cut = {node for node in terrain.drawn() if node[0] <= MAX_LEVEL}
        # Buildings do not gate terrain transitions. An unready terrain cut
        # can otherwise keep several levels of speculative building meshes
        # resident even though none of them can be published yet.
        local = terrain.street_focus
        prefetch = (local,) if local is not None and local[0] <= MAX_LEVEL else ()
        self._follow(cut, prefetch, local, True, x, z, height, view)


def contours(building, terrain):
    """Yield each closed component and the vertical spans of its wall edges."""
    base = building.ground_m + building.base_m
    top = base + (building.height_m if building.facade_top is None else building.facade_top)
    for polygon in building.polygons:
        rings = [np.asarray(ring, dtype=float) * (1, -1) + building.origin for ring in polygon]
        for ring in rings:
            bottom = np.full(len(ring), base)
            if building.base_m <= 0:
                ground = terrain.height(ring[:, 0], ring[:, 1]) - 0.05
                bottom = np.minimum(bottom, ground)
            yield ring, bottom, base, top


def _capitolio_rings(building):
    return tuple(np.asarray(polygon[0][:-1]) * (1, -1) + building.origin for polygon in building.polygons)


def _capitolio_model(building, terrain, builder):
    footprint = max(_capitolio_rings(building), key=lambda ring: abs(signed_area(ring)))
    capitolio.add_model(builder, footprint, seat(footprint, terrain))


def capitolio_bounds(folder, terrain, x, z):
    """Use the streamed landmark's own geometry for its collectible camera box."""
    from contravia.stream.building_store import BuildingStore

    with BuildingStore.discover(folder) as store:
        records = store.around((x - 120, z - 120, x + 120, z + 120))
    for building in records:
        if building.id == capitolio.FOOTPRINT_ID:
            builder = MeshBuilder()
            mark = builder.mark()
            _capitolio_model(building, terrain, builder)
            return builder.bounds_since(mark)
    return None


def mesh(records, terrain, level, a, b):
    """Give each whole record one owner at each visible level, including across seams."""
    size = terrain.cell * (1 << level)
    x0, z0 = (terrain.origin[0] * terrain.cell, terrain.origin[1] * terrain.cell)
    offset = np.array([x0 + a * size, z0 + b * size])
    positions, colours, planned = [], [], []
    landmarks = MeshBuilder()

    def add(xz, y, colour):
        local = xz - offset
        positions.append(np.column_stack((local[:, 0], np.broadcast_to(y, len(xz)), local[:, 1])))
        colours.append(np.broadcast_to(colour, (len(xz), 3)))

    for building in records:
        x, z = building.origin
        if (floor((x - x0) / size), floor((z - z0) / size)) != (a, b):
            continue
        if building.id == capitolio.FOOTPRINT_ID:
            _capitolio_model(building, terrain, landmarks)
            continue
        rings = iter(contours(building, terrain))
        if building.facade is not None:
            planned.append(_planned(building, rings, offset, level == 0))
            continue
        variant = sum(building.id.encode()) % 7
        wall = np.array((0.69, 0.56, 0.42)) + variant * 0.028
        for polygon in building.polygons:
            component = [next(rings) for _ in polygon]
            outer, *holes = [ring for ring, _, _, _ in component]
            _, _, base, roof = component[0]
            faces = shapely.orient_polygons(
                shapely.constrained_delaunay_triangles(Polygon(outer, holes)), exterior_cw=True)
            xz = shapely.get_coordinates(faces).reshape(-1, 4, 2)[:, :3].reshape(-1, 2)
            add(xz, roof, wall * (0.77, 0.76, 0.76))
            for ring, bottom, _, _ in component:
                edge = np.stack((ring[:-1], ring[1:]), axis=1)
                xz = edge[:, (0, 1, 1, 0, 1, 0)].reshape(-1, 2)
                add(xz, np.tile((base, base, roof, base, roof, roof), len(edge)), wall)
                if np.any(bottom < base):
                    skirt = np.column_stack((bottom[:-1], bottom[1:], np.full(len(edge), base),
                                             bottom[:-1], np.full(len(edge), base), np.full(len(edge), base)))
                    add(xz, skirt.ravel(), wall * 0.68)
    vertices, normals, colors, indices = [], [], [], []
    if positions:
        vertices.append(np.concatenate(positions).astype(np.float32))
        triangles = vertices[-1].reshape(-1, 3, 3)
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        length = np.linalg.norm(normal, axis=1)
        np.divide(normal, length[:, None], out=normal, where=length[:, None] > 0)
        normals.append(np.repeat(normal, 3, axis=0))
        colors.append(np.concatenate(colours).astype(np.float32))
        indices.append(np.arange(len(vertices[0]), dtype=np.uint32))
    if planned:
        from contravia._contravia_frame import facade_vertices

        raw_vertices, raw_indices = facade_vertices(planned)
        data = np.frombuffer(raw_vertices, dtype="<f4").reshape(-1, 9)
        index = np.frombuffer(raw_indices, dtype="<u4")
        indices.append(index + sum(map(len, vertices)))
        vertices.append(data[:, :3])
        normals.append(data[:, 3:6])
        colors.append(data[:, 6:])
    model = landmarks.to_meshdata(*offset)
    if len(model.positions):
        indices.append(model.indices + sum(map(len, vertices)))
        vertices.append(model.positions)
        normals.append(model.normals)
        colors.append(model.colors)
    if not vertices:
        return None
    return MeshData(positions=np.concatenate(vertices), normals=np.concatenate(normals), colors=np.concatenate(colors),
                    indices=np.concatenate(indices))


def _planned(building, rings, offset, near):
    """Prepare roof topology and foundation samples for one batched native worker call."""
    plan = building.facade
    base = building.ground_m + building.base_m
    roof_faces, walls = [], []
    for polygon, sides in zip(building.polygons, plan["sides"], strict=True):
        contours_local = [next(rings) for _ in polygon]
        outer, *holes = [ring - offset for ring, _, _, _ in contours_local]
        faces = shapely.orient_polygons(
            shapely.constrained_delaunay_triangles(Polygon(outer, holes)), exterior_cw=True)
        roof_faces.extend(shapely.get_coordinates(faces).reshape(-1, 4, 2)[:, :3].reshape(-1, 2).tolist())
        for (ring, bottom, _, _), spans in zip(contours_local, sides, strict=True):
            points = (ring - offset).tolist()
            for a, b, foot_a, foot_b, span in zip(
                    points[:-1], points[1:], bottom[:-1], bottom[1:], spans, strict=True):
                identity, bays, kind = span[:3]
                clearance, portal = span[3:] if len(span) > 3 else (0.0, False)
                walls.append((a, b, foot_a, foot_b, bays, kind == "street", clearance,
                              portal, kind == "party", crc32(identity.encode())))
    kind = plan["type"]
    dressed = None
    if plan.get("details"):
        style = detail.STYLES[kind]
        native_style = (style.floor_cornice, style.roof_cornice, (None, "bay", "band").index(style.balconies),
                        style.sills, style.tanks, style.coping)
        dressed = (native_style, crc32(building.id.encode()), plan["tanks"], near, kind == "suburban")
    return (plan["color"], plan["roof_color"], base, base + plan["ground"],
            base + building.facade_roof, base + building.facade_top, plan["storeys"],
            APERTURES[kind], kind in ("colonial", "eclectic"), roof_faces, walls, dressed)


def node_mesh(folder, terrain, level, a, b):
    """Read and prepare one renderer job with an independent reader."""
    if level > MAX_LEVEL:
        return None
    from contravia.stream.building_store import BuildingStore

    with BuildingStore.discover(folder) as store:
        return mesh(store.at(level, a, b), terrain, level, a, b)


def tile_obstacles(folder, terrain, bounds):
    """Return solid ready-to-install facades touching the contact tile."""
    from contravia.stream.building_store import BuildingStore

    low = np.array(bounds[:2])
    high = np.array(bounds[2:])
    with BuildingStore.discover(folder) as store:
        records = store.around(bounds)
    obstacles = []
    for building in records:
        if building.id == capitolio.FOOTPRINT_ID:
            plan = {}
            footprint = max(_capitolio_rings(building), key=lambda ring: abs(signed_area(ring)))
            foot = seat(footprint, terrain)
            ring = np.vstack((footprint, footprint[0]))
            rings = ((ring, np.full(len(ring), foot), foot, foot + capitolio.WALL_HEIGHT),)
        else:
            plan = building.facade or {}
            rings = tuple(contours(building, terrain))
        spans = tuple(chain.from_iterable(plan.get("sides", ()))) if plan.get("portal") else (None,) * len(rings)
        for (ring, bottom, base, roof), sides in zip(rings, spans, strict=True):
            a, b = ring[:-1], ring[1:]
            kept = ((np.maximum(a, b) + facades.PORTAL_DEPTH >= low) & (np.minimum(a, b) - facades.PORTAL_DEPTH <= high)).all(axis=1)
            kept &= (a != b).any(axis=1)
            for i in np.flatnonzero(kept):
                y = float(min(bottom[i], bottom[i + 1]))
                if sides is not None and sides[i][4]:
                    lines = portal_lines(a[i], b[i], sides[i][1])
                    obstacles.extend((edge.tolist(), (y, base + plan["ground"]), 1.0)
                                     for edge in lines if _touches(edge, low, high))
                    if _touches((a[i], b[i]), low, high):
                        obstacles.append(([a[i].tolist(), b[i].tolist()], (base + plan["ground"], roof), 1.0))
                elif _touches((a[i], b[i]), low, high):
                    obstacles.append(([a[i].tolist(), b[i].tolist()], (y, roof), 1.0))
    return obstacles


def portal_lines(a, b, bays):
    """Project the native portal's local contact outline into world coordinates."""
    from contravia._contravia_frame import portal_contact

    delta = b - a
    length = np.linalg.norm(delta)
    along = delta / length
    outward = np.array((-along[1], along[0]))
    return a + np.asarray(portal_contact(length, bays)) @ np.stack((along, outward))


def _touches(edge, low, high):
    a, b = edge
    return ((np.maximum(a, b) >= low) & (np.minimum(a, b) <= high)).all()
