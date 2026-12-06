"""Build roofs and facade segments from the same mapped contours."""

from math import floor

import numpy as np
import shapely
from manifoldx.streaming import MeshData
from shapely.geometry import Polygon

from contravia.stream.quadtree import StreetStreamer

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
        prefetch = tuple(node for node in terrain.street_prefetch if node[0] <= MAX_LEVEL)
        self._follow(cut, prefetch, terrain.street_focus, True, x, z, height, view)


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


def mesh(records, terrain, level, a, b):
    """Give each whole record one owner at each visible level, including across seams."""
    size = terrain.cell * (1 << level)
    x0, z0 = (terrain.origin[0] * terrain.cell, terrain.origin[1] * terrain.cell)
    offset = np.array([x0 + a * size, z0 + b * size])
    positions, colours, planned = [], [], []

    def add(xz, y, colour):
        local = xz - offset
        positions.append(np.column_stack((local[:, 0], np.broadcast_to(y, len(xz)), local[:, 1])))
        colours.append(np.broadcast_to(colour, (len(xz), 3)))

    for building in records:
        x, z = building.origin
        if (floor((x - x0) / size), floor((z - z0) / size)) != (a, b):
            continue
        rings = iter(contours(building, terrain))
        if building.facade is not None:
            planned.append(_planned(building, rings, offset))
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
    vertices, normals, colors = [], [], []
    if positions:
        vertices.append(np.concatenate(positions).astype(np.float32))
        triangles = vertices[-1].reshape(-1, 3, 3)
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        length = np.linalg.norm(normal, axis=1)
        np.divide(normal, length[:, None], out=normal, where=length[:, None] > 0)
        normals.append(np.repeat(normal, 3, axis=0))
        colors.append(np.concatenate(colours).astype(np.float32))
    if planned:
        from contravia._contravia_frame import facade_vertices

        data = np.frombuffer(facade_vertices(planned), dtype="<f4").reshape(-1, 9)
        vertices.append(data[:, :3])
        normals.append(data[:, 3:6])
        colors.append(data[:, 6:])
    if not vertices:
        return None
    positions_out = np.concatenate(vertices)
    return MeshData(positions=positions_out, normals=np.concatenate(normals), colors=np.concatenate(colors),
                    indices=np.arange(len(positions_out), dtype=np.uint32))


def _planned(building, rings, offset):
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
            for a, b, foot_a, foot_b, (_, bays, kind) in zip(
                    points[:-1], points[1:], bottom[:-1], bottom[1:], spans, strict=True):
                walls.append((a, b, foot_a, foot_b, bays, kind == "street"))
    return (plan["color"], plan["roof_color"], base, base + plan["ground"],
            base + building.facade_roof, base + building.facade_top, plan["storeys"],
            APERTURES[plan["type"]], plan["type"] in ("colonial", "eclectic"), roof_faces, walls)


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
        for ring, bottom, _, roof in contours(building, terrain):
            a, b = ring[:-1], ring[1:]
            kept = ((np.maximum(a, b) >= low) & (np.minimum(a, b) <= high)).all(axis=1)
            kept &= (a != b).any(axis=1)
            edge_base = np.minimum(bottom[:-1], bottom[1:])
            obstacles.extend((edge.tolist(), (float(y), roof), 1.0)
                             for edge, y in zip(np.stack((a[kept], b[kept]), axis=1),
                                                edge_base[kept], strict=True))
    return obstacles
