"""Draw packed land while the first native map's terrain and portal cut prepares."""

from concurrent.futures import ThreadPoolExecutor
from math import ceil, floor, log2

from contravia.mapview import ground_at


def _tiles(terrain, camera, size):
    width, height = size
    corners = [ground_at(camera, x, y, width, height) for x in (0, width) for y in (0, height)]
    xs, zs = zip(*(point for point in corners if point is not None), (camera.x, camera.z))
    width = max(max(xs) - min(xs), max(zs) - min(zs))
    level = min(terrain.levels, max(1, ceil(log2(max(1, width / (2 * terrain.cell))))))
    side = terrain.cell * (1 << level)
    ox, oz = (value * terrain.cell for value in terrain.origin)
    for a in range(floor((min(xs) - ox) / side), floor((max(xs) - ox) / side) + 1):
        for b in range(floor((min(zs) - oz) / side), floor((max(zs) - oz) / side) + 1):
            if terrain.exists(level, a, b):
                yield level, a, b


def _build(terrain, camera, size, cover):
    patches = {}
    for node in _tiles(terrain, camera, size):
        mesh = terrain.mesh(*node, cover=cover)
        if mesh is not None:
            patches[node] = {key: value for key, value in mesh._asdict().items() if value is not None}
    return patches


def _covered(node, cut, ancestors, children):
    if node in cut or any(parent in cut for parent in ancestors(node)):
        return True
    if not node[0]:
        return False
    below = children(node)
    return bool(below) and all(_covered(child, cut, ancestors, children) for child in below)


class FirstMapCover:
    """One temporary map cut made from the same packed ground and shoreline as play."""

    def __init__(self, engine, terrain, camera, size, cover):
        self.engine = engine
        self.graphics = engine._graphics
        self.terrain = terrain
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="first-map-cover")
        self.build = self.worker.submit(_build, terrain, camera, size, cover)
        self.patches = None
        self.live = {}
        self.entered = False
        self.closed = False

    def reveal(self, material):
        if self.closed:
            return
        self.entered = True
        if self.patches is None:
            if not self.build.done():
                return
            self.patches = self.build.result()
        for node, geometry in list(self.patches.items()):
            key = (id(self), *node)
            version = next(self.engine._cell_versions)
            mesh = self.engine._mesh(geometry)
            x, z, _ = self.terrain.node_box(*node)
            if self.graphics.stream_commit(key, version, [(mesh, self.engine._material(material), None, None)],
                                           (x, 0.0, z), (), (), True):
                self.live[node] = version, mesh, geometry
                del self.patches[node]

    def retire_covered(self, ground, street):
        if ground is None or not self.live or ground._fade_receipt is not None:
            return
        cut = ground.drawn() - ground._results.keys()
        if street is not None:
            if street._fade_receipt is not None:
                return
            cut &= street.drawn() - street._results.keys()
        for node in tuple(self.live):
            if _covered(node, cut, ground._ancestors, ground._children):
                self._hide(node)

    def _hide(self, node):
        version, mesh, geometry = self.live.pop(node)
        self.graphics.stream_hide((id(self), *node), version)
        self.graphics.stream_discard_results([version])
        self.engine._registries["Mesh"].pop(id(geometry), None)
        self.graphics.stream_retire(mesh)

    def release(self):
        if self.closed:
            return
        self.closed = True
        if self.patches is not None:
            for geometry in self.patches.values():
                record = self.engine._registries["Mesh"].pop(id(geometry), None)
                if record is not None:
                    self.graphics.stream_retire(record[0])
            self.patches.clear()
        for node in tuple(self.live):
            self._hide(node)

    def close(self):
        self.release()
        self.worker.shutdown(cancel_futures=True)
