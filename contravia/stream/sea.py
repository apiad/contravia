"""Keep the last sea mesh visible until the next tunnel aperture is resident."""

from math import floor

from contravia.stream.materials import sea_mesh


class SeaStream:
    def __init__(self, engine, material, centre, warmup, cell):
        self.engine = engine
        self.graphics = engine._graphics
        self.material = material
        self.centre = centre
        self.warmup = warmup
        self.cell = cell
        self.key = (id(self), 0, 0, 0)
        self.location = None
        self.has_opening = False
        self.live = None
        self.pending = None
        self.queued = None

    def start(self):
        self.queued = self._prepare(None)
        self._submit()

    def _prepare(self, opening):
        centre = self.centre if opening is None else opening.centroid.coords[0]
        mesh = sea_mesh(opening=opening, origin=centre)
        return next(self.engine._cell_versions), self.engine._mesh(mesh), mesh, centre

    def _submit(self):
        if self.pending is not None or self.queued is None:
            return
        version, mesh, _, (x, z) = self.queued
        material = self.engine._material(self.material)
        if self.graphics.stream_commit(self.key, version, [(mesh, material, None, None)],
                                       (x, 0.0, z), [], [], True):
            self.pending, self.queued = self.queued, None

    def _retire(self, cell):
        _, mesh, geometry, _ = cell
        self.engine._registries["Mesh"].pop(id(geometry), None)
        self.graphics.stream_retire(mesh)

    def focus(self, x, z):
        if self.pending is not None and self.graphics.stream_result(self.pending[0]):
            if self.live is not None:
                self._retire(self.live)
            self.live, self.pending = self.pending, None
        location = floor(x / self.cell), floor(z / self.cell)
        if self.warmup is not None and location != self.location:
            opening = self.warmup.focus(x, z)
            if opening is not None:
                self.location = location
                uncovered = not opening.is_empty
                if uncovered or self.has_opening:
                    if self.queued is not None:
                        self._retire(self.queued)
                    self.queued = self._prepare(opening if uncovered else None)
                    self.has_opening = uncovered
        self._submit()

    def close(self):
        for cell in (self.live, self.pending):
            if cell is not None:
                self.graphics.stream_hide(self.key, cell[0])
                self.graphics.stream_discard_results([cell[0]])
                self._retire(cell)
        if self.queued is not None:
            self._retire(self.queued)
        self.live = self.pending = self.queued = None
