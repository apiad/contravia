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
        self.staged = None
        self.staged_submitted = self.staged_ready = False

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
        if self._commit(self.key, self.queued, 1.0):
            self.pending, self.queued = self.queued, None

    def _commit(self, key, cell, fade):
        version, mesh, _, (x, z) = cell
        material = self.engine._material(self.material)
        return self.graphics.stream_commit(key, version, [(mesh, material, fade, None)],
                                           (x, 0.0, z), [], [], True)

    def _retire(self, cell):
        _, mesh, geometry, _ = cell
        self.engine._registries["Mesh"].pop(id(geometry), None)
        self.graphics.stream_retire(mesh)

    def _advance(self):
        if self.pending is not None and self.graphics.stream_result(self.pending[0]):
            if self.live is not None:
                self._retire(self.live)
            self.live, self.pending = self.pending, None

    def stage_aperture(self, x, z):
        """Return the two water cells once the replacement can join a visibility switch."""
        self._advance()
        self._submit()
        if self.live is None or self.pending is not None:
            return None
        location = floor(x / self.cell), floor(z / self.cell)
        if self.warmup is None or self.location == location:
            return (), ()
        if self.staged is None:
            opening = self.warmup.focus(x, z)
            if opening is None:
                return None
            if opening.is_empty and not self.has_opening:
                self.location = location
                return (), ()
            key = (id(self), 0, 0, 1 - self.key[-1])
            cell = self._prepare(None if opening.is_empty else opening)
            self.staged = key, cell, location, not opening.is_empty
        if not self.staged_submitted:
            key, cell, _, _ = self.staged
            self.staged_submitted = self._commit(key, cell, 0.0)
        if not self.staged_ready and self.staged_submitted:
            self.staged_ready = bool(self.graphics.stream_result(self.staged[1][0]))
        if not self.staged_ready:
            return None
        key, cell, _, _ = self.staged
        return ((key, cell[0]),), ((self.key, self.live[0]),)

    def accept_aperture(self):
        if self.staged is not None:
            self._hide(self.key, self.live)
            self.key, self.live, self.location, self.has_opening = self.staged
            self.staged = None
            self.staged_submitted = self.staged_ready = False

    def cancel_aperture(self):
        if self.staged is not None:
            key, cell, _, _ = self.staged
            self._hide(key, cell)
            self.staged = None
            self.staged_submitted = self.staged_ready = False

    def focus(self, x, z):
        self._advance()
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

    def _hide(self, key, cell):
        self.graphics.stream_hide(key, cell[0])
        self.graphics.stream_discard_results([cell[0]])
        self._retire(cell)

    def close(self):
        self.cancel_aperture()
        for cell in (self.live, self.pending):
            if cell is not None:
                self._hide(self.key, cell)
        if self.queued is not None:
            self._retire(self.queued)
        self.live = self.pending = self.queued = None
