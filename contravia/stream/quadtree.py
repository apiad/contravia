"""Preserve visible terrain while a new quadtree cut is loaded."""

import math
from time import perf_counter

import numpy as np
from manifoldx.streaming import QuadStreamer


class TerrainStreamer(QuadStreamer):
    """Advance the visible cut by one level per completed fade."""

    street_prefetch = ()

    def focus(self, x, z, height=0.0):
        now = perf_counter()
        if any(now - started >= self.crossfade for _, started, _ in self._fading.values()):
            self._shown_for = None
            self._quiet = False
        super().focus(x, z, height)

    def _plan(self, selected, x, z, height):
        show, wanted, parked = super()._plan(selected, x, z, height)
        if not self._drawn or not selected:
            self.street_prefetch = tuple(wanted)
            return show, wanted, parked

        current = set(self._drawn)
        inside = {a for node in current for a in self._ancestors(node)}
        target = self._selected
        target_inside = {a for node in target for a in self._ancestors(node)}
        stock_inside = {a for node in show for a in self._ancestors(node)}
        fading = set(self._fading)
        fading_inside = {a for node in fading for a in self._ancestors(node)} | fading
        staged = set()
        result = set()

        def ready(node):
            return node in self._ready and self._on_gpu(node)

        def fading_here(node):
            return node in fading_inside or any(a in fading for a in self._ancestors(node))

        def fresh(node):
            # A coarse fallback is safe inside a region with no visible cut.
            if node in show:
                result.add(node)
            elif node in stock_inside:
                for child in self._children(node):
                    fresh(child)
            elif node in target or node in target_inside:
                if ready(node):
                    result.add(node)
                else:
                    staged.add(node)

        def merge(node):
            children = self._children(node)
            if any(child in inside for child in children):
                for child in children:
                    if child in inside:
                        merge(child)
                    elif child in current:
                        result.add(child)
                return
            if ready(node) and not fading_here(node):
                result.add(node)
            else:
                result.update(child for child in children if child in current)
                if not ready(node):
                    staged.add(node)

        def visit(node):
            if node in current:
                if node in target_inside:
                    children = self._children(node)
                    missing = [child for child in children if not ready(child)]
                    staged.update(missing)
                    if not missing and not fading_here(node):
                        result.update(children)
                        return
                result.add(node)
            elif node in inside:
                if node in target:
                    merge(node)
                elif node in target_inside:
                    for child in self._children(node):
                        visit(child)
            elif node in target or node in target_inside:
                fresh(node)

        visit((self.levels, 0, 0))
        wanted = list(dict.fromkeys([*staged, *wanted]))
        if wanted and staged:
            focal = self.engine.h / (2 * math.tan(math.radians(self.engine.camera.fov) / 2))
            error = np.array([self.error(node[0]) for node in wanted]) * focal
            error /= self._distances(wanted, x, z, height)
            order = np.lexsort((-error, [node not in staged for node in wanted], self._tiers(wanted, x, z, height)))
            wanted = [wanted[index] for index in order]
        self.street_prefetch = tuple(wanted)
        return result, wanted, parked


class StreetStreamer(QuadStreamer):
    """Stream the street cut without overlapping road meshes during LOD switches."""

    def __init__(self, *args, max_level, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_level = max_level
        self._terrain_cut = None
        self._prefetch = ()
        self._street_selection = []

    def follow(self, terrain, x, z, height):
        """Follow the resident terrain cut and warm its next nodes before their transition."""
        cut = None if terrain is None else {node for node in terrain.drawn() if node[0] <= self.max_level}
        prefetch = () if terrain is None else tuple(n for n in terrain.street_prefetch if n[0] <= self.max_level)
        if (cut is None) != (self._terrain_cut is None):
            self._cut = self._order = None
            self._pass_at = self._sel = None
            self._pass_started = self._cut_changed = False
            self._queue.clear()
        if cut != self._terrain_cut or prefetch != self._prefetch:
            self._terrain_cut, self._prefetch = cut, prefetch
            self._street_selection = [] if cut is None else list(dict.fromkeys([*sorted(cut), *prefetch]))
            self._shown_for = None
            self._quiet = False
        super().focus(x, z, height)

    def _select(self, x, z, height):
        if self._terrain_cut is None:
            return super()._select(x, z, height)
        return self._street_selection

    def _plan(self, selected, x, z, height):
        if self._terrain_cut is None:
            return super()._plan(selected, x, z, height)
        show, wanted = set(), []
        for node in selected:
            if node in self._ready and self._on_gpu(node):
                if node in self._terrain_cut:
                    show.add(node)
            else:
                wanted.append(node)
        # Resident work comes first, nearest to the player or map center. Prefetch
        # retains the ground streamer's priority among nodes not yet visible.
        resident = [node for node in wanted if node in self._terrain_cut]
        resident.sort(key=lambda node: self._distance(node, x, z, height))
        return show, resident + [node for node in wanted if node not in self._terrain_cut], []

    def clear_visible(self):
        """Cancel queued work and remove old entities immediately after a teleport."""
        self.cancel()
        for node in tuple(self._drawn):
            self._undraw(node)

    def visible_levels(self):
        """Count the visible meshes, excluding cells with no streets."""
        levels = {}
        for (level, _, _), handle in self._drawn.items():
            if handle is not None:
                levels[level] = levels.get(level, 0) + 1
        return levels
