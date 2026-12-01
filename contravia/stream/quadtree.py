"""Preserve visible terrain while a new quadtree cut is loaded."""

import math
from time import perf_counter

import numpy as np
from manifoldx.streaming import QuadStreamer


class TerrainStreamer(QuadStreamer):
    """Advance the visible cut by one level per completed fade."""

    def focus(self, x, z, height=0.0):
        now = perf_counter()
        if any(now - started >= self.crossfade for _, started, _ in self._fading.values()):
            self._shown_for = None
            self._quiet = False
        super().focus(x, z, height)

    def _plan(self, selected, x, z, height):
        show, wanted, parked = super()._plan(selected, x, z, height)
        if not self._drawn or not selected:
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
        return result, wanted, parked
