"""Preserve visible terrain while a new quadtree cut is loaded."""

import math
from time import perf_counter

import numpy as np
from manifoldx.streaming import QuadStreamer


COARSE_CACHE_BYTES = 64 * 1024 * 1024
COARSE_BUILD_MS = 1000


def _near_street_tile(node, focus):
    """Return whether the fine tile is the focus or shares one of its edges."""
    return node[0] == 0 and abs(node[1] - focus[1]) + abs(node[2] - focus[2]) <= 1


class TerrainStreamer(QuadStreamer):
    """Advance the visible cut by one level per completed fade."""

    street_prefetch = ()
    street_focus = None
    street_startup = ()
    _streets = None
    _street_progress = None
    _street_blocked = False

    def __init__(self, *args, floor_worker=None, floor_build=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._floors = None
        if floor_worker is not None and self._native is not None:
            from contravia.stream.block_floor_stream import FloorUpgrades

            self._floors = FloorUpgrades(self, floor_worker, floor_build)

    def cancel(self):
        if self._floors is not None:
            self._floors.cancel()
        super().cancel()

    def close(self):
        if self._floors is not None:
            self._floors.cancel()
        super().close()

    def _ancestor_set(self, nodes):
        """Find the ancestors of a cut, walking each shared branch only once."""
        ancestors = set()
        for node in nodes:
            for parent in self._ancestors(node):
                if parent in ancestors:
                    break
                ancestors.add(parent)
        return ancestors

    def focus(self, x, z, height=0.0, *, streets=None, view=None):
        now = perf_counter()
        progress = None if streets is None else streets.progress
        if (streets is not self._streets or (self._street_blocked and progress != self._street_progress)
                or any(now - started >= self.crossfade for _, started, _ in self._fading.values())):
            self._shown_for = None
            self._quiet = False
        self._streets, self._street_progress = streets, progress
        super().focus(x, z, height, view=view)
        if self._floors is not None:
            self._floors.focus()

    def _plan(self, selected, x, z, height, *, visible_only=False):
        show, wanted, parked = self._terrain_plan(selected, x, z, height, visible_only=visible_only)
        if not visible_only:
            self._touch_coarse_cache(set(selected) | show | set(wanted) | set(parked) | self._fading.keys())
        return show, wanted, parked

    def _touch_coarse_cache(self, in_use):
        """Use the existing LRU slots for coarse meshes that are costly to rebuild."""
        touched = []
        room = COARSE_CACHE_BYTES
        for node in reversed(self._ready):
            if node[0] < 2 or node in in_use:
                continue
            cell = self._ready[node]
            if cell is None or getattr(cell, "prepare_ms", 0) < COARSE_BUILD_MS:
                continue
            meshes = (mesh for mesh, _ in cell.parts) if hasattr(cell, "parts") else (cell,)
            size = sum(sum(value.nbytes for value in mesh.geo.values() if isinstance(value, np.ndarray))
                       + len(mesh.vbytes or b"") + len(mesh.ibytes or b"") for mesh in meshes)
            if size > room or not size:
                continue
            touched.append(node)
            room -= size
        # Preserve relative recency and leave eviction and retirement to the engine.
        for node in reversed(touched):
            self._ready[node] = self._ready.pop(node)

    def _terrain_plan(self, selected, x, z, height, *, visible_only=False):
        # Keep the local street tile and its selected edge neighbors warm.
        # A cold view can see into an adjoining tile before reaching it.
        street_focus = selected[0] if selected and selected[0][0] == 0 else None
        local = () if street_focus is None else tuple(node for node in selected
                                                      if _near_street_tile(node, street_focus))
        if not visible_only:
            self.street_focus = street_focus
            self.street_startup = ()
            self._street_blocked = False
        # A cold ground view can start with the local cut. Drawing the island
        # root first would make it wait through every covered street transition.
        use_root = self.root_fallback
        if self._streets is not None and local:
            self.root_fallback = False
        try:
            options = {"visible_only": True} if visible_only else {}
            show, wanted, parked = super()._plan(selected, x, z, height, **options)
        finally:
            self.root_fallback = use_root
        current = self._drawn.keys() - self._results.keys() if visible_only else set(self._drawn)
        if not current or not selected:
            if not visible_only:
                self.street_prefetch = tuple(dict.fromkeys([*local, *wanted]))
                if local and self._streets is not None:
                    # Only the immediate parents of the local selection supply
                    # first cover. The normal finer selection stays queued.
                    first = tuple(dict.fromkeys((1, a // 2, b // 2) for _, a, b in local)) if self.levels else local
                    wanted = list(dict.fromkeys([*first, *wanted]))
                    self.street_prefetch = tuple(dict.fromkeys([*first, *local, *wanted]))
                    self.street_focus = None
                    if all(node in self._ready and self._on_gpu(node) for node in first):
                        self.street_startup = first
                    self._street_blocked = not self._streets.opaque(first)
                    show = set(first) if self.street_startup and not self._street_blocked else set()
            return show, wanted, parked

        target = self._selected
        target_inside = self._ancestor_set(target)
        inside = target_inside if current == target else self._ancestor_set(current)
        stock_inside = target_inside if show == target else self._ancestor_set(show)
        fading = set(self._fading)
        fading_inside = self._ancestor_set(fading) | fading
        staged = set()
        street_staged = set()
        result = set()

        def ready(node):
            if visible_only:
                return node in current
            return node in self._ready and self._on_gpu(node)

        def transition_ready(nodes):
            # Keep the old common cut until both replacements can be drawn.
            if self._streets is not None:
                street_staged.update(nodes)
                if not all(self._streets.ready(node) for node in nodes):
                    if not visible_only:
                        self._street_blocked = True
                    return False
            return all(ready(node) for node in nodes)

        def fading_here(node):
            return bool(fading) and (node in fading_inside or any(a in fading for a in self._ancestors(node)))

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
            if transition_ready((node,)) and not fading_here(node):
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
                    # Receipt-backed children can coexist with their parent
                    # during publication. Continue the transition once started.
                    continuing = all(child in current for child in children)
                    if transition_ready(children) and (continuing or not fading_here(node)):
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

        try:
            visit((self.levels, 0, 0))
        finally:
            # Each recursive helper captures itself. Drop those references so
            # the cut's working sets can be freed as soon as planning finishes.
            del visit, merge, fresh
        if visible_only:
            return result, wanted, parked
        wanted = list(dict.fromkeys([*staged, *wanted]))
        if wanted and staged:
            fov, _, (_, viewport), _ = self._projection()
            focal = viewport / (2 * math.tan(math.radians(fov) / 2))
            error = np.array([self.error(node[0]) for node in wanted]) * focal
            error /= self._distances(wanted, x, z, height)
            order = np.lexsort((-error, [node not in staged for node in wanted], self._tiers(wanted, x, z, height)))
            wanted = [wanted[index] for index in order]
        transitions = sorted(street_staged, key=lambda node: (self._distance(node, x, z, height), node))
        self.street_prefetch = tuple(dict.fromkeys([*local, *transitions, *wanted]))
        return result, wanted, parked


class StreetStreamer(QuadStreamer):
    """Stream the street cut without overlapping road meshes during LOD switches."""

    def __init__(self, *args, style, **kwargs):
        super().__init__(*args, **kwargs)
        self.style = style
        self._terrain_cut = None
        self._prefetch = ()
        self._priority = None
        self._street_selection = []
        self._show_cut = True

    def follow(self, terrain, x, z, height, *, view=None):
        """Follow the resident terrain cut and warm its next nodes before their transition."""
        cut = None if terrain is None else terrain.drawn() or set(terrain.street_startup)
        prefetch = () if terrain is None else terrain.street_prefetch
        priority = None if terrain is None else terrain.street_focus
        self._follow(cut, prefetch, priority, True, x, z, height, view)

    def stage(self, cut, x, z, height, *, view=None):
        """Upload a complete replacement cut without publishing its entities."""
        self._follow(cut, (), None, False, x, z, height, view)
        return all(self.ready(node) for node in cut)

    @property
    def drained(self):
        return not (self._pending or self._abandoned)

    def _follow(self, cut, prefetch, priority, show_cut, x, z, height, view):
        if (cut is None) != (self._terrain_cut is None):
            self._cut = self._order = None
            self._pass_at = self._sel = None
            self._pass_started = self._cut_changed = False
            self._queue.clear()
        if (cut != self._terrain_cut or prefetch != self._prefetch or priority != self._priority
                or show_cut != self._show_cut):
            self._terrain_cut, self._prefetch = cut, prefetch
            self._priority = priority
            self._show_cut = show_cut
            self._street_selection = [] if cut is None else list(dict.fromkeys([*sorted(cut), *prefetch]))
            self._shown_for = None
            self._quiet = False
        super().focus(x, z, height, view=view)

    @property
    def progress(self):
        """Track mesh completion, including empty cells, and GPU uploads."""
        return self._stats["built"], self._landed, self._fade_receipt

    def opaque(self, nodes):
        """The native initial visibility transition has landed for the local cover."""
        return self._fade_receipt is None and set(nodes) <= self.drawn()

    def ready(self, node):
        return node in self._ready and self._on_gpu(node)

    def _select(self, x, z, height):
        if self._terrain_cut is None:
            return super()._select(x, z, height)
        return self._street_selection

    def _plan(self, selected, x, z, height, *, visible_only=False):
        if self._terrain_cut is None:
            options = {"visible_only": True} if visible_only else {}
            return super()._plan(selected, x, z, height, **options)
        if visible_only:
            visible = self._drawn.keys() - self._results.keys()
            if self._native_crossfade and self._show_cut and not self._terrain_cut <= visible:
                return visible - self._fade_staged, [], []
            return (visible & self._terrain_cut if self._show_cut else set()), [], []
        show, wanted = set(), []
        for node in selected:
            if self.ready(node):
                if self._show_cut and node in self._terrain_cut:
                    show.add(node)
            else:
                wanted.append(node)
        # Resident work comes first, nearest to the player or map center. Prefetch
        # retains the ground streamer's priority among nodes not yet visible.
        resident = [node for node in wanted if node in self._terrain_cut]
        resident.sort(key=lambda node: self._distance(node, x, z, height))
        wanted = resident + [node for node in wanted if node not in self._terrain_cut]
        if self._priority is not None:
            needed = set(wanted)
            local = [node for node in self._prefetch if node in needed and _near_street_tile(node, self._priority)]
            nearby = set(local)
            wanted = local + [node for node in wanted if node not in nearby]
        return show, wanted, []

    def clear_visible(self):
        """Cancel queued work and remove old entities immediately after a teleport."""
        self.cancel()
        self._cancel_native_fade()
        for node in tuple(self._drawn):
            self._undraw(node)

    def visible_levels(self):
        """Count the visible meshes, excluding cells with no streets."""
        levels = {}
        for node in self.drawn():
            level, _, _ = node
            if self._drawn[node] is not None:
                levels[level] = levels.get(level, 0) + 1
        return levels
