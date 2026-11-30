"""The trees of the streaming ground: each drawn node's woods baked into one mesh per species and part.

Nothing is stored. A node near the camera reads the level-0 cover classes inside its square, takes the
cells WorldCover calls trees, turns each into the two triangles of its square and asks the game's own rule
(`rules.trees.in_green`) for one tree every `TREE_EVERY` square metres, seeded by the cell, so the same
cell grows the same trees on every visit and on every machine. `rules.trees.grow` gives each tree its
species, size, turn and season from its position, the same rule the old cells use.

The trees of a node are then baked into one mesh per (species, variant, crown, level of detail, part):
each tree's geometry is turned, scaled and tinted into the node's frame and merged, and the node spawns
one entity per group. That is one entity and one draw call per group instead of one per tree, and it is
what the native engine's frame can spawn: inside a frame it answers a spawn of n entities with its first
slot only, so a group cannot be spawned as n instances and addressed later. The bake runs on a worker; a
node's trees are respawned only when its distance band changes.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from contravia.rules import trees
from contravia.rules.ground import SEA
from contravia.rules.treegrammar import PARTS

REACH = 520.0  # metres from the camera past which a node grows no trees: a tree is under a pixel there
SIDE = 400.0  # metres: the largest node that grows trees; coarser nodes shade the woods with their cover
EVERY = 6  # frames between two checks of a node's distance band
LINGER = 2  # frames a node's trees stay after the streamer stops drawing it
BATCH = 16  # spawn or destroy commands a frame may spend on trees, with the terrain's and car's under 64
BANDS = (60.0, 160.0)  # metres from the camera where a tree drops to LOD 1, then to LOD 2


def _stand(rows, day):
    """The game's Stand, imported here so the stream app does not pull the city in at import time."""
    from contravia.forest import Stand

    return Stand(rows, day)


def _levels(d):
    from contravia.forest import levels

    return levels(d)


def bake(stand, x0: float, z0: float, eye) -> tuple[list[dict], np.ndarray]:
    """The node's trees merged into one geometry per species, variant, crown, level of detail and part.

    Every geometry is relative to the node's corner (x0, z0), which the entity's transform puts in the
    world. The leaf and accent vertex colours carry the day's tint, so no per-instance Tint is needed."""
    from contravia.rules.species import SPECIES
    from contravia.rules.treegrammar import meshes

    t = stand.t
    n = len(t)
    if not n:
        return [], np.zeros(0, np.int8)
    d = np.linalg.norm(stand.pos + (0.0, 5.0, 0.0) - np.asarray(eye, float), axis=1)
    lod = _levels(d)
    variant = np.where(lod == 0, stand.variant, 0)
    key = np.stack([t.species, variant, lod], axis=1)
    yaw = 2.0 * np.arctan2(stand.rot[:, 1], stand.rot[:, 3])
    c, s = np.cos(yaw), np.sin(yaw)
    out = []
    for crown in np.unique(stand.crown):
        for k in np.unique(key[stand.crown == crown], axis=0):
            group = np.flatnonzero((stand.crown == crown) & (key == k).all(axis=1))
            species, var, level = SPECIES[int(k[0])], int(k[1]), int(k[2])
            for p, part in enumerate(PARTS):
                geo = meshes(species, level, crown, var).get(part)
                if geo is None:
                    continue
                pos, nrm, col, idx = (np.asarray(geo[key], np.float32)
                                      for key in ("positions", "normals", "colors", "indices"))
                scale = stand.scale[group].astype(np.float32)  # (g, 3)
                rotate = np.stack([np.stack([c[group], np.zeros_like(c[group]), -s[group]], axis=1),
                                   np.stack([np.zeros_like(c[group]), np.ones_like(c[group]),
                                             np.zeros_like(c[group])], axis=1),
                                   np.stack([s[group], np.zeros_like(c[group]), c[group]], axis=1)], axis=1)
                verts = np.einsum("gij,gnj->gni", rotate, pos[None] * scale[:, None, :]) + stand.pos[group][:, None, :]
                norms = np.einsum("gij,gnj->gni", rotate, nrm[None])
                norms /= np.maximum(np.linalg.norm(norms, axis=-1, keepdims=True), 1e-9)
                colours = col[None] * stand.tint[group, p][:, None, :]
                base = np.arange(0, len(pos) * len(group), len(pos))
                indices = (idx[None] + base[:, None]).ravel().astype(np.uint32)
                out.append({"positions": (verts.reshape(-1, 3) - (x0, 0.0, z0)).astype(np.float32),
                            "normals": norms.reshape(-1, 3).astype(np.float32),
                            "colors": np.clip(colours.reshape(-1, 3), 0, 1).astype(np.float32),
                            "indices": indices})
    return out, lod.astype(np.int8)


class Forest:
    """The trees of the nodes the streamer draws, kept in step with the cut."""

    def __init__(self, engine, terrain, day=None, workers: int = 2):
        from manifoldx.resources import StandardMaterial

        self.engine, self.terrain = engine, terrain
        self.day = day or trees.today()
        # the tint is baked into the vertices: no per-instance colour and no fading on the material
        self.material = StandardMaterial("#ffffff", roughness=0.9, vertex_colors=True)
        self.stands: dict[tuple[int, int, int], object] = {}
        self._rows_pending: dict[tuple[int, int, int], object] = {}
        self._bakes: dict[tuple[int, int, int], object] = {}
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="stream-forest")
        self._queue: list = []  # (stand, geometry, corner) still to spawn
        self._graveyard: list = []  # entity slots still to destroy
        self._frame = 0
        self._absent: dict[tuple[int, int, int], int] = {}

    # ------------------------------------------------------------ growing

    def rows(self, level: int, a: int, b: int):
        """The trees of node (level, a, b), or None when its cells are not woods."""
        x0, z0, side = self.terrain.node_box(level, a, b)
        store, step = self.terrain.store, self.terrain.step
        r0 = max(0, int(np.floor((z0 - store.oz) / step)))
        c0 = max(0, int(np.floor((x0 - store.ox) / step)))
        r1 = min(store.rows, int(np.ceil((z0 + side - store.oz) / step)))
        c1 = min(store.cols, int(np.ceil((x0 + side - store.ox) / step)))
        if r1 <= r0 or c1 <= c0:
            return None
        cls = store.classes(0, r0, c0, r1, c1)
        zc = store.oz + (np.arange(r0, r1) + 0.5) * step
        xc = store.ox + (np.arange(c0, c1) + 0.5) * step
        inside = ((zc >= z0) & (zc < z0 + side))[:, None] & ((xc >= x0) & (xc < x0 + side))[None, :]
        wood = (cls == 10) & inside
        if not wood.any():
            return None
        rr, cc = np.nonzero(wood)
        x, z = xc[cc], zc[rr]
        half = step / 2
        corners = np.stack([np.stack([x - half, z - half], axis=1), np.stack([x + half, z - half], axis=1),
                            np.stack([x + half, z + half], axis=1), np.stack([x - half, z + half], axis=1)],
                           axis=1)
        tris = np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]], axis=1)
        seeds = np.repeat((rr + r0) * store.cols + (cc + c0), 2)
        spots = trees.in_green(tris, seeds)
        if not len(spots):
            return None
        t = trees.grow(spots, self.terrain, trees.OUT)
        keep = (t.y > SEA + 0.2) & (t.xz[:, 0] >= x0) & (t.xz[:, 0] < x0 + side) \
            & (t.xz[:, 1] >= z0) & (t.xz[:, 1] < z0 + side)
        return trees.Trees(t.xz[keep], t.y[keep], t.species[keep], t.scale[keep], t.yaw[keep],
                           t.shift[keep], t.tone[keep]) if keep.any() else None

    # ------------------------------------------------------------ the drawn set

    def update(self, drawn, eye) -> None:
        """Grow and bake the new nodes' trees, spawn those baked, drop the rest, and rebake a node whose
        distance band changed."""
        eye = np.asarray(eye, float)
        self._frame += 1
        wanted = set()
        for node in drawn:
            level, a, b = node
            x0, z0, side = self.terrain.node_box(level, a, b)
            if side <= SIDE and np.hypot(x0 + side / 2 - eye[0], z0 + side / 2 - eye[2]) <= REACH + side / 2:
                wanted.add(node)
        for node in wanted:
            self._absent.pop(node, None)
        for node in [n for n in self.stands if n not in wanted]:
            if self._frame - self._absent.setdefault(node, self._frame) >= LINGER:
                del self._absent[node]
                self._clear(self.stands.pop(node), dropped=True)
        for node in [n for n in self._rows_pending if n not in wanted]:
            self._rows_pending.pop(node).cancel()
        for node in [n for n in self._bakes if n not in wanted]:
            pass  # the bake is a plain computation; its answer is dropped when it lands unwatched
        for node in wanted:
            if node in self.stands or node in self._rows_pending:
                continue
            self._rows_pending[node] = self._pool.submit(self.rows, *node)
        for node, fut in list(self._rows_pending.items()):
            if not fut.done():
                continue
            del self._rows_pending[node]
            try:
                t = fut.result()
            except Exception:
                continue
            if t is None:
                continue
            stand = _stand(t, self.day)
            stand.geos, stand.slots, stand.band, stand.dropped = None, [], None, False
            self.stands[node] = stand
        for node, stand in self.stands.items():
            if stand.geos is None and node not in self._bakes:
                x0, z0, _ = self.terrain.node_box(*node)
                self._bakes[node] = self._pool.submit(bake, stand, x0, z0, eye)
        for node, fut in list(self._bakes.items()):
            if not fut.done():
                continue
            del self._bakes[node]
            stand = self.stands.get(node)
            if stand is None:
                continue
            try:
                geos, lod = fut.result()
            except Exception:
                continue
            stand.geos, stand.lod = geos, lod
            stand.band = self._band(stand, eye)
            x0, z0, _ = self.terrain.node_box(*node)
            self._queue.extend((stand, geo, (x0, 0.0, z0)) for geo in geos)
        if self._frame % EVERY == 0:
            for node, stand in list(self.stands.items()):
                if stand.geos is not None and stand.band != self._band(stand, eye):
                    self._clear(stand)
                    stand.geos, stand.band = None, None
        self._step()

    @staticmethod
    def _band(stand, eye) -> int:
        """Which level-of-detail band the node's centre is in: a change rebakes its trees."""
        centre = stand.pos.mean(axis=0) if len(stand.pos) else np.zeros(3)
        return int(np.searchsorted(BANDS, float(np.linalg.norm(centre + (0.0, 5.0, 0.0) - eye))))

    def _step(self) -> None:
        """Issue up to BATCH spawns or destroys this frame."""
        from manifoldx.components import Material, Mesh, Transform

        if self._graveyard:  # a frame only destroys or only spawns: a slot reused in one frame is a stale write
            for _ in range(min(BATCH, len(self._graveyard))):
                try:
                    self.engine.destroy([self._graveyard[0]])
                except RuntimeError as exc:
                    if "queue" in str(exc):
                        return
                    raise
                self._graveyard.pop(0)
            return
        spent = 0
        while self._queue and spent < BATCH:
            stand, geo, corner = self._queue.pop(0)
            if stand.dropped:
                continue
            try:
                h = self.engine.spawn(Mesh(geo), Material(self.material), Transform(pos=corner))
            except RuntimeError as exc:  # the frame's command queue is shared: try again next frame
                if "queue" in str(exc):
                    self._queue.insert(0, (stand, geo, corner))
                    return
                raise
            if np.isscalar(h):
                stand.slots.append(int(h))
            else:
                stand.slots.extend(int(v) for v in np.asarray(getattr(h, "indices", h)).ravel())
            spent += 1

    def _clear(self, stand, dropped: bool = False) -> None:
        """Queue every entity of stand for destruction and drop its baked trees."""
        stand.dropped = dropped
        self._graveyard.extend(stand.slots)
        stand.slots.clear()
        stand.geos = None
        if len(stand.pos):
            stand.lod[:] = -1

    def close(self) -> None:
        for stand in self.stands.values():
            self._graveyard.extend(stand.slots)
            stand.slots.clear()
        for slot in self._graveyard:
            self.engine.destroy([slot])
        self._graveyard.clear()
        self._queue.clear()
        self._bakes.clear()
        for fut in self._rows_pending.values():
            fut.cancel()
        self._rows_pending.clear()
        self.stands.clear()
        self._pool.shutdown(wait=False)

    def waiting(self) -> int:
        """Nodes growing or baking, and spawns or destroys still queued."""
        return len(self._rows_pending) + len(self._bakes) + len(self._queue) + len(self._graveyard)

    def counts(self) -> dict:
        """Trees held, by level of detail, for the stats panel and probes."""
        parts = [s.lod for s in self.stands.values() if s.geos is not None and len(s.t)]
        lod = np.concatenate(parts) if parts else np.zeros(0, np.int8)
        return {"trees": int((lod >= 0).sum()), "stands": len(self.stands),
                "lod": [int((lod == k).sum()) for k in range(3)], "waiting": self.waiting()}
