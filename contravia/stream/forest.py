"""The trees of the streaming ground: the woods of each drawn node, grown from its cover and a seed.

Nothing is stored. A node near the camera reads the level-0 cover classes inside its square, takes the
cells WorldCover calls trees, turns each into the two triangles of its square and asks the game's own rule
(`rules.trees.in_green`) for one tree every `TREE_EVERY` square metres, seeded by the cell, so the same
cell grows the same trees on every visit and on every machine. `rules.trees.grow` then gives each tree its
species, size, turn and season from its position, the same rule the old cells use.

The trees are instances of the species' meshes (`rules.treegrammar`), as the game draws them: one geometry
per species, variant, crown and level of detail, one entity per part, and each instance's tint carries the
day's leaf colour times its tone. A node's stand is grown on a worker thread when the streamer draws the
node, placed at the level of detail its distance asks for, and destroyed when the node leaves the cut or
the camera goes past `REACH`. No tree is ever generated twice for the same cell while it stays drawn.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from contravia.rules import trees
from contravia.rules.ground import SEA
from contravia.rules.treegrammar import PARTS

REACH = 520.0  # metres from the camera past which a node grows no trees: a tree is under a pixel there
SIDE = 400.0  # metres: the largest node that grows trees; coarser nodes shade the woods with their cover
EVERY = 6  # frames between two checks of the trees' levels of detail


def _stand(rows, day):
    """The game's Stand, imported here so the stream app does not pull the city in at import time."""
    from contravia.forest import Stand

    return Stand(rows, day)


def _levels(d, old=None):
    from contravia.forest import levels

    return levels(d, old)


class Forest:
    """The trees of the nodes the streamer draws, kept in step with the cut."""

    def __init__(self, engine, terrain, day=None, workers: int = 2):
        from manifoldx.resources import StandardMaterial

        self.engine, self.terrain = engine, terrain
        self.day = day or trees.today()
        self.material = StandardMaterial("#ffffff", roughness=0.9, vertex_colors=True, tinted=True, faded=True)
        self.stands: dict[tuple[int, int, int], object] = {}
        self._pending: dict[tuple[int, int, int], Future] = {}
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="stream-forest")
        self._meshes: dict = {}
        self._frame = 0
        self._absent: dict[tuple[int, int, int], int] = {}
        self._last: tuple | None = None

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
        # the cell's centre inside the node's square: a cell belongs to one node of the cut, never two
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
        """Grow the new nodes' trees, spawn those grown, drop the nodes no longer drawn or out of reach,
        and every EVERY frames move trees to the level of detail their distance calls for."""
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
            if self._frame - self._absent.setdefault(node, self._frame) >= 2:
                del self._absent[node]
                self._drop(self.stands.pop(node))
        for node in [n for n in self._pending if n not in wanted]:
            self._pending.pop(node).cancel()
        for node in wanted:
            if node in self.stands or node in self._pending:
                continue
            self._pending[node] = self._pool.submit(self.rows, *node)
        fresh = False
        for node, fut in list(self._pending.items()):
            if fut.done():
                del self._pending[node]
                try:
                    t = fut.result()
                except Exception:
                    continue
                if t is not None:
                    self.stands[node] = _stand(t, self.day)
                    fresh = True
        if fresh or self._frame % EVERY == 0:
            self.place(eye)

    def place(self, eye) -> None:
        """Spawn the trees of each stand at their level of detail, moving the ones that crossed a band."""
        for stand in self.stands.values():
            if not len(stand.t):
                continue
            d = np.linalg.norm(stand.pos + (0.0, 5.0, 0.0) - eye, axis=1)
            new = _levels(d, np.where(stand.lod < 0, _levels(d), stand.lod))
            moved = np.flatnonzero(new != stand.lod)
            if not len(moved):
                continue
            self._drop(stand, moved)
            stand.lod[moved] = new[moved]
            self._spawn(stand, moved)

    def _spawn(self, stand, idx) -> None:
        """Spawn parts of trees idx of stand at their level of detail, one spawn per shared mesh."""
        from manifoldx.components import Material, Mesh, Tint, Transform

        from contravia.forest import PARTS
        from contravia.rules.species import SPECIES
        from contravia.rules.treegrammar import meshes

        t = stand.t
        variant = np.where(stand.lod[idx] == 0, stand.variant[idx], 0)
        key = np.stack([t.species[idx], variant, stand.lod[idx]], axis=1)
        crowns = stand.crown[idx]
        for crown in np.unique(crowns):
            for k in np.unique(key[crowns == crown], axis=0):
                group = idx[(crowns == crown) & (key == k).all(axis=1)]
                s, v, lod = SPECIES[int(k[0])], int(k[1]), int(k[2])
                for p, part in enumerate(PARTS):
                    geo = meshes(s, lod, crown, v).get(part)
                    if geo is None:
                        continue
                    mesh = self._meshes.get((s, v, crown, lod, part))
                    if mesh is None:
                        mesh = self._meshes[(s, v, crown, lod, part)] = Mesh(geo)
                    h = self.engine.spawn(mesh, Material(self.material),
                                          Transform(pos=stand.pos[group], rot=stand.rot[group],
                                                    scale=stand.scale[group]),
                                          Tint(rgb=stand.tint[group, p]), n=len(group))
                    stand.ents[group, p] = h.indices

    def _drop(self, stand, idx=None) -> None:
        """Destroy the entities of trees idx of stand (all of them by default)."""
        if idx is None:
            idx = np.arange(len(stand.t))
        e = stand.ents[idx]
        e = e[e >= 0]
        if len(e):
            self.engine.destroy(e)
        stand.ents[idx] = -1
        stand.lod[idx] = -1

    def close(self) -> None:
        for stand in self.stands.values():
            self._drop(stand)
        self.stands.clear()
        for fut in self._pending.values():
            fut.cancel()
        self._pending.clear()
        self._pool.shutdown(wait=False)

    def waiting(self) -> int:
        """Nodes whose trees are still growing."""
        return len(self._pending)

    def counts(self) -> dict:
        """Trees held, by level of detail, for the stats panel and probes."""
        lod = np.concatenate([s.lod for s in self.stands.values()]) if self.stands else np.zeros(0, int)
        return {"trees": int((lod >= 0).sum()), "stands": len(self.stands),
                "lod": [int((lod == k).sum()) for k in range(3)], "waiting": self.waiting()}
