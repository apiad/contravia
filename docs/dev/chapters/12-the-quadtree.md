# The quadtree {#the-quadtree}

The island is about 2.8 million cells of 200 m, the number `contravia/quadtree.py` gives for the whole of Cuba. A cell built in full costs a mesh, and no process can hold them all, so the game asks for a handful around the car and for one summary over the whole island. That needs an index with two properties. Every process must name a piece of the island the same way, and a piece must be cheap to draw at the size it appears on screen. A flat grid of 2.8 million cells gives neither: it is 2.8 million files, and a cell 2 km from the camera would still be built in full.

`contravia.quadtree` turns the grid of cells into an adaptive quadtree. A node is a square of cells; a node that holds enough splits into four; the nodes that do not split are the leaves, and a leaf is the unit of the precomputed summaries. Dense places split deep, empty land stays one big node, and every node has one integer key.

## Cells and nodes

A cell is 200 m a side, `geo.CELL`, and cell `(i, j)` starts at `(i * CELL, j * CELL)`. `i` grows east and `j` grows south from the Capitolio, so cells west and north of it have negative indices. `geo.cell_of` is the floor of a point divided by `CELL`.

A node `(L, a, b)` covers the `2^L x 2^L` cells `(i, j)` with

```text
(i - origin[0]) >> L == a        (j - origin[1]) >> L == b
```

A level-0 node is one cell. The root is `(13, 0, 0)`: `quadtree.LEVELS` = 13, so it holds `2^13` = 8 192 cells a side, 1 638.4 km, enough for an island a little over 1 200 km long. Python's `>>` floors on negative numbers, so the cells west and north of the Capitolio need no special case.

The origin is not the Capitolio. `Tree.build` takes the lowest cell of the island in each axis, rounds it down to a multiple of 8 cells (1 600 m), and makes that the origin. Relative coordinates are therefore never negative, and a node's key is a plain number.

## One integer per node

`_keys` makes one `int64` per node: `(a << 20) | b`. Twenty bits hold `b` and the rest holds `a`. Keys sort, so a set of nodes can be searched with `searchsorted` instead of a hash table, and the same key comes out in every process because it depends only on the node's place in the origin's grid.

Two arrays of keys, one per level, answer the question "does this node hold anything?" without reading a file. The first is built from the island's cells: each cell becomes its level-0 key, the keys are sorted and deduplicated, and the surviving keys are folded to the next level by shifting each `a` and `b` one bit. Each level has four times fewer keys than the one below, so the whole set costs about a third more than the cells alone.

`_sorted_unique` sorts and compares neighbours instead of calling `np.unique`, which hashes every key. The module notes that on the island's 2.8 million cells the difference is about fifteen times, in every process that loads the world.

## What a node weighs

A node splits while it weighs more than `SPLIT` = 2 000. The weight is what the node's cells hold, not their area:

| What a cell holds | Weight |
|---|---|
| a building | 1 |
| a road segment | 0.25 |
| bare land (`world.BARE`) | 0.01 |

So a town of 2 000 buildings is one leaf, a city splits until each node weighs at most 2 000, and a cell of empty land or sea adds almost nothing. That is the point of the structure: the cost of a summary follows the content of its cells, not their number. A coastal node keeps its sea inside the leaf, and a stretch of empty country can stay one node hundreds of kilometres wide.

`Tree.build` walks from the root down. At each node it sums the weights of the cells inside it, stops when the total is at most `SPLIT`, and otherwise hands each cell to one of four children by the two bits of its position:

```text
child = (i >> (L - 1) & 1) * 2 + (j >> (L - 1) & 1)
```

A level-0 node never splits, so the recursion always ends. The result is a dict of leaves, `(L, a, b) -> weight`.

## Lookups

Four methods cover what the game asks:

- `leaf_of(i, j)` scans the levels from 0 to 13 and returns the first node of the dict that holds the cell. The leaf is the finest precomputed summary over it.
- `exists(L, a, b)` answers whether a node holds anything: it is a leaf, an ancestor of one, or a weighted part of one. The last case is the per-level key arrays, so a node inside a leaf is found even though it is not a leaf itself.
- `nodes()` lists every leaf and every ancestor of one, coarsest first.
- `cells_in(L, a, b, cells)` filters an array of cells to those inside a node, by two shifts and two comparisons.

## What the index keeps

`world.index` opens each province once, collects every cell's weight, builds the tree, and writes `index.npz`:

| Array | What it holds |
|---|---|
| `leaves`, `weights` | every leaf's `(L, a, b)` and its weight |
| `origin` | the corner the relative coordinates count from |
| `cells` | every cell of the island, `(i, j)`, `int32` |
| `feature_cells` | the cells that hold more than bare land |
| `region_keys`, `region_offsets` | the cells each province holds, for a border |
| `grids` | the box of each province's relief |
| `info` | the province names and files, the island's top, the summary version, whether there is a coast |

Then it writes `summary/`. Every leaf gets a file named `<L>_<a>_<b>.npz`, and so does every node above it, because a far view may draw any of them. A level-0 cell has no summary file: it is built from the province's data when it is needed. `world.SUMMARY_VERSION` is 5, and an index of an older version is rewritten on load.

A node below a leaf, inside it, has no file either. The leaf weighs at most `SPLIT`, so its cells are few enough to summarize when the view first asks for that node. `World.summary` does it then and keeps the result in memory. That is why the leaves are the resolution at which the work is precomputed, and why the split threshold is a statement about how much a process may read to draw one square.

## The tree in a figure

The figure is a model, not the built island: it has no OSM data behind it, so it can run from the repository. It takes the 273 towns of `contravia/towns.json`, lays one building per 10 people in a disc round each town, wider for a bigger one, and calls the real `Tree.build` with `SPLIT` = 2 000. The leaves are coloured by their level, the finer the warmer. The second panel is the same tree over 8 km round the Capitolio.

A real island's leaves are smaller where OSM maps streets, since every road segment adds a quarter, and larger where it maps nothing. What the figure shows is the rule: the towns split, and the space between them stays coarse.

```python {run}
import collections
import json

import numpy as np

from contravia.geo import CELL, to_local
from contravia.quadtree import LEVELS, SPLIT, Tree

towns = json.load(open("../../contravia/towns.json"))
ll = np.array([[t["lat"], t["lon"]] for t in towns])
xz = to_local(ll[:, 0], ll[:, 1])
pop = np.array([t.get("pop") or 2000 for t in towns], float)
weights = collections.Counter()
for (x, z), p in zip(xz, pop):
    n = max(1, round(p / 10.0))                       # one building per 10 people
    k = np.arange(n)
    r = np.sqrt((k + 0.5) / n) * np.sqrt(p) * 4.0     # an even disc, wider for a bigger town
    for i, j in np.floor(np.c_[x + r * np.cos(k * 2.399963), z + r * np.sin(k * 2.399963)] / CELL).astype(int):
        weights[(int(i), int(j))] += 1.0
tree = Tree.build(dict(weights), SPLIT)
depth = np.array([L for L, *_ in tree.leaves])
print(f"{len(tree.leaves)} leaves over {LEVELS} levels, from level {depth.min()} to {depth.max()}, "
      f"over {len(weights)} cells")
```

```python {run continue echo=false}
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from PIL import Image

cmap = plt.get_cmap("turbo_r")
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.9, 1]})
for axis, (x0, x1, z0, z1), title in (
        (ax, (xz[:, 0].min() - 20e3, xz[:, 0].max() + 20e3, xz[:, 1].min() - 20e3, xz[:, 1].max() + 20e3),
         "the island"),
        (bx, (-4e3, 4e3, -4e3, 4e3), "8 km round the Capitolio")):
    for L, a, b in tree.leaves:
        x, z = (tree.origin[0] + a * (1 << L)) * CELL, (tree.origin[1] + b * (1 << L)) * CELL
        side = (1 << L) * CELL
        if x + side >= x0 and x <= x1 and z + side >= z0 and z <= z1:
            axis.add_patch(Rectangle((x, z), side, side, facecolor=cmap((L - 2.5) / 8.0), edgecolor="#0b0b0b",
                                     lw=0.2))
    axis.set(xlim=(x0, x1), ylim=(z1, z0))
    axis.set_aspect("equal")
    axis.set_axis_off()
    axis.set_title(title, fontsize=10)
fig.legend(handles=[Patch(color=cmap((L - 2.5) / 8.0), label=f"{L}") for L in range(depth.min(), depth.max() + 1)],
           loc="lower center", fontsize=6.5, frameon=False, ncol=10, title="leaf level", title_fontsize=7)
fig.tight_layout(rect=(0, 0.08, 1, 1))
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
display(Image.open(buf))
```

The levels in the legend are the leaf's `L`: level 1 is a node of 2 cells a side, 400 m; level 10 is 1 024 cells, 204.8 km. The root would be level 13.

## Why the sea is not a node per cell

A summary of a leaf that holds nothing but sea and one road still has to draw its ground, and the map draws the sea as one ocean with holes cut for the land. Nodes exist where the data exists, so no process is asked for a square of open water. A small cay with no relief sample still gets nodes: `world.index` adds every cell along the coast and the surface point of every small island (`_coast_cells`), and every cell where the relief rises above `SEA` (`_land_cells`), at the bare-land weight unless a feature already holds the cell. The [relief and the coast](#relief-and-the-coast) chapter explains why the relief alone misses a cay.

## The numbers

| Constant | Value | What it decides |
|---|---|---|
| `geo.CELL` | 200 m | The side of one streamed cell |
| `quadtree.LEVELS` | 13 | The root's level; 8 192 cells, 1 638.4 km, a side |
| `quadtree.SPLIT` | 2 000 | Weight above which a node splits |
| `world.BARE` | 0.01 | The weight of a cell of bare land |
| key | `(a << 20) \| b` | One `int64` per node |
| origin | a multiple of 8 cells | Where the relative coordinates count from |
| `world.SUMMARY_VERSION` | 5 | The summary format the index records |
| `world.OPEN` | 2 | Provinces kept in memory while playing |

The modules are `contravia/quadtree.py` for the tree, its keys and its lookups, `contravia/world.py` for the index and the summaries, and `contravia/geo.py` for the cell grid. The [cells, rings and far views](#cells-rings-and-far-views) chapter follows what each node draws.

## The streaming port's cut

The port (`docs/superpowers/specs/2026-11-29-runtime-streaming-design.html`) keeps the same keys and the same
200 m cell, and moves the cut to manifoldx's `QuadStreamer`: a fixed tree of 13 levels over the island's box, split
while a node's geometric error on screen passes `tau` pixels, merged back only under `tau / merge`, and asked to
build the nodes it draws. The terrain payload is `island.ctr`, the packed pyramid `contravia stream pack` writes:
a node samples the level whose cell is about a sixteenth of its side, so a far node costs a handful of cells and a
near one reads the 90 m relief at full detail. There is no summary built from its children; the coarse node is the
packed mean, which is what makes a whole-island view cheap. `contravia stream play` runs the cut with the car on
the decoded heights, `contravia stream bench` times its three scenes, and the number keys switch each layer off.

### Street graph sidecar

Build the whole-island street graph from the same Cuban OSM extract used for the installed terrain.
Run this with the packer's `prepare` dependencies installed.

```bash
contravia stream pack --data data/cuba --out data/stream/island.ctr --osm cuba-latest.osm.pbf
# Add the graph to a terrain directory that already exists.
contravia stream pack --out data/stream/island.ctr --osm cuba-latest.osm.pbf --streets-only
```

Build the optional mapped building layer after terrain and streets:

```bash
contravia stream buildings --osm cuba-latest.osm.pbf --data data/stream --out data/stream
```

The command reads the source pack and writes `buildings.sqlite` atomically. Use a separate output
folder and `--around LAT,LON` to build a nine-cell pilot. The command reports OSM building counts
and footprints affected by road, sidewalk and open portal masks. Land-use tags carry the existing
park and cemetery policy. Only mapped areas are packed.

A worker can open `BuildingStore.discover(folder)` as a context manager and call
`at(level, a, b)` or `around((xmin, zmin, xmax, zmax))`. The reader returns whole footprints
with stable typed OSM IDs, including across seams. An old pack gives empty results.
Each ring explicitly closes and uses local east/north metres relative to the record's projected
game-world origin. Exterior rings wind counterclockwise and inner rings wind clockwise in that
frame. Convert local north to game z by subtraction. Ground Y is sampled from the packed
terrain. Base is relative to that ground Y and roof height is relative to the base.

Install `streets.ctg` next to `island.ctr` in the directory passed to `contravia stream play --data`.
Play and bench both stream the road meshes against the resident terrain cut and use the same road height
sampler for vehicle contact. A terrain-only pack still runs.

`contravia stream play --data data/stream` opens the main menu. Choose a vehicle and starting
place in **Modo libre**, or pick a design in **Garaje**. In the drive, **M** opens the map over
the car. Use the wheel to zoom, drag to move, and press **Enter** to route from the car to the
crosshair. Press **T** to teleport the car to the exact crosshair, including off-road, and clear the
old route. On the main menu’s **Mapa de Cuba**, **T** starts a free drive at that point. **Esc** returns to the previous screen without moving the car. **Esc** while driving
pauses the session, where the player can change units, hide the minimap, or return to the menu.
The HUD and maps read street names from the installed graph.

For direct driving, use `contravia stream play --screen drive`. An explicit `--at` or offscreen
`--shot` also defaults to direct drive. In direct mode, press `4` to hide or show street meshes while
keeping vehicle contact and navigation. Press `M` to open the map, pan its center cross to a destination and
press `P` to route there over public motor roads. `Backspace` clears the route, and `G` or `Enter` lands at the
map center. The `F1` panel shows the visible street node count. The bench reports the resident street LODs
and can be run with `--scene route` for a focused drive and `--layers terrain,cover,nature` for a
street-rendering comparison.
Keep the existing shore, water and causeway files there as well. A terrain-only installation returns
`None` from `Terrain.streets`. A corrupt or incompatible header or manifest raises a
path-specific error when opened. Running the terrain packer without `--osm` leaves any installed sidecar
in place.

The packer writes CTG version 3 as a single SQLite file with R*Trees over the edge bounds.
The widest width band and the country map each have their own spatial index and packed line records.
The country index is built from motorway, trunk and primary roads and their links. It keeps
secondary paths connected between those roads, including connecting links, bridges, tunnels and
roundabouts. For gaps tagged tertiary or unclassified, the packer also keeps public spans of an
individual OSM way up to 1 km when they connect two corridor nodes. This uses shared nodes, so roads
that cross at different heights stay separate when OSM gives them separate nodes. The map can fetch
these lines without loading routing or node records.
The file holds the PBF SHA-256, projection, alignment and stationing versions, OSM source IDs,
packed knots, shared profiles, junction mouths and turn rules. It contains street data only.
The reader opens the manifest and fetches records as needed. Its read-only connection shares an
8 MiB SQLite page cache across the worker threads using that graph. Query results and decoded
records are allocated for the caller. Stop the workers before closing a `Terrain` or
`StreetGraph`. Publish completed packs by atomic replacement. An existing reader keeps the old
file until it closes. For downloads, compress the finished file with zstd if needed.
Decompress it to a temporary file beside the installed pack, verify its SHA-256, then rename it
to `streets.ctg` before starting play.

Version 1 gzip packs remain readable and still decompress and validate the whole graph on open.
Version 2 SQLite packs remain read-only and use batched record lookups. Their country map filters
classes and tagged connectors within the query bounds and lacks version 3's pack-time pruning.
Version 1 applies the same country class filter to the decoded graph.
Install the updated reader before replacing the sidecar with a version 3 pack. All formats use the
same path and public graph methods. Treat record dictionaries as read-only values and compare edges by
stable ID. All lengths are metres in Contravía's x/z coordinates.
Read the sidecar through `contravia.stream.street_graph.StreetGraph` or `Terrain.streets`.
`query((x0, z0, x1, z1), level)` returns positive one-based edge references from
conservative alignment boxes. `cell(level, a, b, origin=terrain.origin, cell=terrain.cell)` queries
a terrain node. Level zero includes every physical edge. Higher levels apply the summary width
bands. Edges retain their IDs, connectivity and station frame at all levels.
`map_edges(bounds, level)` yields `(ref, points, width, surface, layer, joins_start, joins_end)`.
Points include both ends and all knots in original OSM order. Width is the full physical width,
surface is the raw OSM tag or `None`, and layer is the signed bridge or tunnel grade, zero on
the ground. A join flag means a different physical edge shares that mouth. Levels 2–8 use the
same width bands and conservative bounds as `query`. Level 9 and higher use the country selection.
The order of map rows is unspecified.

To compare query CPU and peak RSS on the same terrain cells with two pack versions, run
the probe once per sidecar from a checkout with the game's dependencies installed.

```bash
PYTHONPATH=. python bench/map_graph.py data/stream/streets.ctg data/stream/island.ctr
```

The first query uses a fresh SQLite reader and the warm measurements reuse that reader.
Operating-system disk caches are shared across runs. For a reproducible pack, run
`stream pack --streets-only` twice with the same PBF and packer environment, to different output
directories. Compare the resulting files with `cmp` and record their SHA-256 before compressing.


`edge(ref)` accepts a signed reference or the stable string ID (way/start/end/occurrence).
Its `a` and `b` follow OSM order. A positive mouth leaves `a` and a negative one leaves `b`.
The mouths at a node are sorted by angle from +x toward +z. A signed turn arrival terminates at the
via node and a signed departure starts there. Unresolved restrictions retain source members and a
reason. The port supports ordinary via-node relations and records via-way and conditional forms
for later routing work. `profile(ref)` separates physical presence, directional travel, the
general-access flag, raw tags and inferred dimensions. Consumers can inspect node barriers and
conditional or vehicle-specific tags when applying routing rules.

Request `alignment(ref)` once per full edge. `length` is measured forward from its OSM start.
`spans(bounds)` gives the exact curve's positive-length intervals as pairs of global stations.
A span endpoint inside the full edge is a cut continuation. Key it by the full edge ID and its
station when joining adjacent cells. `stations(step, start, end)` uses multiples of the step from
the full-edge origin and includes the cuts. `position(station)` evaluates a world x/z point.
`sample(stations)` batches evaluation and returns two N×2 arrays containing positions and unit
tangents in original OSM direction. For a zero-length edge it returns zero tangents.
Reversing travel changes the order of samples, while the origin stays attached to the OSM start.

To compile facade plans while creating the mapped building layer, add
`--facades` to `contravia stream buildings`. To derive a new layer from an
existing one, use the same whole-island extract and normalized street pack:

```bash
contravia stream buildings --osm cuba-latest.osm.pbf --data pack \
  --facades-from pack/buildings.sqlite --out facade-pack
```

Use the resulting `facade-pack/buildings.sqlite` alongside the original
terrain and street files. The plan table stores the grammar's storeys,
colors, bands and bay counts by typed building ID. Each span keeps its
component, ring and edge identity, with separate frontage, projection
clearance and portal eligibility. The compiler tests the 8 m road-width
rule using the original profile width. It checks projections against
the clipped road and pavement geometry and nearby building footprints.

Building stream workers batch the close cornices, balconies, railings,
sills, coping, shutters and supported roof tanks in the native game mesh.
Tank positions use the roof triangles and stay clear of all the footprint
rings. The terrain cut fades the close mesh into the coarser one using
the same footprint, roof and parapet. An eligible street edge keeps its
recess and columns at all mapped building levels. Contact and vehicle
placement use the native portal outline used to draw the recess.

Recompile the plan table to enable the close details and portals. An
older plan table still produces the original patterned solid facades.
A building layer alone produces the original solid volumes.
