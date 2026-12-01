"""Pack the built island's province grids into one island.ctr.

The built island keeps each province's relief on its own lattice: 30 m in La Habana, 90 m in the other
provinces, each with its own origin (`heights_origin`) and step (`heights_step`). The pack stamps those
samples onto one lattice at `--step` metres (90 by default, the step the provinces already share) and
builds the pyramid the file stores. A sample is taken as it is, not interpolated: a 30 m province keeps
every third sample when the target is 90 m.

The sea is zero in the province grids and stays zero here, so the file does not store it; on land the
pack rounds metres to decimetres, the unit the format holds. It prints the size of every level and the
total, and returns the same numbers, so a release can refuse a pack over the download ceiling.

`cover.src`, when the built island has it, gives each land cell its WorldCover class (contravia.cover):
the pack samples it over each cell of every level and stores the class that wins and, when there is a
second, its class and share in one minority byte, so a node blends two tones instead of stepping between
them and the far ground colours itself from the level it already reads for its heights. Water is no class
of the ground, since the sea draws it.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from contravia import cover as covermod
from contravia.cover import CLASSES
from contravia.stream.ctr import Writer

STEP = 90.0  # metres: slice 0 packs the island at the step the provinces already share
LEVELS = 9  # the terrain spike's measured pyramid: 90 m down to 23 km
CEILING = 100 << 20  # bytes: the download ceiling for every artefact, not this one alone


class Province:
    """One built province's relief: float metres, its origin in world metres and its step."""

    __slots__ = ("heights", "origin", "path", "step")

    def __init__(self, path: Path, heights: np.ndarray, origin: tuple[float, float], step: float):
        self.path, self.heights, self.origin, self.step = path, heights, origin, step


def read(path: str | Path) -> Province | None:
    """The relief of one built province, or None when the file holds no relief (flat data)."""
    with np.load(path, allow_pickle=False) as f:
        if "heights" not in f.files:
            return None
        heights = np.asarray(f["heights"], np.float32)
        origin = tuple(float(v) for v in np.asarray(f["heights_origin"], float).reshape(2))
        step = float(np.asarray(f["heights_step"], float).reshape(-1)[0])
    if heights.ndim != 2 or not heights.size:
        return None
    heights = np.nan_to_num(heights, nan=0.0, posinf=0.0, neginf=0.0)
    return Province(Path(path), heights, origin, step)


def provinces(folder: str | Path) -> list[Province]:
    """Every `<slug>.npz` of a built island that holds relief, in name order; index.npz is not one."""
    out = []
    for path in sorted(Path(folder).glob("*.npz")):
        if path.name == "index.npz":
            continue
        province = read(path)
        if province is not None:
            out.append(province)
    return out


def extent(provs: list[Province], step: float) -> tuple[tuple[float, float], int, int]:
    """The origin, rows and columns of the one lattice that holds every province at this step."""
    if not provs:
        raise ValueError("no province with relief to pack")
    x0 = min(p.origin[0] for p in provs)
    z0 = min(p.origin[1] for p in provs)
    x1 = max(p.origin[0] + (p.heights.shape[1] - 1) * p.step for p in provs)
    z1 = max(p.origin[1] + (p.heights.shape[0] - 1) * p.step for p in provs)
    x0 = np.floor(x0 / step + 1e-9) * step
    z0 = np.floor(z0 / step + 1e-9) * step
    cols = int(np.ceil((x1 - x0) / step - 1e-9)) + 1
    rows = int(np.ceil((z1 - z0) / step - 1e-9)) + 1
    return (x0, z0), rows, cols


def _indices(origin: float, count: int, step: float, target: float, out_step: float) -> np.ndarray:
    """The target index of each sample along one axis; the sample nearest to that lattice point."""
    return np.rint((origin + np.arange(count) * step - target) / out_step).astype(np.int64)


def mosaic(provs: list[Province], origin: tuple[float, float], rows: int, cols: int,
           step: float) -> np.ndarray:
    """The island's heights in decimetres on one lattice, sea as 0, one province at a time.

    A province's samples land on the nearest target lattice point; its sea (0) never overwrites land.
    Rows are stamped in blocks so a province the size of the island does not need a second copy of
    itself in memory."""
    grid = np.zeros((rows, cols), np.int16)
    for p in provs:
        ii = _indices(p.origin[1], p.heights.shape[0], p.step, origin[1], step)
        jj = _indices(p.origin[0], p.heights.shape[1], p.step, origin[0], step)
        keep_j = (jj >= 0) & (jj < cols)
        jj = jj[keep_j]
        if not len(jj):
            continue
        for r0 in range(0, p.heights.shape[0], 256):
            r1 = min(r0 + 256, p.heights.shape[0])
            i = ii[r0:r1]
            keep_i = (i >= 0) & (i < rows)
            if not keep_i.any():
                continue
            dm = np.rint(p.heights[r0:r1][:, keep_j] * 10.0).astype(np.int16)
            cell = grid[np.ix_(i[keep_i], jj)]
            land = dm[keep_i] > 0
            cell[land] = dm[keep_i][land]
            grid[np.ix_(i[keep_i], jj)] = cell
    return grid


def cover_levels(cv: covermod.Cover | None, origin: tuple[float, float], step: float,
                 shapes: list[tuple[int, int]], lands: list[np.ndarray],
                 samples: int | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The dominant class and the minority byte of every level, from samples of cover.src in each cell.

    A cell is sampled `samples` x `samples` times, at the centre of an even split of its square, so a
    cell that straddles two classes keeps both and the share of the second; by default a level gets
    enough samples to see the 100 m cover cells inside it (two at 90 m, six from 3 km up). The minority byte packs the
    second class's index into `cover.CLASSES` plus one in the high nibble and its share of the samples in
    the low nibble; 0 means the cell has one class. The palette then blends the two tones instead of
    stepping between them at a class boundary."""
    classes, minors = [], []
    for level, ((rows, cols), land) in enumerate(zip(shapes, lands, strict=True)):
        cell = step * (1 << level)
        k = samples or max(2, min(6, math.ceil(cell / 300.0)))
        codes = np.zeros((rows, cols), np.uint8)
        minor = np.zeros((rows, cols), np.uint8)
        if cv is not None:
            table = np.asarray(CLASSES, np.uint8)
            xs = origin[0] + np.arange(cols) * cell
            for r0 in range(0, rows, 256):
                r1 = min(rows, r0 + 256)
                zs = origin[1] + np.arange(r0, r1) * cell
                x, z = np.meshgrid(xs, zs)
                counts = np.zeros((len(CLASSES), r1 - r0, cols), np.uint8)
                for dz in np.linspace(0.0, 1.0, k, endpoint=False) + 0.5 / k:
                    for dx in np.linspace(0.0, 1.0, k, endpoint=False) + 0.5 / k:
                        got = cv.sample(x + dx * cell, z + dz * cell)
                        got[got == 80] = 0  # water: the sea plane draws it, the ground keeps no tone
                        for i, code in enumerate(CLASSES):
                            counts[i] += got == code
                first = counts.argmax(axis=0)
                top = np.take_along_axis(counts, first[None], axis=0)[0]
                np.put_along_axis(counts, first[None], 0, axis=0)
                second = counts.argmax(axis=0)
                n2 = np.take_along_axis(counts, second[None], axis=0)[0]
                share = np.clip(np.rint(n2 / float(k * k) * 15.0), 0, 15).astype(np.uint8)
                # land with no cover (a causeway raised over the sea, a cay) is bare ground, not the sea's tone
                here = np.where(top > 0, table[first], np.where(land[r0:r1], 60, 0)).astype(np.uint8)
                mix = np.where((top > 0) & (n2 > 0) & (share > 0),
                               (((second + 1) << 4) | share).astype(np.uint8), 0)
                codes[r0:r1] = np.where(land[r0:r1], here, 0)
                minor[r0:r1] = np.where(land[r0:r1], mix, 0)
        classes.append(codes)
        minors.append(minor)
    return classes, minors


def raise_causeways(grid: np.ndarray, origin: tuple[float, float], step: float, causeways) -> int:
    """Raise the lattice under the causeways' banks to their crown, in decimetres; returns the cells raised.

    A causeway is land the relief does not have: the sea under it reads 0, so without this the road stands
    on water. Each segment's box, grown by the bank's reach, is measured and the lattice takes the higher
    value, the same `Causeways.top` the game's ground uses."""
    if causeways is None or not len(causeways.a):
        return 0
    rows, cols = grid.shape
    reach = causeways.reach()
    raised = 0
    for k in range(len(causeways.a)):
        x0 = min(causeways.a[k, 0], causeways.b[k, 0]) - reach
        x1 = max(causeways.a[k, 0], causeways.b[k, 0]) + reach
        z0 = min(causeways.a[k, 1], causeways.b[k, 1]) - reach
        z1 = max(causeways.a[k, 1], causeways.b[k, 1]) + reach
        c0, c1 = max(0, math.floor((x0 - origin[0]) / step)), min(cols, math.ceil((x1 - origin[0]) / step) + 1)
        r0, r1 = max(0, math.floor((z0 - origin[1]) / step)), min(rows, math.ceil((z1 - origin[1]) / step) + 1)
        if r1 <= r0 or c1 <= c0:
            continue
        x, z = np.meshgrid(origin[0] + np.arange(c0, c1) * step, origin[1] + np.arange(r0, r1) * step)
        top = causeways.top(x, z)
        dm = np.where(np.isfinite(top), np.rint(top * 10.0), 0).astype(np.int16)
        sub = grid[r0:r1, c0:c1]
        was = sub > 0
        np.maximum(sub, dm, out=sub)
        raised += int(((sub > 0) & ~was).sum())
    return raised


def pyramid(grid: np.ndarray, levels: int) -> list[np.ndarray]:
    """The levels of a grid: each the rounded 2 x 2 mean of the one below, as many as fit."""
    out = [np.ascontiguousarray(grid, np.int16)]
    while len(out) < levels and min(out[-1].shape) >= 4:
        a = out[-1]
        r, c = a.shape[0] // 2, a.shape[1] // 2
        out.append(np.round(a[:2 * r, :2 * c].reshape(r, 2, c, 2).mean(axis=(1, 3))).astype(np.int16))
    return out


def pack(folder: str | Path, out: str | Path, step: float = STEP, levels: int = LEVELS,
         jobs: int = 4, verbose: bool = True, *, osm: str | Path | None = None) -> dict:
    """Write the built island's terrain and optional street graph."""
    if osm is None:
        return _pack_terrain(folder, out, step, levels, jobs, verbose)

    from tempfile import TemporaryDirectory

    from contravia.stream.street_graph import NAME

    destination = Path(out).parent
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as staging:
        streets = pack_streets(osm, staging, verbose=False)
        info = _pack_terrain(folder, out, step, levels, jobs, verbose)
        path = destination / NAME
        (Path(staging) / NAME).replace(path)
    if verbose:
        _print_streets(path, streets)
    info["streets"] = streets
    return info


def _pack_terrain(folder, out, step, levels, jobs, verbose):
    """Write island.ctr and report what it holds and what it weighs."""
    provs = provinces(folder)
    origin, rows, cols = extent(provs, step)
    grid = mosaic(provs, origin, rows, cols, step)
    from contravia.causeway import Causeways

    raised = raise_causeways(grid, origin, step, Causeways.of(folder))
    mips = pyramid(grid, levels)
    cover_path = Path(folder) / covermod.NAME
    classes = minors = None
    if cover_path.exists():
        cv = covermod.load(cover_path)
        classes, minors = cover_levels(cv, origin, step, [m.shape for m in mips], [m > 0 for m in mips])
    info = Writer(origin, step, mips, classes, minors).run(out, jobs=jobs)
    info["files"] = [p.path.name for p in provs]
    info["land_cells"] = int((grid > 0).sum())
    info["causeway_cells"] = raised
    info["cover_cells"] = 0 if classes is None else int((classes[0] > 0).sum())
    info["cover_mixed"] = 0 if minors is None else int((minors[0] > 0).sum())
    if verbose:
        print(f"packed {len(provs)} provinces from {folder} onto one {step:.0f} m lattice, "
              f"{cols} x {rows} cells, {info['land_cells'] / 1e6:.1f} M of land")
        for level, s in sorted(info["per_level"].items()):
            print(f"  L{level} ({step * 2 ** level:>7.0f} m): {s['chunks']:>3} chunks  "
                  f"raw {s['raw'] / 2**20:>7.2f} MB -> {s['bytes'] / 2**20:>6.2f} MB")
        if classes is not None:
            print(f"  cover: {info['cover_cells'] / 1e6:.1f} M land cells with a class, "
                  f"{info['cover_mixed'] / 1e6:.1f} M with two, {len(classes)} levels")
        print(f"{Path(out)}: {info['bytes'] / 2**20:.2f} MB, "
              f"{info['bytes'] / CEILING * 100:.0f}% of the {CEILING >> 20} MB download ceiling")
    return info


def pack_streets(osm: str | Path, folder: str | Path, *, verbose: bool = True) -> dict:
    """Write the optional street sidecar alongside the terrain pack."""
    from contravia.stream.street_graph import NAME, build

    path = Path(folder) / NAME
    info = build(osm, path)
    if verbose:
        _print_streets(path, info)
    return info


def _print_streets(path, info):
    print(f"{path}: {info['edges']:,} edges, {info['nodes']:,} nodes, {info['bytes']:,} bytes")
