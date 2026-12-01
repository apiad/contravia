"""Measure public street-map queries in Havana, Santa Clara, Varadero and Santiago cells."""

import argparse
from contextlib import closing
from math import floor
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter, process_time

import numpy as np

from contravia.geo import to_local
from contravia.stream.street_graph import StreetGraph
from contravia.stream.world import Terrain

PLACES = {
    "Havana": (23.1366, -82.3598),
    "Santa Clara": (22.4074, -79.9658),
    "Varadero": (23.153, -81.257),
    "Santiago": (20.021, -75.829),
}


def sample(graph, bounds, level):
    wall, cpu = perf_counter(), process_time()
    count = sum(1 for _ in graph.map_edges(bounds, level))
    return count, (process_time() - cpu) * 1000, (perf_counter() - wall) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("streets", type=Path)
    parser.add_argument("terrain", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    with closing(Terrain(args.terrain)) as terrain:
        origin = tuple(index * terrain.cell for index in terrain.origin)
        cases = {}
        for name, (lat, lon) in PLACES.items():
            x, z = to_local(np.array([lat]), np.array([lon]))[0]
            for level in (6, 8, 10, 11, 12):
                side = terrain.cell * (1 << level)
                a, b = floor((x - origin[0]) / side), floor((z - origin[1]) / side)
                x0, z0 = origin[0] + a * side, origin[1] + b * side
                cases.setdefault((level, a, b), (name, (x0, z0, x0 + side, z0 + side)))
    peak_before = getrusage(RUSAGE_SELF).ru_maxrss
    for (level, a, b), (name, bounds) in cases.items():
        with closing(StreetGraph(args.streets)) as graph:
            count, first_cpu, first_wall = sample(graph, bounds, level)
            warm = [sample(graph, bounds, level) for _ in range(args.repeats)]
            assert all(result[0] == count for result in warm)
        print(f"L{level} {a},{b} {name:11} {count:6} edges  "
              f"first {first_cpu:8.2f}/{first_wall:8.2f} ms CPU/wall  "
              f"warm {median(r[1] for r in warm):8.2f}/{median(r[2] for r in warm):8.2f} ms CPU/wall")
    peak = getrusage(RUSAGE_SELF).ru_maxrss
    print(f"{len(cases)} cells, peak RSS {peak / 1024:.1f} MiB ({(peak - peak_before) / 1024:.1f} MiB above setup)")


if __name__ == "__main__":
    main()
