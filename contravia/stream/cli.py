"""The `contravia stream` commands: pack the island, play it, and measure it.

`stream pack` runs on the maintainer's machine, once per release: it turns the built island's province
grids into `island.ctr`, the only terrain artefact the player downloads. `stream play` opens that file
and builds the island while the camera moves; it never reads a province archive and never builds
anything at startup. `stream bench` renders the three scenes of `bench/stream.json` and appends their
numbers to `bench/history.jsonl`.

`play` and `bench` run on manifoldx's native engine: the streaming app is written for it. `pack` reads
and writes files only. `CONTRAVIA_CORE=python` selects the reference engine, which the old
`contravia play` still needs until the port's last slice deletes it.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

CORE = "rust"


def select_core() -> str:
    """Select the engine `play` and `bench` open, and return its name."""
    core = os.environ.get("CONTRAVIA_CORE", CORE)
    os.environ["MANIFOLDX_CORE"] = core
    return core


def main(argv: list[str] | None = None) -> None:
    """Dispatch `pack`, `play` or `bench`."""
    parser = argparse.ArgumentParser(prog="contravia stream",
                                     description="The island from packed data, built while you drive.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pack", help="turn the built island's province grids into island.ctr")
    p.add_argument("--data", default="data/cuba", help="the built island: one <province>.npz per province")
    p.add_argument("--out", default="data/stream/island.ctr", help="the terrain artefact to write")
    p.add_argument("--step", type=float, default=90.0, help="the one lattice's step in metres (90 by default)")
    p.add_argument("--levels", type=int, default=9, help="levels of the pyramid (9 by default)")
    p.add_argument("--jobs", type=int, default=4, help="chunks compressed at once")
    p.add_argument("--osm", help="the whole-island OSM PBF to pack into streets.ctg beside the terrain")
    p.add_argument("--streets-only", action="store_true", help="write streets.ctg without rebuilding terrain")

    p = sub.add_parser("buildings", help="pack mapped buildings against existing terrain and streets")
    p.add_argument("--osm", required=True, help="the whole-island OSM PBF")
    p.add_argument("--data", default="data/stream", help="read-only folder holding island.ctr and streets.ctg")
    p.add_argument("--out", default="data/stream", help="folder to write buildings.sqlite to")
    p.add_argument("--facades", action="store_true", help="compile facade plans into the new layer")
    p.add_argument("--facades-from", type=Path, help="derive plans from an existing buildings.sqlite")
    p.add_argument("--around", type=_point, help="limit to a 3 by 3 cell pilot centered on LAT,LON")

    p = sub.add_parser("play", help="drive the island built from packed terrain and streets",
                       epilog="M opens the map. Pan to your destination and press P to route there. "
                              "Backspace clears the route, G lands, and 4 toggles street visibility.")
    p.add_argument("--data", default="data/stream", help="the folder holding island.ctr and optional streets.ctg")
    p.add_argument("--at", type=_point, help="exact LAT,LON where the car starts (near the Capitolio by default)")
    p.add_argument("--layers", default="all", help='"all", "none", or a comma-separated list of layers')
    p.add_argument("--screen", choices=["main", "drive", "map"], help="start at the menu, driving, or on the map")
    p.add_argument("--height", type=float, help="with --screen map: the camera's height over the island, in metres")
    p.add_argument("--yaw", type=float, default=0.0, help="with --screen map: the map's turn from north, in degrees")
    p.add_argument("--shot", help="render offscreen, save this PNG and exit")
    p.add_argument("--frames", type=int, default=120, help="frames to run before --shot is saved")
    p.add_argument("--size", type=_size, default=(1280, 720), help="the frame, as 1280x720")

    p = sub.add_parser("bench", help="time the three streaming scenes and append them to bench/history.jsonl")
    p.add_argument("--data", default="data/stream", help="the folder holding island.ctr and optional streets.ctg")
    p.add_argument("--scenes", default="bench/stream.json", help="the scene definitions to load")
    p.add_argument("--scene", choices=("map", "ground", "route"), help="time only the named scene")
    p.add_argument("--out", default="bench/history.jsonl", help="where a run's line is appended")
    p.add_argument("--size", type=_size, default=(1920, 1080), help="the frame, as 1920x1080")
    p.add_argument("--layers", default="all", help="the layers to draw, as in play")

    from contravia.geo import PROVINCES

    p = sub.add_parser("probe", help="measure the wheel contact steps over a province's structures")
    p.add_argument("--province", required=True, choices=[name for name, _ in PROVINCES])
    p.add_argument("--structures", action="store_true", required=True)
    p.add_argument("--data", default="data/stream", help="the folder holding island.ctr and streets.ctg")
    p.add_argument("--osm", help="the source PBF, for street graphs packed without province boundaries")

    args = parser.parse_args(argv)
    if args.command in ("play", "bench"):
        select_core()
    if args.command == "pack":
        from contravia.stream.pack import pack

        if args.streets_only:
            if not args.osm:
                parser.error("--streets-only requires --osm")

            from contravia.stream.pack import pack_streets

            pack_streets(args.osm, Path(args.out).parent)
        else:
            pack(args.data, args.out, step=args.step, levels=args.levels, jobs=args.jobs, osm=args.osm)
    elif args.command == "buildings":
        import json

        from contravia.stream.building_pack import build

        if args.facades_from is not None:
            from contravia.stream.facade_pack import derive

            report = derive(args.osm, Path(args.data) / "streets.ctg", args.facades_from, args.out)
        else:
            report = build(args.osm, args.data, args.out, around=args.around, facades=args.facades)
        print(json.dumps(report, sort_keys=True))
    elif args.command == "probe":
        from contravia.stream.probe import run

        try:
            status = run(args.data, args.province, args.osm)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if status:
            raise SystemExit(status)
    elif args.command == "play":
        from contravia.stream.entry import main as play

        screen = args.screen or ("drive" if args.shot or args.at else "main")
        play(args.data, at=args.at, layers=args.layers, shot=args.shot, frames=args.frames,
             screen=screen, height=args.height, yaw=args.yaw, size=args.size)
    else:
        from contravia.stream.bench import main as bench

        bench(args.data, scenes=args.scenes, out=args.out, size=args.size, layers=args.layers, scene=args.scene)


def _point(text: str) -> tuple[float, float]:
    """A point written as LAT,LON."""
    a, b = text.replace(" ", "").split(",")
    return float(a), float(b)


def _size(text: str) -> tuple[int, int]:
    """A frame size written as 1920x1080."""
    w, h = text.lower().split("x")
    return int(w), int(h)
