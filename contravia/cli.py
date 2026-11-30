"""The `contravia` command: prepare the city data, play, or run the benchmark."""

import argparse
import os


def _size(text: str) -> tuple[int, int]:
    """A frame size written as 1920x1080."""
    w, h = text.lower().split("x")
    return int(w), int(h)


def _knob(text: str) -> tuple[str, object]:
    """A knob written as name=value: a number, numbers separated by commas, or true or false."""
    name, _, value = text.partition("=")
    if value.lower() in ("true", "false"):
        return name, value.lower() == "true"
    parts = [float(v) for v in value.split(",")]
    return name, parts if len(parts) > 1 else parts[0]


def _xz(text: str) -> tuple[float, float]:
    x, z = text.split(",")
    return float(x), float(z)


def _city() -> str:
    """The island to play: a checkout's data/cuba, else the first run's, built now in its window if missing."""
    import subprocess
    import sys
    from pathlib import Path

    from contravia.firstrun import built
    from contravia.ui import ROOT

    if Path("data/cuba/index.npz").exists() or Path("data/cuba/la-habana.npz").exists():
        return "data/cuba"
    if city := built():
        return str(city)
    # its own process: the build window's engine is done with before the game's opens
    code = subprocess.call([sys.executable, "-m", "contravia.cli", "build", "--window",
                            "--source", str(ROOT / "data" / "cuba-src")])
    if code or not (city := built()):
        raise SystemExit(code or 1)
    return str(city)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="contravia", description="Drive a procedural, real-size Cuba.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="build each province of a Cuba OSM extract into data/cuba/<province>.npz")
    p.add_argument("pbf")
    p.add_argument("--out", default="data/cuba")
    p.add_argument("--dem", help="folder for the Copernicus GLO-30 tiles, downloaded there if missing; without it the island is flat")
    p.add_argument("--province", action="append", help="build only this province (name or slug); repeatable")
    p.add_argument("--worldcover", help="folder for the ESA WorldCover tiles, downloaded there if missing: blocks the "
                                        "satellite sees built get filler houses, not parks")
    p.add_argument("--resume", action="store_true", help="leave the provinces already built in --out as they are")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                   help="provinces built at once, each in its own process of about 2.5 GB (half the cores by default)")

    p = sub.add_parser("source", help="pack a Cuba OSM extract and the GLO-30 tiles into the compact source the game ships")
    p.add_argument("pbf")
    p.add_argument("--dem", required=True, help="folder with the Copernicus GLO-30 tiles")
    p.add_argument("--worldcover", required=True, help="folder for the ESA WorldCover tiles, downloaded there if missing")
    p.add_argument("--out", default="data/cuba-src", help="folder for one <province>.src each")
    p.add_argument("--province", action="append", help="pack only this province (name or slug); repeatable")

    p = sub.add_parser("coast", help="write the map's coast (OSM natural=coastline) of an extract into a built island or the sources")
    p.add_argument("pbf")
    p.add_argument("--out", default="data/cuba", help="the built island (its index is rewritten on the next load) or data/cuba-src")

    p = sub.add_parser("shore", help="write what the shore is made of (OSM beaches, cliffs and wetlands near the coast) "
                       "into a built island or the sources, beside coast.src")
    p.add_argument("pbf")
    p.add_argument("--out", default="data/cuba", help="the folder holding coast.src; shore.src is written beside it")

    p = sub.add_parser("causeways", help="find the roads over the sea (pedraplenes) and write them as land into a "
                       "built island or the sources, beside coast.src")
    p.add_argument("pbf")
    p.add_argument("--out", default="data/cuba", help="the folder holding coast.src and the provinces, whose relief "
                   "it reads; causeways.src is written beside it")

    p = sub.add_parser("water", help="write the inland water (OSM rivers, canals, streams, lakes and reservoirs, "
                       "each at a level from the relief) into a built island or the sources, beside coast.src")
    p.add_argument("pbf")
    p.add_argument("--out", default="data/cuba", help="the folder holding the provinces, whose relief it reads; "
                   "water.src is written beside them")

    p = sub.add_parser("regions", help="write the OSM polygons contravia/regions.toml names (by tag or OSM id, every "
                       "landuse=cemetery too) into a built island or the sources, beside coast.src")
    p.add_argument("pbf")
    p.add_argument("--out", default="data/cuba", help="the built island or data/cuba-src; regions.src is written there")

    p = sub.add_parser("towns", help="write OSM's named cities and towns (place=city|town, with population) into "
                       "contravia/towns.json, for the map's emblems")
    p.add_argument("pbf")

    p = sub.add_parser("cover", help="write what covers the land (ESA WorldCover 2021) over the coast into a built island or the sources")
    p.add_argument("--out", default="data/cuba", help="the folder holding coast.src; cover.src is written beside it")
    p.add_argument("--cache", default="~/.cache/worldcover", help="where the tiles are downloaded; each is deleted once read")

    p = sub.add_parser("build", help="build the city from the compact source into the player's home, as the first run does")
    p.add_argument("--source", default="data/cuba-src", help="folder of the province sources")
    p.add_argument("--home", help="where to build; the per-user data folder by default")
    p.add_argument("--window", action="store_true", help="show the build screen instead of printing the progress")
    p.add_argument("--shot", help="with --window: render offscreen and save SHOT-<step>.png as the build goes")

    p = sub.add_parser("relief", help="raise the relief of a prepared data file onto the coast's land, in place; "
                       "rebuild its streets and walks after it")
    p.add_argument("--data", default="data/cuba/la-habana.npz")
    p.add_argument("--coast", help="the coast contravia coast wrote; coast.src beside the data file by default")

    p = sub.add_parser("streets", help="rebuild the street surface of a prepared data file in place")
    p.add_argument("--data", default="data/cuba/la-habana.npz")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="processes to build on; every core by default")

    p = sub.add_parser("walks", help="rebuild the pavements and building platforms of a prepared data file in place")
    p.add_argument("--data", default="data/cuba/la-habana.npz")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="processes to build on; every core by default")

    p = sub.add_parser("parks", help="give a prepared data file's parks the towns' kinds (urban, plaza, organic) and "
                       "rebuild its walks and park motifs, written to --out")
    p.add_argument("--data", default="data/cuba/la-habana.npz")
    p.add_argument("--cover", default="data/cuba/cover.src", help="the WorldCover grid contravia cover wrote")
    p.add_argument("--out", required=True, help="where to write the rebuilt data file (never the one being played)")

    p = sub.add_parser("play", help="drive the city")
    p.add_argument("--data", help="the built city; data/cuba in a checkout, else the one the first run builds")
    p.add_argument("--at", type=_xz, default=(0.0, 0.0), help="start point as X,Z in local metres")
    p.add_argument("--shot", help="render offscreen, save this PNG and exit")
    p.add_argument("--frames", type=int, default=120, help="frames to run before --shot is saved")
    p.add_argument("--traffic", help="JSON file of traffic settings to change (see contravia/rules/traffic.py); turns traffic on")
    p.add_argument("--with-traffic", action="store_true", help="turn the traffic on; it is off by default")
    p.add_argument("--time", help='start the clock at "17:30", "Sun 08:00" or "2026-09-12 17:30" (10:00 by default); "now" is the machine\'s clock')
    p.add_argument("--sky", help="JSON file of sky settings to change (see contravia/weather.py, SkyConfig)")
    p.add_argument("--warp", type=float, default=1.0, help="run the clock this many times faster; for tests")
    p.add_argument("--height", type=float, help="with --screen map: the map camera's height over --at, in metres")
    p.add_argument("--yaw", type=float, default=0.0, help="with --screen map: the map's turn from north, in degrees")
    p.add_argument("--place", help="a collectible place's id (contravia/places.json): start on the street nearest it; "
                   "--screen aim aims at it and --screen card photographs it")
    p.add_argument("--screen", choices=["main", "free", "options", "quality", "pause", "photo", "map", "garage", "design", "drive",
                                        "aim", "card", "album", "province", "credits"],
                   help="open on this menu screen, or drive at once; main for a window, drive for --shot")
    p.add_argument("--quality", choices=["bajo", "medio", "alto", "ultra", "cine"],
                   help="play at this graphics preset (contravia/quality.py) instead of the saved one, for this run")
    p.add_argument("--no-pipeline", dest="pipeline", action="store_false",
                   help="run the systems and the render one after the other instead of overlapping them")
    p.add_argument("--mute", action="store_true", help="play no sound")
    p.add_argument("--vehicle", choices=["car", "boat"], default="car",
                   help="boat: steer a launch from the water nearest --at (spec 2026-11-21-boats-planes-mvp)")
    p.add_argument("--audio-out", help="record the sound to this WAV, with a WAV per bus beside it")

    p = sub.add_parser("stream", help="the streaming engine: pack the island, play it from the artefacts, bench it")
    p.add_argument("options", nargs=argparse.REMAINDER, help="pack, play or bench, with that command's options")

    p = sub.add_parser("bench", help="drive the fixed route and record frame times")
    p.add_argument("--data", default="data/cuba")
    p.add_argument("--time", default="Tue 08:00", help='traffic time for the run, as "Tue 08:00"')
    p.add_argument("--air", type=lambda v: [float(h) for h in v.split(",")], default=None, metavar="H,H",
                   help="after the route, fly the flight scene's line at these heights over the ground, in metres")
    p.add_argument("--showcase", action="store_true",
                   help="instead of the route, time the three scenes of bench/showcase.json at a graphics preset")
    p.add_argument("--preset", default="alto", choices=["bajo", "medio", "alto", "ultra", "cine"],
                   help="with --showcase: the graphics preset (contravia/quality.py)")
    p.add_argument("--knob", action="append", default=[], metavar="K=V",
                   help="with --showcase: change one knob of the preset, as far=7000 or tau=24,72; repeatable")
    p.add_argument("--size", type=_size, default=(1920, 1080), help="with --showcase: the frame, as 1920x1080")
    p.add_argument("--compare", action="store_true",
                   help="write bench/out/showcase.html with every showcase run of the history, side by side")

    p = sub.add_parser("route", help="print the GPS route between two points of the island: its steps, length and time")
    p.add_argument("--from", dest="start", required=True, help="LAT,LON where the car starts")
    p.add_argument("--to", required=True, help="LAT,LON of the destination")
    p.add_argument("--data", default="data/cuba")

    p = sub.add_parser("flowmap", help="draw the flow layer over the province at a time, as a PNG")
    p.add_argument("out")
    p.add_argument("--data", default="data/cuba/la-habana.npz")
    p.add_argument("--time", default="Tue 08:00", help='as "Sun 08:00"')
    p.add_argument("--traffic", help="JSON file of traffic settings to change")
    p.add_argument("--size", type=int, default=2000, help="width in pixels")
    p.add_argument("--box", help="x0,z0,x1,z1 in local metres; the whole province by default")

    p = sub.add_parser("climate", help="build the star, Milky Way and weather tables in contravia/sky_data (needs network)")
    p.add_argument("--cache", default="~/.cache/havana", help="where the downloads are kept")
    p.add_argument("--out", help="folder for the tables; contravia/sky_data by default")

    p = sub.add_parser("skymap", help="draw a year of the weather chain as a PNG: days down, hours across")
    p.add_argument("out")
    p.add_argument("--year", type=int, default=2026)
    p.add_argument("--sky", help="JSON file of sky settings to change")

    p = sub.add_parser("fleet-sheet", help="render a review sheet per fleet kind: a row per variant in four views")
    p.add_argument("outdir")
    p.add_argument("--kind", help="only this kind of vehicle (car, bus, truck, moto, ...)")

    p = sub.add_parser("dev", help="play under hot reload: a saved file in contravia/ rebuilds the game in the same "
                                   "window, with the car where it was; takes the options of play")

    p = sub.add_parser("building-tags", help="add what OSM says about each building (kind, levels, height, use, "
                                             "municipio) to a data file prepared before")
    p.add_argument("pbf")
    p.add_argument("--data", default="data/cuba/la-habana.npz")

    p = sub.add_parser("walls-check", help="count footprints, filler boxes and landmark walls inside a road; "
                                           "all must be 0")
    p.add_argument("--data", default="data/cuba/la-habana.npz")

    p = sub.add_parser("streets-check", help="count what stands on a street, where the ground covers it and "
                                             "where its surface breaks; all must be 0")
    p.add_argument("--data", default="data/cuba")
    p.add_argument("--province", help="check only this province, by name")
    p.add_argument("--around", help="X,Z,RADIUS in metres: check only the cells that near that point")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="processes at once")
    p.add_argument("--out", help="write every finding to this JSON file")
    p.add_argument("--fresh", action="store_true", help="check every cell again, whatever the last run kept")
    p.add_argument("--quick", action="store_true", help="check again only the cells where the last run found something "
                   "and those whose data changed, even after the code changed: the loop of a fix, not a release's check")

    p = sub.add_parser("timelapse", help="render a day of sky over the Capitolio as a video")
    p.add_argument("out")
    p.add_argument("--data", default="data/cuba")
    p.add_argument("--day", help="YYYY-MM-DD; by default the best day of the 2026 rainy season")
    p.add_argument("--start", default="04:30")
    p.add_argument("--minutes", type=int, default=1440, help="game minutes to cover")
    p.add_argument("--step", type=float, default=1.0, help="game minutes per frame")
    p.add_argument("--sky", help="JSON file of sky settings to change")

    args, extra = parser.parse_known_args(argv)
    if extra and args.command != "dev":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if args.command == "prepare":
        from contravia.prepare import main as prepare

        prepare(args.pbf, args.out, dem=args.dem, provinces=args.province, resume=args.resume, jobs=args.jobs,
                worldcover=args.worldcover)
    elif args.command == "source":
        from contravia.source import main as source

        source(args.pbf, args.dem, args.out, args.province, args.worldcover)
    elif args.command == "coast":
        import json
        from pathlib import Path

        from contravia import coast

        land, report = coast.read(args.pbf)
        report["bytes"] = coast.save(land, Path(args.out) / coast.NAME)
        print(json.dumps(report))
    elif args.command == "shore":
        import json
        from pathlib import Path

        from contravia import coast, shore

        features, report = shore.read(args.pbf, coast.load(Path(args.out) / coast.NAME))
        report["bytes"] = shore.save(features, Path(args.out) / shore.NAME)
        print(json.dumps(report))
    elif args.command == "causeways":
        import json

        from contravia import causeway

        print(json.dumps(causeway.write(args.pbf, args.out), ensure_ascii=False))
    elif args.command == "water":
        import json

        from contravia import water

        print(json.dumps(water.write(args.pbf, args.out), ensure_ascii=False))
    elif args.command == "regions":
        import json
        from pathlib import Path

        from contravia import regions

        shapes, report = regions.read(args.pbf, regions.named())
        report["bytes"] = regions.save(shapes, Path(args.out) / regions.NAME)
        print(json.dumps(report))
    elif args.command == "towns":
        from contravia import towns

        rows = towns.read(args.pbf)
        print(f"{len(rows)} towns, {towns.save(rows)} bytes in {towns.PATH}")
    elif args.command == "cover":
        import json
        from pathlib import Path

        from contravia import coast, cover

        grid, report = cover.build(coast.load(Path(args.out) / coast.NAME), os.path.expanduser(args.cache))
        report["bytes"] = cover.save(grid, Path(args.out) / cover.NAME)
        print(json.dumps(report))
    elif args.command == "build":
        if args.window or args.shot:
            from contravia.buildscreen import main as window

            code = window(args.source, args.home, shot=args.shot)
            if code:  # stopped mid-step: the pool's threads would hold the exit until their step ends
                import sys

                sys.stdout.flush()
                os._exit(code)
            raise SystemExit(0)
        from contravia.firstrun import main as build

        build(args.source, args.home)
    elif args.command == "relief":
        from contravia.terrain import main as relief

        relief(args.data, args.coast)
    elif args.command == "streets":
        from contravia.streets import main as streets

        streets(args.data, args.jobs)
    elif args.command == "walks":
        from contravia.walks import main as walks

        walks(args.data, args.jobs)
    elif args.command == "parks":
        from contravia.parks import main as parks

        parks(args.data, args.cover, args.out)
    elif args.command == "play":
        from contravia.game import main as play

        play(args.data or _city(), at=args.at, shot=args.shot, frames=args.frames, traffic=args.traffic, when=args.time,
             warp=args.warp, sky=args.sky, pipelined=args.pipeline,
             with_traffic=args.with_traffic, screen=args.screen, height=args.height, yaw=args.yaw,
             place=args.place, mute=args.mute, audio_out=args.audio_out, quality=args.quality,
             vehicle=args.vehicle)
    elif args.command == "dev":
        from manifoldx.cli import main as manifoldx

        manifoldx(["run", "-m", "contravia.cli", "--", "play", *extra])
    elif args.command == "stream":
        from contravia.stream.cli import main as stream

        stream(args.options)
    elif args.command == "building-tags":
        from contravia.buildingtags import main as building_tags

        building_tags(args.pbf, args.data)
    elif args.command == "walls-check":
        import sys

        from contravia.walls_check import main as walls_check

        sys.exit(walls_check(args.data))
    elif args.command == "streets-check":
        import sys

        from contravia.streets_check import main as streets_check

        around = tuple(float(v) for v in args.around.split(",")) if args.around else None
        sys.exit(streets_check(args.data, args.province, around, args.jobs, args.out, args.fresh, args.quick))
    elif args.command == "climate":

        from contravia.climate import main as climate

        climate(os.path.expanduser(args.cache), args.out)
    elif args.command == "skymap":
        from contravia.skymap import main as skymap

        skymap(args.out, args.year, sky=args.sky)
    elif args.command == "fleet-sheet":
        from contravia.fleetsheet import main as fleet_sheet

        fleet_sheet(args.outdir, kind=args.kind)
    elif args.command == "timelapse":
        from contravia.timelapse import main as timelapse

        timelapse(args.data, args.out, day=args.day, start=args.start, minutes=args.minutes, step=args.step,
                  sky_file=args.sky)
    elif args.command == "route":
        from contravia.gps import main as route

        code = route(args.data, args.start, args.to)
        if code:
            raise SystemExit(code)
    elif args.command == "flowmap":
        from contravia.flowmap import main as flowmap

        box = tuple(float(v) for v in args.box.split(",")) if args.box else None
        flowmap(args.data, args.out, args.time, traffic=args.traffic, size=args.size, box=box)
    elif args.command == "bench" and args.compare:
        from contravia import showcase

        print(showcase.compare())
    elif args.command == "bench" and args.showcase:
        from contravia import showcase

        showcase.main(args.data, preset=args.preset, knobs=dict(_knob(k) for k in args.knob) or None, size=args.size)
    else:
        from contravia.bench import main as bench

        bench(args.data, when=args.time, air=args.air)


if __name__ == "__main__":
    main()
