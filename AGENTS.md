# Contravía

An open-world driving game in a real-size Cuba, generated while you drive from OpenStreetMap data and building
rules per zone, on manifoldx, for the desktop. It is a technical demo for students and a stress test for manifoldx.

- The design is `docs/superpowers/specs/2026-11-13-havana-driver-design.html`; plans are in `docs/superpowers/plans/`.
  The port that removes the install build (shipped data, one quadtree, the streets generated from the graph) is
  `docs/superpowers/specs/2026-11-29-runtime-streaming-design.html`. Its plan, one system per slice and a drive at the end of
  each, is `docs/superpowers/plans/2026-11-29-runtime-streaming.html`; while it runs, `main` takes fixes only.
- The official sandbox is permanently free across all of Cuba, including every mechanic and sandbox activity. Ship the
  open world and its landmarks with the sandbox. Record the sources, licences and credits of geographic data and generated
  geometry by layer. Use CC-BY-SA-4.0 for original sandbox assets the project has the rights to license.
- Keep the optional commercial campaign in a separate data pack with its own licence. Its scripts, authored characters,
  dialogue, scenes and voice recordings belong there. Mechanics introduced for a mission belong in the GPL game.
  Verify that installing the sandbox alone provides the entire island and all sandbox activities.
- Licensing: `docs/superpowers/specs/2026-11-21-licensing-business-model-design.html`. Every path's licence is in
  `REUSE.toml` and `uvx reuse lint` checks it in CI, so a new top-level path needs a block there. Commit with
  `git commit -s`: CI rejects a pull request with a commit that is not signed off.
- Every commit is authored and signed off as `Alejandro Piad <apiad@apiad.net>` (`git config user.email`
  is set so in this clone) and carries no `Co-Authored-By` lines. The repository is public: no names of
  people, machines or servers in commits, docs or issues.
- `site/` is the landing page, published to https://apiad.github.io/contravia/ by
  `.github/workflows/pages.yml` on every push to main that touches it, `branding/` or `assets/fonts/`.
- The commercial name is Contravía; its brand (colours, fonts, logo, poster, how to make panels with klein) is in `branding/` and `know-how/branding.md`; the SVG icons, logo, palette and fonts the game draws are in `assets/`, written by `assets/build.py`; the approved UX (menus, free drive, map, options, pause, HUD, first run, icons) is `docs/ux/contravia-ux.html`.
- The game is always the whole island; there is no Havana-only build. `contravia prepare <cuba-latest.osm.pbf>`
  builds each of the 16 provinces (`contravia.geo.PROVINCES`, La Habana first) into `data/cuba/<slug>.npz` with the same
  pipeline (`--province` for one, `--resume` to go on, `--jobs` provinces at once, each in its own process of about 2.5 GB, half the cores by default); `contravia/world.py` joins them lazily, with `index.npz` and
  `summary/` written on first load. `contravia play` drives; `contravia bench` drives a fixed route and appends its
  numbers to `bench/history.jsonl`. The whole island takes about 25 minutes on the GPU machine.
- `contravia prepare ... --dem DIR` adds the ground's heights from the Copernicus GLO-30 tiles, downloaded into DIR
  from `https://copernicus-dem-30m.s3.amazonaws.com/<name>/<name>.tif` as needed and sampled through the island's
  projection (`terrain.read_terrain`): 30 m in La Habana, 90 m elsewhere. Without it the island is flat.
- `contravia stream` is the port that removes the install build. `contravia stream pack` reads the built island's
  `<slug>.npz` provinces and writes `data/stream/island.ctr` (about 16 MB at 90 m for the whole island, under the
  100 MB download ceiling): one lattice, a pyramid, 100 km blocks of zstd residual chunks, each land cell's two
  WorldCover classes at every level (the second and its share in one byte, from `cover.src`) so the ground blends
  their tones, and the causeways raised from `causeways.src` so a road over the sea is land. `contravia stream play`
  opens that file and builds the terrain while the camera moves: the ground cut exactly at the waterline, the sea
  plane at `rules.ground.WATER_Y`, the `cover` layer (the blended ground, the mottled material and the fine shore
  band from `shore.src` and `water.src`: beach, cliff, mangrove and shallows; a node's trees are grown and baked in
  `stream/forest.py` but wait for manifoldx to return every entity a frame spawn makes), `M` to fly up
  to the map and `G` to fly down to the ground under it (`contravia/flight.py`; a descent waits for the ground it
  lands on), `--layers` (or the number keys) for the systems and `F1` for the frame and node counters; nothing is
  baked first.
  `contravia stream bench` times the three scenes of `bench/stream.json` and appends them to `bench/history.jsonl`.
  The port's slices are `docs/superpowers/plans/2026-11-29-runtime-streaming.html`; while it runs, `main` takes fixes
  only and the old `play` path stays whole until slice 10 deletes it.
- The old game (`contravia play`, which the port's slice 10 deletes) runs on manifoldx's Python reference
  engine: `contravia/__init__.py` and the tests set `MANIFOLDX_CORE=python`. `contravia stream play` and
  `stream bench` select manifoldx's native Rust engine (`contravia/stream/cli.py`; `CONTRAVIA_CORE=python`
  opts out), and `tests/stream/test_app.py` drives and maps it offscreen. Remove the Python selection when
  slice 10 deletes the old path.
- `contravia source <pbf> --dem DIR` packs one `data/cuba-src/<slug>.src` per province, which the game ships; the first
  run (`contravia/firstrun.py`, `contravia build`) builds the island from them into the player's home, each province in
  its own process and several at once: about 19 minutes and 6 GB with three at once on the GPU machine. Pack the sources again whenever
  `contravia.source.VERSION` changes, with `contravia cover --out data/cuba-src` too, and publish them as the
  release `sources-v<VERSION>` (`cuba-src.tar.zst` of the folder) with `gh release create --latest=false`: the
  landing's download buttons follow the latest release, which must stay a game release. They are not in git: `packaging/build.sh` copies them from `data/cuba-src` (or
  `CUBA_SRC`) and refuses to package unless all 16 load at that version.
- Trees in parks, woods and meadows are not stored: each green area is kept as triangles per cell and its trees grow
  when the cell opens (`rules.trees.in_green`), the same every time.
- `contravia dev` takes the options of `contravia play` and runs it under manifoldx's hot reload: a saved file in
  `contravia/` rebuilds the game in the same window in about 3 s, with the car where it was (`engine.state.car`).
  Results that take seconds and depend only on their inputs (car meshes, traffic tables) survive a save through
  `contravia/kept.py`; the game stops its builders and its traffic thread on `shutdown`.
- `contravia play` drives anywhere on the island (`manifoldx emit teleport lat=20.02 lon=-75.83`); the traffic runs on
  the graph of the province the car is in and starts over when it crosses into another.
  `contravia bench` adds the scenes of `bench/cuba.json` after the Havana route when the world holds several
  provinces: a teleport to Santiago, a hill view over Havana and a 300 m flight toward Santa Clara.
- The map draws far land from the coast, not the relief (`contravia/coast.py`, spec
  `docs/superpowers/specs/2026-11-19-map-sea-coast-design.html`): OSM's `natural=coastline` joined into land
  polygons, kept as `coast.src` beside the province sources and in the built island. `prepare` and `source` write it;
  `contravia coast <pbf> --out data/cuba` adds it to an island already built. The index cuts it per node into each
  summary (`summary_version` 2 in `index.npz`; an older index is rewritten on load) and `summary_mesh` draws that land
  as one continuous ground with skirts and 800 m of shallows. An extract with no coastline keeps the old land.
- The map colours far land by what covers it (`contravia/cover.py`, palette in `contravia/rules/cover.py`): ESA WorldCover
  2021 at 100 m in `cover.src`, beside `coast.src`. `contravia cover --out data/cuba` downloads the tiles over the coast
  (deleting each once read) and writes it; the index keeps each square's class shares in its summary (`summary_version`
  3), and `summary_mesh` mixes the flat atlas tones and shades the slopes away from a north-west light.
  Far buildings are the city's blocks, not boxes (`contravia/summary.py`, `summary_version` 4): each built
  block cut by its streets, merged level by level across the streets a level no longer draws, in height tiers. Its licence
  (CC BY 4.0) asks for `contravia.cover.CREDIT` wherever the game names its data.
- The shore near the car is not the relief's hard edge (`contravia/shore.py`, `contravia/rules/shore.py`): a cell
  with sea within 40 m draws its ground on a 2.5 m grid where each node has a signed distance to the water and a
  share of four types: beach where OSM maps beach or sand, cliff where OSM maps one or the ground rises 4 m within
  30 m of the water, mangrove where OSM maps a wetland or WorldCover sees mangrove or wetland, rocky shore
  elsewhere. Each type has a profile (sand sloping into the water, a low rock shelf with seeded rocks baked in the
  cell, a cliff dropping straight into the sea, a mud flat with mangroves on stilt roots, `mangle` in
  `rules/species.py`), a band of shallows over the water that fades into the sea's colour, and keeps the ground's
  height within 4 m of anything built. The wheels and the trees stand on the same grid. OSM's features are kept in
  `shore.src` beside `coast.src` (3 MB): `contravia shore <pbf> --out data/cuba` writes it into a built island
  without rebuilding it, and `prepare` and `source` write it with the coast.
- The coast's land is never sea (`terrain.ashore`): the cleaned relief opens the surface model over 150 m and keeps
  a sample every 30 or 90 m, so a spit, a cay or a low shore comes out at 0 m, under `rules.ground.SEA`, and the game
  drew its streets and houses in the water (335 km² of Matanzas). `read_terrain(..., land=)` raises every sample on
  `coast.src`'s land to `terrain.LAND` (0.6 m, twice SEA: the waterline falls half way to the next sample of sea);
  `prepare` and `source` pass the coast. `contravia relief --data X.npz` does it to a built province in place; then
  rebuild its streets and walks, and the island's `causeways` and `water`, which are read on the relief, and delete
  `index.npz`: the far view keeps the old sea until the index and `summary/` are written again on the next load.
- A car driven into the sea sinks and comes back on the shore (`contravia/sea.py`): over the sea the wheels stand
  on a floor that goes down past the shallows (`Shore.floor`), under 0.7 m of water the car sinks for 2 s and at
  2.6 s stands, stopped, on the nearest dry road within 300 m or else the nearest dry land, facing inland.
- Causeways are land (`contravia/causeway.py`): every drivable road but a bridge or tunnel where it lies outside
  the coast's land (however far out), or, near the coast, on a strip with sea within 30 m both sides or where the
  relief is sea, is a causeway (a service road only on the coast's land, a dike: over open water it is a pier) (the
  pedraplenes to the cays, about 85 km island-wide; OSM's `embankment` is not trusted). Its bank is
  the road plus 2.5 m of earth either side with its crown 1.7 m over the water, ramping down to the land at 5 %,
  and riprap sloping 1:1.5 into the sea: the shore makes it land with a fifth type, riprap (big grey seeded rocks,
  grass on the shoulders), and `World.cell` raises the streets, kerbs, paint and pavements onto the crown. It is
  kept in `causeways.src` beside `coast.src` (100 KB): `contravia causeways <pbf> --out data/cuba` (about 45 s,
  on the island's relief) writes it without rebuilding; `prepare` and `source` write it, the first run copies it,
  and the index adds the banks to the map's land when it is next written.
- Inland water is the sea at another height (`contravia/water.py`): OSM's rivers, canals and streams
  (`waterway=`), lakes and reservoirs (`natural=water`), each at a level from the relief. A waterway lies 1.5 m under
  the relief along its line and never rises downstream, so it carves the valley the smoothed relief closes (45 m at
  most for a river); a lake takes a low height of its outline; where the relief is sea, the water is the sea's. A
  road that crosses water without a bridge keeps its ground, as over a culvert. It is kept in `water.src` beside
  `coast.src` in 1 km tiles: `contravia water <pbf> --out data/cuba` writes it on the provinces' relief without
  rebuilding, `prepare` and `source` write it and the first run copies it. A cell with water within 46 m draws the
  shore's 2.5 m grid with that water as its sea (`rules/shore.py`: `Field.s` is how far a node's nearest water
  stands over the sea, the bank type slopes up to the relief and turns to rock where steep, and water over the sea
  is drawn by the grid, since no plane lies under it). The wheels go down under it; a car sinks where the water is
  wider than about 22 m and fords the rest (`sea.in_sea(..., level)`). A pier goes 50 m under the relief, so it
  stands on a carved bed: run `contravia streets` after `contravia water` on data built before it.
- What changes by place is in `contravia/regions.toml` (`contravia/regions.py`, spec
  `docs/superpowers/specs/2026-11-20-regions-design.html`), applied when a cell opens: the municipio rules of
  buildings, Guanabacoa's two storeys, and cemeteries (`landuse=cemetery`) with no filler houses and no laid parks.
  A region named by OSM tag or id finds its polygon in `regions.src` beside `coast.src` (72 KB, with OSM's service
  roads and footways inside cemeteries): after naming a new one, run `contravia regions <pbf> --out data/cuba`
  (about 20 s); `source` writes it with the coast and the first run copies it.
- `blocks.fill = "cemetery"` lays out a cemetery (`contravia/cemetery.py`): a wall behind the streets round it with a
  gate, lanes from OSM (a 20 m grid where it maps none), seeded plots of 1.2 x 2.4 m (slabs, tombs, crosses, angels)
  and pantheons along the main lanes (`cemetery.pantheons`). `contravia/graveyard.py` draws the plots as instances
  by level of detail with the forest's fade (`rules/tombs.py`), the cell mesh holds the wall, far summaries draw
  pale stone and pantheon boxes, and the car hits the wall, pantheons and raised tombs (walls.py), never a slab.
- In the map the camera stretches heights (`mapview.exaggeration`: 1 up to 10 km of height, 20 at 1 000 km, through
  manifoldx's `Camera.vertical_scale`), the summaries mix in height tints from the city stage up and shade the
  slope as stretched at their level (`rules/cover.py`): a stylised relief atlas, not a photo.
- The map's v2 (spec `docs/superpowers/specs/2026-11-20-map-v2-design.html`): the camera follows a target
  (`mapview.follow`; the wheel zooms toward the pointer, a drag glides on), cities and towns from OSM
  (`contravia/towns.json`, written by `contravia towns <pbf>`) show as medallions and named dots
  (`emblems.py` lays them out, `emblemlayer.py` draws them as GUI panels attached only while used), and the roads
  are manifoldx's `engine.lines` over the relief (`maproads.py`: the root summary's main roads and the drawn far
  views' streets; far meshes keep their roads only to `summary.ROAD_LEVELS`). `manifoldx emit map
  '{"x":..,"z":..,"h":..}'` opens the map there and `engine.state.map` reports its camera and line counts;
  `bench/map_flight.py` flies a fixed path offscreen and prints wall and main-thread CPU per frame.
- `contravia prepare` also builds the road graph traffic drives on (g_* arrays); data from before layer 2 plays with no traffic.
- A road that crosses a province border is cut at a junction both provinces' graphs hold (the same OSM node), where
  the GPS joins them. Whether a road leads somewhere is asked over the province plus `prepare.GRAPH_MARGIN` (2 km,
  inside the box `read_osm` already reads), and only the edges with their midpoint in the province are kept. A
  one-way piece into the border has no turn out of it in its province's graph: a traffic car drives off its end
  and the flow empties it. Provinces prepared before this lack those pieces (Bacunayagua's bridge among them).
- `contravia prepare` then builds the street surface from that graph (`contravia/streets.py`): avenues' two carriageways
  joined, junctions merged and rounded, each junction on the plane that fits the ground under it and each street
  5 cm over the ground, tilted with it across up to 8 % (`streets.CROSS`; on a steeper hillside it is built up on
  its low side, each kerb's built-up height comes down 2 % along the street past a bend, `SETTLE`, with the street
  banked up to 25 % meanwhile, `BANK`, and a junction's plane is no steeper than `SLOPE`), cut per cell and triangulated. The cells draw
  it and the wheels stand on the same triangles (`contravia/surface.py`). `contravia streets` rebuilds it in an existing
  data file in about a minute, without reading OSM again: `--jobs` processes, every core by default (`streets.pmap`
  forks them; `prepare` and `build`, which run several provinces at once, keep one each). Data without it draws the old
  per-segment ribbons.
- Bridges and tunnels come from OSM's bridge, tunnel and layer tags (`g_layer`): each level of streets is built
  apart, a bridge stands 6 m over what it crosses, a tunnel runs 8 m under the ground or 14 m under the sea, and the
  streets they leave from ramp to them at 8 %. The ends of one bridge or tunnel agree at its own junctions and with
  the ground they leave from; a ramp too long for its street goes on through the junction after it (16 % on the
  streets that turn off there); a tunnel's mouth is no deeper than the street before the next junction lets a ramp
  reach, unless a street or the sea is over it; a deck does not come down between two streets it clears. A bridge over a
  valley, where the ground drops `streets.VALLEY` (10 m) under the line between its ends, holds its ends up
  (`streets._hold_ends`): each stands as high as the street it leaves from can come down to at 8 % from its far
  end, and that street runs on a fill where the ground falls faster, since a 90 m relief lays a gorge's walls
  under the bridge's ends. `contravia/structures.py` dresses them (decks, parapets, piers, tunnel
  walls, roofs and lamps, open cuts with the ground left out over them); a wheel stands on the surface level with
  it (`Surface.height(..., near=)`) and a wall stops the car only at its own heights.
- `contravia prepare` then lays the pavements (`contravia/walks.py`): a road-network face built over more than 30 %
  (12 % in the old centre) rises 15 cm kerb to kerb; elsewhere each building gets a 1.5 m platform and a path to
  its street. Every raised edge is bevelled so a wheel rolls up it, and outside dense blocks a street edge that
  stands 10 cm or more over the ground gets a verge: a 0.5 m shoulder at its height, then a 2.5 m slope down. The
  cells draw them with manifoldx's pavement patterns and the wheels stand on them. `contravia walks` rebuilds them
  in an existing data file in about a minute (`--jobs`, as `streets`); the verges read the streets, so after
  `contravia streets` run it too.
- `contravia prepare` turns blocks with few or no buildings into parks (`contravia/parks.py`, spec
  `docs/superpowers/specs/2026-11-18-parks-design.html`): city parks with paths, plaza and centrepiece, paseos, the paved
  Prado and wild parks outside the city, some with a lake. Outside La Habana's eight municipios a park is urban when
  WorldCover sees at least a quarter of the 200 m round it built (`parks.in_town`), any town on the island: a city
  park, or a tiled plaza with laurels in planters, benches and a statue, glorieta or fountain when it is a small
  square in a dense centre; else wild. `contravia parks --data X.npz --out Y.npz` gives a built province's stored
  parks today's kinds from `cover.src` and rebuilds its walks and motifs into Y, without a prepare (about 9 minutes). `contravia/props.py` builds their motifs as `park_tris`, the
  car hits `park_walls`, and `contravia walks` rebuilds them with the pavements. Land OSM tags as a cemetery, industry,
  a school or a sports ground never becomes a park. A park the drawn street surface covers more than half of
  (`parks.COVERED`, such as the strip between an avenue's carriageways that `streets.py` joins) is left out before
  the walks pave it, and no motif, bench, lamp or lake stands on the street triangles (`clearance.cell_streets`).
- OSM lacks the houses of whole towns (Guanabacoa, Cotorro), so an empty block is not trusted to be a park:
  `prepare --worldcover DIR` and `source --worldcover DIR` (required) read ESA WorldCover's built-up class on a 20 m
  grid over each province (`contravia/builtup.py`, tiles downloaded into DIR) and keep it in the province's `Raw`;
  a block the satellite sees at least half built (`parks.SEEN_BUILT`) is never a park unless OSM calls it green, and
  keeps its filler houses.
- No tree's look is stored (`contravia/rules/trees.py`, `contravia/rules/species.py`, spec
  `docs/superpowers/specs/2026-11-18-trees-design.html`): when a cell opens, `cell_trees` gives each tree a species
  from its zone, its park and a seed from its position. A cell's mesh holds no tree: `contravia/forest.py` keeps one
  row per tree of each cell drawn in full and spawns it as GPU instances of its species' meshes, which a grammar per
  species grows at three levels of detail (`contravia/rules/treegrammar.py`: trunk, branch levels, leaf clusters);
  each tree moves between levels by its distance to the camera, and its Tint (manifoldx) carries the date's colours
  (flowering, autumn leaves, bare in the dry season). A tree at LOD 0 within 25 m also carries a layer of small
  leaves over its clusters or leaflets along its fronds (`contravia/rules/foliage.py`, per species `FOLIAGE`), instances that sway in
  the shader, spawned, dropped and faded by the same level-of-detail pass. The car hits the trunks of the same trees (`walls.py`).
- Grass is not stored either (`contravia/grass.py`): a cell drawn in full lays, on a thread, a patch on every 2 m
  grid spot of its green and of its laid parks' lawns, and shorter, drier tufts on about half of every other spot of
  bare land, clear of its streets, roads, pavements, park motifs, buildings, filler houses, landmarks and the sea. Near the sea it grows only past the shore's sand, rock, cliff and mud, on the
shore's grid (`rules.shore.vegetated`). The
  city data holds no plazas, car parks, rail yards or inland water outside the paved blocks, so grass grows there. A
  built cell's yards and lots also grow an odd tree (`grass.yard_trees`, 3 m off every house), which `cell_trees`
  takes, so the forest draws it and the car hits it. The
  patches are instances of two meshes of blades (dense to 20 m, sparse to 45 m), sway and part round the car in manifoldx's vertex shader
  (`StandardMaterial(sway=)`, `engine.benders`), and are respawned only when their level changes.
- `contravia play` opens on the main menu (`contravia/menu.py`, drawn as `docs/ux/contravia-ux.html` shows): Story and the
  Cuba map are "próximamente", Free drive sets place, time, day, weather, traffic and clock speed
  (`contravia/settings.py`), Esc pauses, and the options are kept in the user's config folder
  (`$CONTRAVIA_CONFIG` in tests). The HUD (`contravia/hud.py`) has the time and weather, the minimap with its N badge,
  the municipio and the speed with a drawn gearbox. `--screen main|free|options|pause|photo|drive` opens a screen or
  drives at once; with `--shot` it saves that screen as a PNG (drive by default), and `contravia dev` reloads into the drive.
  `--screen map --height 220000 --at X,Z --yaw 30` opens the map's camera that high over that point, for shots of each stage.
  The menu's flags below fill in the free drive's rows. Driving starts at the Capitolio at 10:00 today; `--time "Sun 08:00"` or `"17:30"` starts the clock elsewhere,
  `--time now` runs it on the machine's clock, `--warp 60` speeds it up for tests. The keys ramp the wheel and the
  pedals (`contravia/input.py`). `contravia play --traffic my.json` changes demand settings
  (`contravia/rules/traffic.py`, only the keys the file names). While playing, `manifoldx emit traffic_config population=3000000` changes settings and
  `manifoldx emit close x=... z=... minutes=40` closes a street; `engine.state.traffic` reports the numbers.
  `contravia/quality.py` holds the graphics presets (Bajo, Medio, Alto, Ultra, Cine; Alto is the game as it was):
  `--quality ultra` plays one for a run, `manifoldx emit quality preset=bajo` or `rain_pool=6000` changes it while
  playing, and `engine.state.quality` reports the preset and every knob.
- The Garaje (`contravia/menu.py`, drawn as `docs/superpowers/specs/2026-11-18-garaje-design.html` proposes) browses
  every vehicle of `contravia/rules/fleet.py` turning in the street, edits a copy's knobs inside their ranges
  (`contravia/rules/designs.py`: the union over the fleet's eras of that one table, clipped to manifoldx's
  `Params.ranges()` and narrowed live by its `validate()`), saves designs as
  JSON in the config folder's `garaje/` (`contravia/garage.py`) and drives any car, bus or truck from the main menu,
  the free drive's Vehículo row or the pause. A vehicle builds on a worker thread; names are never trademarks.
  `--screen garage|design --shot` saves either screen.
- The car is `manifoldx.vehicles` (spec `docs/superpowers/specs/2026-11-18-vehicle-physics-design.html`): a rigid body on
  ray wheels with tyres, engine, gearbox and brakes, stepped at 120 Hz by `contravia/car.py` (`Driven`); each family's
  numbers are in `contravia/rules/handling.py` and `tests/test_handling_targets.py` holds them to the spec's targets.
  The «Ayuda al manejo» option has six levels, from 0 (almost autopilot) to 5 (real), in `contravia/driving_help.py`
  (spec `docs/superpowers/specs/2026-11-20-driving-help-design.html`); a level sets the four chassis assists' strengths,
  `Options.locked_assists` keeps some off, and `Road.locate` finds the car's edge, lane and distance along it.
  While driving, L turns it to the next level (5, 4, ... 0, then 5 again, `next_level`) as the options would,
  saves it and names the level on the HUD for a moment.
- Every sound is synthesized while the game runs (spec `docs/superpowers/specs/2026-11-20-audio-design.html`); no
  recorded audio is ever committed. `contravia/audio/` builds Euterpe graphs (engines from the rpm and the throttle with
  each family's numbers in `contravia/rules/sound.py`, tyres, wind, crashes, the horn on H, rain, thunder, the sea, the
  four loudest traffic cars, ambience and music by biome, menu sounds); `manifoldx.audio` plays them in a sound
  process, and a music process composes 2 bars ahead. Both live as long as the interpreter, so `contravia dev` keeps
  them and re-imports the audio modules in them. `contravia/regions.toml` may set a place's `audio.biome` or
  `audio.music`. `contravia play --mute` plays nothing, `--audio-out drive.wav` records the mix with a WAV per bus;
  `engine.state.audio` reports voices, levels, CPU and underruns, and `contravia bench` adds them to its line.
- The GPS (`contravia/gps.py`, spec `docs/superpowers/specs/2026-11-20-gps-design.html`) routes from anywhere to
  anywhere on the island over one routing graph, the 16 provinces' graphs joined where they share an OSM node, kept
  in `route.npz` beside `index.npz` (about 42 MB). It is built by the first run, by `contravia route`, or on the
  router's thread the first time a route is asked, and again when a province file is newer or `gps.ROUTE_VERSION`
  changes. `contravia route --from LAT,LON --to LAT,LON` prints a route's steps in Spanish, its length and time.
- A script of your own that builds `Game` (custom shots, probes) must run its code under
  `if __name__ == "__main__":`: the streamer starts worker processes with spawn, which re-imports the script and
  fails with "start a new process before the current process has finished its bootstrapping phase".
  `contravia play` starts those workers first (`game.start_builders()`, after setting `HAVANA_DATA`), so they
  load the world while the game's process does; a script can do the same and pass them as `Game(builders=...)`.
- `contravia flowmap out.png --time "Tue 08:00" [--traffic my.json]` draws the flow layer over the province without a
  window; `contravia bench --time ...` adds traffic numbers to the run.
- `contravia fleet-sheet OUTDIR [--kind car]` renders one review PNG per kind: a row per variant of `contravia/rules/fleet.py`
  (the ten kinds' families, eras, ranges and colourways) in four views, offscreen; `variant(kind, family, k)` is seeded.
- `contravia bench --showcase [--preset ultra] [--knob far=7000] [--size 2560x1440]` times the three scenes of
  `bench/showcase.json` (the Malecón at sunset, Obispo at noon, the hill over the Castillo) at one graphics preset,
  30 s each once drawn, with GPU ms per pass where manifoldx can measure it and VRAM from nvidia-smi; a few minutes.
  It appends a line to `bench/history.jsonl` and saves its shots in `bench/out/showcase/`; `contravia bench
  --compare` writes `bench/out/showcase.html` with every run side by side.
- `bench/pipelined.py` drives the bench route's first leg offscreen and measures a frame serial against pipelined,
  where the engine draws this frame while the next frame's systems run on a worker; `--check` drives the same leg
  under `MANIFOLDX_PIPELINE=check` to catch a system that writes what the render reads.
- The sky follows the same clock: sun, moon, planets and stars (`contravia/sky.py`) and Havana's weather from a chain
  learnt from ERA5 (`contravia/weather.py`). `contravia climate` rebuilds the tables in `contravia/sky_data/` (needs network;
  the game never does). `--time "2026-07-18 23:00"` takes a full date; `--sky my.json` changes `SkyConfig` keys;
  while playing, `manifoldx emit weather state=storm minutes=30` and `manifoldx emit sky_config city_glow=0`;
  `engine.state.sky` reports it. `contravia skymap out.png` draws a year of weather; `contravia timelapse out.mp4`
  renders a day over the Capitolio.
- No building or filler box stands in a road's drivable width (`contravia/clearance.py`): the cells and the walls the
  car hits leave out the same boxes, and cut each one back off the street triangles the cells draw
  (`clearance.streets_around`), which are wider than the tagged width at narrow streets, junctions and avenues. Service roads a landmark's walls cross are not drawn and the car is never put
  on them; the Malecón leaves out its wall pieces across the coast road. `contravia walls-check` counts what would
  stand inside a road over all of Havana and must read 0 (about 3 minutes; it needs `data/`, so it is not a rift
  rule; tests/test_walls.py checks the same rule on the fixture city).
- Every street is clean (`contravia/streets_check.py`): `contravia streets-check [--province X] [--around X,Z,R]
  [--out findings.json]` walks a built island's cells and counts, on the street surface the cells draw, the ground
  or water standing over it, steps and steep triangles in it (over 30 %, unless the street only climbs along
  itself what the ground climbs there, `Check._climbs`: across, 30 % holds), the walls the car hits inside it by source (the
  segments `walls.parts` gives the car), bridge and tunnel walls across it at the car's height, and bridge
  dressing, pavements and park motifs drawn in the 3.5 m over the asphalt. An avenue's median (`structures.MEDIAN`
  paints: kerb, paving, lamps, Boyeros' wall as `BARRIER`) is no part of the surface. Every count must read 0; a province
  takes about 4 minutes on 11 processes the first time, and it needs `data/`, so it is not a rift rule. A run keeps
  each cell's findings in `streets-check.kept` beside `index.npz` with a fingerprint of the data of the cells two
  round it; the next run checks again only the cells whose fingerprint changed (after `contravia streets` or `walks`
  on a province, the cells they changed), and all of them when the island's relief or files (`ISLAND`) or a module
  the last run loaded changed. The modules that build the data (`BUILDERS`) are left out of that, since their work
  is in the cells; `--fresh` checks everything again, which a release does. `--quick` is the loop of a fix: it
  checks again only the cells where the last run found something (2 % of the cells with streets) and those whose
  data changed, whatever code or files changed since, and keeps its findings apart (`streets-check.quick`); it
  cannot see a fault a change brought to a cell that was clean, which the next full run does. What keeps them clean: a
  bridge's two carriageways are one deck (`streets._split_twins`, `_share_twins`), a cut starts where its street
  first dips under the ground (`structures._below`), a street laid on the ground is raised clear of every crease
  of the drawn ground (`streets._clear_ground`), no trunk reaches the streets round its cell
  (`rules.trees.off_trunks`), and no verge is laid across a street that climbs off the ground (`walks._free_edges`).
- Collectible places (spec `docs/superpowers/specs/2026-11-19-collectible-places-design.html`): `contravia/places.json`
  is written outside the repo from EcuRed and OSM and reviewed by hand; replace it whole, never edit it here.
  `contravia/collect.py` loads it into world metres by cell, finds the places near a point and judges how a camera
  frames a place's box.
  While driving, the nearest place without a photo that is in reach and in sight shows at the bottom (`hud.set_spot`);
  F aims a camera over the car at it (menu `aim`), SPACE judges the framing, and a good one saves
  `fotos/<id>.png` and `coleccion.json` in the config folder (`contravia/album.py`) and shows the place's card.
  `contravia play --place ID` starts on a street that frames it; `--screen aim` or `--screen card` with `--shot`
  saves those screens.
  The minimap and the map's «Lugares» layer show every place with an icon per kind (`contravia/placemarks.py`), grey
  until photographed; from `placemarks.CITY_H` up the map joins them by municipio. ENTER on a place offers its card
  (`Menu.view_card`) or driving there (`Game.drive_to`).
  «Álbum» in the pause and the main menu tallies them by province and kind (`album.tally`) and pages through a
  province's cards; `--screen album` or `--screen province` (of `--place`, else La Habana) with `--shot` saves them.
  A place OSM has only as a point (`landmarks.generic.is_point`: its type's default box) of a type that is not a
  building gets a generic piece seeded from its id, off the streets, and its box becomes the piece's.
- The game grows in layers, and every layer covers the whole city. Never detail one district ahead of the rest.
- Same inputs, same city: every random draw is seeded from an OSM id or a block centroid.
- `data/` is never committed: no OSM extract, no npz.
- Code is for students: one job per module, docstrings in full sentences.
- An engine limit is fixed in manifoldx with a benchmark, not worked around here.
- Gates: a merge to main needs green tests and nothing else. The full `contravia bench` (the whole route, about
  15 minutes a run) runs only before a release. To make something faster, measure only the part being optimised,
  with a profile of a few minutes at most, before and after each change; never wait on the full bench to learn
  what a profile already shows, and never run it on every iteration.
- Checks: `rift check` (tests and lint). Before you push, run `fastci` (install it once with `uv tool install git+https://github.com/syalia-srl/fastci@v0.4.0`): the tests your change can break, about 3x faster than `uv run pytest -n auto -m "not slow"`. CI
  (`.github/workflows/test.yml`) runs `fastci`: whole on main and, in a PR, only the tests the diff can break.
