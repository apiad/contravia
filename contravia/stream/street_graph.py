"""Versioned whole-island street data shared by the streaming consumers."""

from __future__ import annotations

import gzip
import json
import math
import os
import sqlite3
from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import astuple
from itertools import pairwise
from pathlib import Path

from contravia.stream.street_store import (
    COARSE_WIDTH,
    INDEXED_VERSIONS,
    SQLITE_MAGIC,
    VERSION,
    NodeRecords,
    Records,
    StreetStore,
    write,
)
from contravia.street_alignment import ALIGNMENT, STATIONING, Alignment

NAME = "streets.ctg"
LEGACY_VERSION = 1
INDEX_CELL = 2000  # metres, anchored at world (0, 0)
PROJECTION = "contravia.geo.to_local"
# Same width bands as summary.min_width, with all streets kept at level zero.
LOD_WIDTHS = (0, 6, 6, 8, 8, 8, COARSE_WIDTH)

COUNTRY_LEVEL = 9
PRIMARY_CLASSES = frozenset({"motorway", "trunk", "primary"})
COUNTRY_CLASSES = PRIMARY_CLASSES | {"secondary"}
CONNECTOR_CLASSES = frozenset({"tertiary", "unclassified"})
MAX_CONNECTOR_M = 1000
MapEdge = tuple[int, tuple[tuple[float, float], ...], float, str | None, int, bool, bool]


def _country_candidate(profile):
    tags = profile["osm"]
    return (tags["highway"].removesuffix("_link") in COUNTRY_CLASSES
            or tags["highway"] == "tertiary_link"
            or tags.get("junction") in {"roundabout", "circular"}
            or profile["structure"] in {"bridge", "tunnel"})

def _country_refs(edges, profiles, nodes):
    """Keep major roads and the connected secondary network between their mouths."""
    major = set()
    links = defaultdict(set)
    for ref, edge in enumerate(edges, 1):
        profile = profiles[edge["profile"]]
        if profile["osm"]["highway"].removesuffix("_link") in PRIMARY_CLASSES:
            major.add(ref)
        elif not _country_candidate(profile):
            continue
        links[edge["a"]].add(ref)
        links[edge["b"]].add(ref)

    # Walk from the primary network, leaving detached secondary roads and rings out.
    keep = set(major)
    pending = deque(major)
    visited = set()
    while pending:
        edge = edges[pending.popleft() - 1]
        for node in (edge["a"], edge["b"]):
            if node not in visited:
                visited.add(node)
                for ref in links[node] - keep:
                    keep.add(ref)
                    pending.append(ref)

    for ref in _short_connectors(visited, keep, edges, profiles, nodes):
        keep.add(ref)
        edge = edges[ref - 1]
        links[edge["a"]].add(ref)
        links[edge["b"]].add(ref)

    # Remove dead-end secondary branches recursively. A self-loop at a
    # connected roundabout contributes two mouths to its node.
    leaves = deque(node for node in visited if len(links[node]) == 1)
    while leaves:
        node = leaves.popleft()
        if len(links[node]) != 1:
            continue
        ref = next(iter(links[node]))
        edge = edges[ref - 1]
        if ref in major or edge["a"] == edge["b"]:
            continue
        keep.remove(ref)
        for end in (edge["a"], edge["b"]):
            links[end].remove(ref)
            if len(links[end]) == 1:
                leaves.append(end)
    return keep


def _short_connectors(terminals, keep, edges, profiles, nodes):
    """Find public short connectors between corridor nodes using source-way continuity."""
    found = set()
    for start in terminals:
        for first in nodes[start]["mouths"]:
            ref = abs(first)
            if ref in keep or ref in found:
                continue
            edge = edges[ref - 1]
            profile = profiles[edge["profile"]]
            if profile["osm"]["highway"] not in CONNECTOR_CLASSES or not profile["general_access"]:
                continue
            length = 0.0
            path = set()
            mouth = first
            while abs(mouth) not in path:
                ref = abs(mouth)
                edge = edges[ref - 1]
                points = (nodes[edge["a"]]["xz"], *edge["knots"], nodes[edge["b"]]["xz"])
                length += sum(math.dist(a, b) for a, b in pairwise(points))
                if length > MAX_CONNECTOR_M:
                    break
                path.add(ref)
                end = edge["b" if mouth > 0 else "a"]
                if end in terminals:
                    if end != start:
                        found.update(path)
                    break
                way = edge["osm_ways"][-1 if mouth > 0 else 0]
                onward = [n for n in nodes[end]["mouths"] if n != -mouth
                          and edges[abs(n) - 1]["osm_ways"][0 if n > 0 else -1] == way]
                if len(onward) != 1:
                    break
                mouth = onward[0]
    return found


def _map_layer(profile):
    return profile["layer"] if profile["structure"] != "none" else 0


def _map_edge(ref, edge, profile, start, end):
    points = tuple(tuple(point) for point in (start["xz"], *edge["knots"], end["xz"]))
    return (ref, points, profile["width_m"], profile["osm"].get("surface"), _map_layer(profile),
            any(mouth not in (ref, -ref) for mouth in start["mouths"]),
            any(mouth not in (ref, -ref) for mouth in end["mouths"]))


def _cells(bounds):
    x0, z0, x1, z1 = (math.floor(v / INDEX_CELL) for v in bounds)
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            yield x, z


def _overlaps(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _bounds(points):
    x, z = zip(*points)
    # The shared cubic lies in the union of 1 m capsules around the source chords.
    return [min(x) - 1, min(z) - 1, max(x) + 1, max(z) + 1]


def _rectangle(bounds):
    if (len(bounds) != 4 or not all(math.isfinite(v) for v in bounds)
            or bounds[0] > bounds[2] or bounds[1] > bounds[3]):
        raise ValueError("Expected finite ordered world bounds (min_x, min_z, max_x, max_z)")
    return bounds


class StreetGraph:
    """Open the graph once and query full edges in any world rectangle or terrain cell."""

    @classmethod
    def discover(cls, folder: str | Path) -> StreetGraph | None:
        """Return None for a terrain-only installation. Report bad sidecars explicitly."""
        path = Path(folder) / NAME
        try:
            return cls(path)
        except FileNotFoundError:
            if path.is_symlink():
                raise
            return None

    def __init__(self, path: str | Path):
        path = Path(path)
        self._store = None
        self._path = path
        try:
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                self._signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                magic = stream.read(len(SQLITE_MAGIC))
            if magic == SQLITE_MAGIC:
                self._store = store = StreetStore(path)
                data = store.manifest
                if data["format"] != "CTG" or data["version"] not in INDEXED_VERSIONS or data["version"] != store.version:
                    raise ValueError("unsupported format or version")
                self._metadata(data)
                counts = data["counts"]
                self.nodes = NodeRecords(store, counts["nodes"])
                self.edges = Records(store, "edges", counts["edges"])
                self.profiles = Records(store, "profiles", counts["profiles"])
                self.turn_rules = Records(store, "turn_rules", counts["turn_rules"])
                if not self.edges:
                    raise ValueError("empty street graph")
            elif magic.startswith(b"\x1f\x8b"):
                self._open_legacy(path)
            else:
                raise ValueError("unsupported format or version")
        except FileNotFoundError:
            raise
        except (OSError, EOFError, ValueError, TypeError, KeyError, IndexError, AttributeError,
                sqlite3.Error) as exc:
            self.close()
            raise ValueError(f"{path}: invalid streets.ctg ({exc})") from exc

    def sidewalk_profiles(self):
        """Load the build-time selection or derive it once before starting play."""
        from contravia.stream import sidewalk_profile

        if isinstance(self._sidewalks, bytes):
            return self._sidewalks
        if self._sidewalks is not None:
            version, encoded = self._sidewalks
            if version == sidewalk_profile.VERSION:
                packed = bytes.fromhex(encoded)
                if len(packed) == len(self.edges):
                    self._sidewalks = packed
                    return packed
        self._sidewalks = sidewalk_profile.installed(
            self._path, self._signature, self.edges, self.profiles, self.nodes)
        return self._sidewalks

    def close(self):
        """Close the indexed file after its workers have finished using the graph."""
        if self._store is not None:
            self._store.close()

    def _metadata(self, data):
        if (data["projection"], data["alignment"], data["stationing"], data["index_cell"]) != (
            PROJECTION, ALIGNMENT, STATIONING, INDEX_CELL
        ):
            raise ValueError("unsupported coordinate, station or index contract")
        self._sidewalks = data.get("sidewalks")
        self.road_rules = data.get("road_rules", 0)
        self.vehicle_classes = tuple(data.get("vehicle_classes", ()))
        if self.road_rules:
            from contravia.stream.road_network import READABLE_RULES

            if self.road_rules not in READABLE_RULES:
                raise ValueError(f"unsupported road construction rules {self.road_rules}; supported versions: {READABLE_RULES}")
        self.source_sha256 = data["source_sha256"]
        self.source_bounds = data["bounds_wsen"]
        self.province_shapes = data.get("province_shapes", {})
        if len(bytes.fromhex(self.source_sha256)) != 32:
            raise ValueError("invalid source digest")

    def _open_legacy(self, path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        if data.get("format") != "CTG" or data.get("version") != LEGACY_VERSION:
            raise ValueError("unsupported format or version")
        self._metadata(data)
        self.nodes = data["nodes"]
        self.edges = data["edges"]
        self.profiles = data["profiles"]
        self.turn_rules = data["turn_rules"]
        if not self.edges:
            raise ValueError("empty street graph")
        for profile in self.profiles:
            if not math.isfinite(profile["width_m"]) or profile["width_m"] <= 0:
                raise ValueError("invalid edge width")
            if any(type(profile[direction]) is not bool for direction in ("forward", "backward")):
                raise ValueError("invalid edge directions")
        self._index = {}
        references = set()
        for x, z, refs in data["index"]:
            if (type(x) is not int or type(z) is not int or (x, z) in self._index
                    or any(type(i) is not int or not 1 <= i <= len(self.edges) for i in refs)):
                raise ValueError("invalid cell posting")
            self._index[x, z] = refs
            references.update(refs)
        if len(references) != len(self.edges):
            raise ValueError("index omits edges")
        self._extent = _bounds([(x * INDEX_CELL, z * INDEX_CELL) for x, z in self._index])
        self._extent[2] += INDEX_CELL
        self._extent[3] += INDEX_CELL
        self._by_id = {}
        for i, edge in enumerate(self.edges, 1):
            _rectangle(edge["bbox"])
            knots = edge["knots"]
            if len(edge["osm_nodes"]) != len(knots) + 2 or any(
                len(point) != 2 or not all(math.isfinite(v) for v in point) for point in knots
            ):
                raise ValueError("invalid edge knots or source nodes")
            if edge["osm_nodes"][0] != edge["a"] or edge["osm_nodes"][-1] != edge["b"]:
                raise ValueError("invalid edge source endpoints")
            profile = edge["profile"]
            if type(profile) is not int or not 0 <= profile < len(self.profiles) or edge["id"] in self._by_id:
                raise ValueError("invalid edge ID or profile")
            self._by_id[edge["id"]] = i
            for end, ref in (("a", i), ("b", -i)):
                if ref not in self.nodes[edge[end]]["mouths"]:
                    raise ValueError("missing edge endpoint incidence")
        for node_id, node in self.nodes.items():
            x, z = node["xz"]
            if not math.isfinite(x) or not math.isfinite(z) or len(set(node["mouths"])) != len(node["mouths"]):
                raise ValueError("invalid node")
            if any(self.edge(ref)["a" if ref > 0 else "b"] != node_id for ref in node["mouths"]):
                raise ValueError("invalid node incidence")
        for rule in self.turn_rules:
            if rule["status"] == "resolved":
                mouths = self.nodes[rule["via"]]["mouths"]
                if -rule["arrival"] not in mouths or rule["departure"] not in mouths:
                    raise ValueError("invalid signed restriction")

    def edge(self, ref: int | str) -> dict:
        """Resolve a stable ID or a signed one-based reference to its original-direction edge."""
        if isinstance(ref, str):
            i = self._by_id[ref] if self._store is None else self._store.edge_ref(ref)
        else:
            i = abs(ref)
        if not 1 <= i <= len(self.edges):
            raise IndexError("Street edge reference is outside this pack")
        return self.edges[i - 1]

    def profile(self, ref: int | str) -> dict:
        """Return the shared profile referenced by an edge."""
        return self.profiles[self.edge(ref)["profile"]]

    def alignment(self, ref: int | str) -> Alignment:
        """Reconstruct the original-direction curve and stations from packed knots."""
        edge = self.edge(ref)
        return Alignment([self.nodes[edge["a"]]["xz"], *edge["knots"], self.nodes[edge["b"]]["xz"]])

    def query(self, bounds, level: int = 0) -> tuple[int, ...]:
        """Return sorted positive refs whose conservative alignment boxes overlap bounds.

        Use alignment(ref).spans(bounds) for exact positive-length curve intervals.
        """
        _rectangle(bounds)
        if level < 0:
            raise ValueError("Street LOD must be nonnegative")
        width = LOD_WIDTHS[min(level, len(LOD_WIDTHS) - 1)]
        if self._store is not None:
            return self._store.query(bounds, width)
        x0, z0, x1, z1 = bounds
        a, b, c, d = self._extent
        if not _overlaps(bounds, self._extent):
            return ()
        candidates = set()
        for cell in _cells((max(a, x0), max(b, z0), min(c, x1), min(d, z1))):
            candidates.update(self._index.get(cell, ()))
        return tuple(i for i in sorted(candidates)
                     if self.profile(i)["width_m"] >= width and _overlaps(self.edge(i)["bbox"], bounds))

    def map_edges(self, bounds, level: int) -> Iterator[MapEdge]:
        """Yield original-direction render metadata for physical edges overlapping bounds."""
        _rectangle(bounds)
        if level < 0:
            raise ValueError("Street LOD must be nonnegative")
        country = level >= COUNTRY_LEVEL
        width = 0 if country else LOD_WIDTHS[min(level, len(LOD_WIDTHS) - 1)]
        if self._store is not None and self._store.version >= 3 and (country or width >= COARSE_WIDTH):
            yield from self._store.map_lines(bounds, width, country)
        elif self._store is not None:
            for row in self._store.map_records(bounds, width, lambda p: not country or _country_candidate(p)):
                yield _map_edge(*row)
        else:
            for ref in self.query(bounds, 0 if country else level):
                edge = self.edge(ref)
                profile = self.profiles[edge["profile"]]
                if not country or _country_candidate(profile):
                    yield _map_edge(ref, edge, profile, self.nodes[edge["a"]], self.nodes[edge["b"]])

    def cell(self, level: int, a: int, b: int, *, origin=(0, 0), cell: float = 200.0) -> tuple[int, ...]:
        """Query a terrain cell using its level-0 origin and base cell size."""
        side = cell * (1 << level)
        x, z = origin[0] * cell + a * side, origin[1] * cell + b * side
        return self.query((x, z, x + side, z + side), level)


def _profile(profile):
    from contravia.graph import _lanes, layer, road_width

    tags = profile["osm"]
    highway = tags["highway"]
    access = next((tags[k] for k in ("motorcar", "motor_vehicle", "vehicle", "access") if k in tags), None)
    width_tag = tags.get("width", "").removesuffix(" m").strip()
    try:
        measured = float(width_tag)
        if not math.isfinite(measured) or measured <= 0:
            measured = None
    except ValueError:
        measured = None

    def lanes(key):
        value = tags.get(key, "")
        return int(value) if value.isascii() and value.isdecimal() and len(value) < 6 and int(value) else None

    forward, backward = profile["forward"], profile["backward"]
    inference_tags = dict(tags, layer=str(_tagged_layer(tags)))
    if lanes("lanes") is None:
        inference_tags.pop("lanes", None)
    width = measured if measured is not None else road_width(
        highway, inference_tags, {highway: profile["class_width_m"]}
    )
    inferred = _lanes(highway, inference_tags, width, forward and backward)
    effective_layer = layer(inference_tags)
    return dict(
        profile, motor_access=access, general_access=access not in {
            "no", "private", "destination", "customers", "delivery", "permit", "agricultural", "forestry",
        }, width_m=width, width_source="osm" if measured is not None else "inferred",
        lanes_osm=lanes("lanes"), lanes_forward_osm=lanes("lanes:forward"),
        lanes_backward_osm=lanes("lanes:backward"),
        lanes_forward=(lanes("lanes:forward") or inferred) if forward else 0,
        lanes_backward=(lanes("lanes:backward") or inferred) if backward else 0,
        structure="bridge" if effective_layer > 0 else "tunnel" if effective_layer < 0 else "none",
        layer=effective_layer or _tagged_layer(tags),
    )


def _tagged_layer(tags):
    try:
        return int(tags.get("layer", "0"))
    except ValueError:
        return 0


def build(pbf: str | Path, path: str | Path) -> dict:
    """Write an atomic CTG sidecar from the complete PBF and return release statistics."""
    import hashlib
    import os
    from tempfile import NamedTemporaryFile

    from contravia.stream import sidewalk_profile
    from contravia.stream.probe import province_shapes
    from contravia.stream.road_network import RULES_VERSION, normalize
    from contravia.stream.street_section import lane_offsets, section
    from contravia.street_source import pack, read

    with open(pbf, "rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    roads, controls, restrictions = read(pbf, include_restricted=True)
    data = pack(roads, controls, restrictions, None, preserve_ways=True, merge_compatible=True)
    del roads, controls, restrictions
    data.update(format="CTG", version=VERSION, projection=PROJECTION, alignment=ALIGNMENT,
                stationing=STATIONING, index_cell=INDEX_CELL, source_sha256=digest,
                province_shapes={name: shape.wkb_hex for name, shape in province_shapes(pbf).items()})
    data["profiles"] = [_profile(profile) for profile in data["profiles"]]
    for profile in data["profiles"]:
        profile["lanes"] = lane_offsets(profile)
        bands, color = section(profile, sidewalks=False)
        profile.update(bands=[astuple(band) for band in bands], road_color=color)
    nodes, edges = data["nodes"], data["edges"]
    mouths = defaultdict(list)
    for i, edge in enumerate(edges, 1):
        a, b = edge["a"], edge["b"]
        points = [nodes[a]["xz"], *edge["knots"], nodes[b]["xz"]]
        edge["bbox"] = _bounds(points)
        for node, ref, line in ((a, i, points), (b, -i, points[::-1])):
            x, z = line[0]
            u, v = next((point for point in line[1:] if point != line[0]), line[0])
            mouths[node].append((math.atan2(v - z, u - x), ref))
    for node, outgoing in mouths.items():
        nodes[node]["mouths"] = [ref for _, ref in sorted(outgoing)]
    country = _country_refs(edges, data["profiles"], nodes)
    statistics = normalize(data, validate=True, include_fleet=True)
    walks = sidewalk_profile.resolve(edges, data["profiles"], nodes)
    data.update(road_rules=RULES_VERSION, normalization=statistics,
                sidewalks=(sidewalk_profile.VERSION, walks.hex()))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        def map_rows():
            for ref, edge in enumerate(edges, 1):
                profile = data["profiles"][edge["profile"]]
                if ref in country or profile["width_m"] >= COARSE_WIDTH:
                    yield _map_edge(ref, edge, profile, nodes[edge["a"]], nodes[edge["b"]])

        write(temporary, data, country, map_rows())
        temporary.chmod(0o644)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return {**statistics, "edges": len(edges), "nodes": len(nodes), "bytes": path.stat().st_size,
            "source_sha256": digest}
