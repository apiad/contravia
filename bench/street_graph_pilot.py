"""Street catalog pilot. From the repository root:

    python -m bench.street_graph_pilot pack cuba-latest.osm.pbf roads.json.gz
    python -m bench.street_graph_pilot draw roads.json.gz streets.svg

The source contract uses Contravía world coordinates (x east, z south), metres.
"""

import argparse
import gzip
import itertools
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import numpy as np

from contravia.geo import to_local
from contravia.graph import _directions, road_width
from contravia.prepare import WIDTHS

# Urban study window (west, south, east, north), including the northern approaches.
GERONA = (-82.839, 21.853, -82.773, 21.914)
ROAD_FIELDS = {
    "highway",
    "name",
    "ref",
    "junction",
    "bridge",
    "tunnel",
    "layer",
    "surface",
    "width",
    "maxspeed",
    "access",
    "vehicle",
    "motor_vehicle",
    "motorcar",
    "oneway",
    "lanes",
    "sidewalk",
    "service",
    "divider",
    "median",
    "shoulder",
    "lit",
}
ROAD_PREFIXES = (
    "lanes:",
    "turn:lanes",
    "change:lanes",
    "oneway:",
    "width:",
    "maxspeed:",
    "access:",
    "motorcar:",
    "motor_vehicle:",
    "vehicle:",
    "sidewalk:",
    "cycleway:",
    "parking:",
    "shoulder:",
    "destination:",
    "overtaking",
    "placement",
)
NODE_FIELDS = {
    "highway",
    "barrier",
    "railway",
    "crossing",
    "direction",
    "traffic_signals",
    "traffic_signals:direction",
    "stop",
    "motor_vehicle",
    "motorcar",
    "access",
    "vehicle",
    "ford",
    "junction",
    "traffic_calming",
}
CREDIT = "© OpenStreetMap contributors · ODbL 1.0 · https://www.openstreetmap.org/copyright"


def clipped(a, b, bounds):
    """Clip an OSM segment; a new port belongs only to that segment."""
    lo, hi = 0.0, 1.0
    for i in range(2):
        x, dx = a[i + 1], b[i + 1] - a[i + 1]
        low, high = bounds[i], bounds[i + 2]
        if dx == 0:
            if not low <= x <= high:
                return None
            continue
        t0, t1 = sorted(((low - x) / dx, (high - x) / dx))
        lo, hi = max(lo, t0), min(hi, t1)
    if lo >= hi:
        return None

    def endpoint(t):
        if t == 0:
            return a
        if t == 1:
            return b
        lon = a[1] + t * (b[1] - a[1])
        lat = a[2] + t * (b[2] - a[2])
        key = ":".join(sorted((a[0], b[0])))
        return (f"p:{key}:{lon:.7f}:{lat:.7f}", lon, lat)

    return endpoint(lo), endpoint(hi)


def read(pbf, bounds):
    import osmium

    roads, controls, restrictions = [], {}, []
    west, south, east, north = bounds

    class Reader(osmium.SimpleHandler):
        def node(self, node):
            if not node.tags or not (
                west <= node.location.lon <= east and south <= node.location.lat <= north
            ):
                return
            fields = {k: v for k, v in node.tags if k in NODE_FIELDS}
            if fields:
                controls[str(node.id)] = fields

        def way(self, way):
            tags = way.tags
            if tags.get("highway") not in WIDTHS or tags.get("area") == "yes":
                return
            access = next(
                (tags[k] for k in ("motorcar", "motor_vehicle", "vehicle", "access") if k in tags), None
            )
            if access in ("no", "private"):
                return
            previous, chain, profile = None, [], None
            for node in way.nodes:
                current = (str(node.ref), node.lon, node.lat) if node.location.valid() else None
                pair = None
                if (
                    current
                    and previous
                    and current[0] != previous[0]
                    and (
                        min(previous[1], current[1]) <= east
                        and max(previous[1], current[1]) >= west
                        and min(previous[2], current[2]) <= north
                        and max(previous[2], current[2]) >= south
                    )
                ):
                    pair = clipped(previous, current, bounds)
                if pair:
                    if chain and chain[-1][0] != pair[0][0]:
                        roads.append((way.id, profile, chain))
                        chain = []
                    if not chain:
                        profile = {k: v for k, v in tags if k in ROAD_FIELDS or k.startswith(ROAD_PREFIXES)}
                        chain = [pair[0]]
                    chain.append(pair[1])
                elif chain and (current is None or previous is None or current[0] != previous[0]):
                    roads.append((way.id, profile, chain))
                    chain = []
                previous = current
            if chain:
                roads.append((way.id, profile, chain))

        def relation(self, rel):
            if rel.tags.get("type") == "restriction" or rel.tags.get("type", "").startswith("restriction:"):
                restrictions.append(
                    {
                        "id": rel.id,
                        "tags": dict(rel.tags),
                        "members": [[m.role, m.type, m.ref] for m in rel.members],
                    }
                )

    Reader().apply_file(str(pbf), locations=True)
    ids = {w for w, _, _ in roads}
    relevant = [r for r in restrictions if any(t == "w" and n in ids for _, t, n in r["members"])]
    return roads, controls, relevant


def movement_rules(edges, profiles, restrictions):
    """Signed one-based edge references. Preserve unsupported relations for review."""
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for i, edge in enumerate(edges, 1):
        a, b = edge["a"], edge["b"]
        first, last = edge["osm_ways"][0], edge["osm_ways"][-1]
        profile = profiles[edge["profile"]]
        if profile["forward"]:
            outgoing[a, first].append(i)
            incoming[b, last].append(i)
        if profile["backward"]:
            outgoing[b, last].append(-i)
            incoming[a, first].append(-i)
    rules = []
    for rel in restrictions:
        tags, members = rel["tags"], rel["members"]
        rule = {"source": rel, "status": "unresolved"}
        frm = [n for role, ty, n in members if (role, ty) == ("from", "w")]
        to = [n for role, ty, n in members if (role, ty) == ("to", "w")]
        via = [str(n) for role, ty, n in members if (role, ty) == ("via", "n")]
        kind = tags.get("restriction", "")
        if (
            len(members) == 3
            and len(frm) == len(to) == len(via) == 1
            and set(tags) <= {"type", "restriction", "source", "note"}
            and tags.get("type") == "restriction"
            and kind.startswith(("no_", "only_"))
        ):
            pairs = [(i, o) for i in incoming[via[0], frm[0]] for o in outgoing[via[0], to[0]]]
            if frm == to and kind in ("no_u_turn", "only_u_turn"):
                pairs = [(i, o) for i, o in pairs if i == -o]
            if len(pairs) == 1:
                rule.update(
                    status="resolved",
                    via=via[0],
                    arrival=pairs[0][0],
                    departure=pairs[0][1],
                    effect="forbid" if kind.startswith("no_") else "only",
                )
        rules.append(rule)
    return rules


def pack(roads, controls, restrictions, bounds):
    segments, profiles, profile_ids = [], [], {}
    positions, incident = {}, defaultdict(list)
    for way, tags, chain in sorted(roads, key=lambda row: (row[0], row[2][0][0])):
        key = tuple(sorted(tags.items()))
        if key not in profile_ids:
            profile_ids[key] = len(profiles)
            directions = _directions(tags["highway"], tags)
            profiles.append(
                {
                    "osm": tags,
                    "forward": directions[0],
                    "backward": directions[1],
                    "class_width_m": WIDTHS[tags["highway"]],
                }
            )
        profile = profile_ids[key]
        for n, lon, lat in chain:
            positions[n] = (lat, lon)
        for a, b in itertools.pairwise(chain):
            if a[0] == b[0]:
                continue
            idx = len(segments)
            segments.append((a[0], b[0], way, profile))
            incident[a[0]].append(idx)
            incident[b[0]].append(idx)

    via = {str(n) for r in restrictions for role, ty, n in r["members"] if role == "via" and ty == "n"}
    restricted = {n for r in restrictions for _, ty, n in r["members"] if ty == "w"}
    anchors = set()
    for n, touching in incident.items():
        if len(touching) != 2 or n in via or n in controls or n.startswith("p:"):
            anchors.add(n)
            continue
        a, b = (segments[i] for i in touching)
        if (
            a[3] != b[3]
            or (a[0] == n) == (b[0] == n)
            or (a[2] != b[2] and restricted.intersection((a[2], b[2])))
        ):
            anchors.add(n)

    ids = list(positions)
    if not ids:
        raise ValueError("No drivable streets intersect the study window")
    lat, lon = np.array([positions[n] for n in ids]).T
    world = dict(zip(ids, to_local(lat, lon).round(2).tolist()))
    nodes, edges, visited = {}, [], set()

    def walk(start):
        i = start
        a, _, _, profile = segments[i]
        shape, ways = [], []
        while i not in visited:
            visited.add(i)
            _, b, way, _ = segments[i]
            if not ways or ways[-1] != way:
                ways.append(way)
            if b in anchors or b == a:
                break
            shape.append(world[b])
            i = next(j for j in incident[b] if segments[j][0] == b)
        for n in (a, b):
            nodes[n] = {"xz": world[n]}
            if n in controls:
                nodes[n]["osm"] = controls[n]
            if n.startswith("p:"):
                nodes[n]["port"] = True
        edges.append({"a": a, "b": b, "knots": shape, "profile": profile, "osm_ways": ways})

    for i, (a, _, _, _) in enumerate(segments):
        if a in anchors and i not in visited:
            walk(i)
    for i in range(len(segments)):
        if i not in visited:  # an isolated ring without an access
            walk(i)
    assert len(visited) == len(segments)
    return {
        "version": 1,
        "projection": "contravia.geo.to_local",
        "units": "metres",
        "alignment": "centripetal-catmull-rom-1m-v1",
        "bounds_wsen": bounds,
        "credit": CREDIT,
        "nodes": nodes,
        "edges": edges,
        "profiles": profiles,
        "turn_rules": movement_rules(edges, profiles, restrictions),
    }


def knots(graph, edge):
    return np.array([graph["nodes"][edge["a"]]["xz"], *edge["knots"], graph["nodes"][edge["b"]]["xz"]])


def cubics(p):
    """Runtime reconstruction. Keep each Bézier inside a 1 m capsule around its chord."""
    p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
    if len(p) < 2:
        return []
    delta = np.diff(p, axis=0)
    dt = np.sqrt(np.linalg.norm(delta, axis=1))
    v = delta / dt[:, None]
    m = np.vstack(
        [v[0], (v[:-1] * dt[1:, None] + v[1:] * dt[:-1, None]) / (dt[:-1] + dt[1:])[:, None], v[-1]]
    )
    if len(p) > 3 and np.array_equal(p[0], p[-1]):
        m[0] = m[-1] = (v[-1] * dt[0] + v[0] * dt[-1]) / (dt[0] + dt[-1])
    scale = np.ones(len(p))
    for j, chord in enumerate(delta):
        # Distance to a convex segment grows at most linearly on a ray from its endpoint.
        for k, sign, vec in ((j, 1, chord), (j + 1, -1, -chord)):
            h = sign * m[k] * dt[j] / 3
            t = np.clip(np.dot(h, vec) / np.dot(vec, vec), 0, 1)
            dist = np.linalg.norm(h - t * vec)
            if dist > 1:
                scale[k] = min(scale[k], 1 / dist)
    if np.array_equal(p[0], p[-1]):
        scale[0] = scale[-1] = min(scale[0], scale[-1])
    handles = m * scale[:, None] / 3
    return np.stack(
        (p[:-1], p[:-1] + dt[:, None] * handles[:-1], p[1:] - dt[:, None] * handles[1:], p[1:]), axis=1
    )


def save(graph, path):
    with open(path, "wb") as out, gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as stream:
        stream.write(json.dumps(graph, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode())


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def draw(g, output):
    nodes, edges, profiles = g["nodes"], g["edges"], g["profiles"]
    curves = [cubics(knots(g, e)) for e in edges]
    positions = np.array([n["xz"] for n in nodes.values()])
    degree = Counter(n for e in edges for n in (e["a"], e["b"]))
    rules = [r for r in g["turn_rules"] if r["status"] == "resolved"]
    high = max(degree, key=degree.get)
    paper, ink, muted = "#f6f3eb", "#183a36", "#4b655f"
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="1110" viewBox="0 0 1440 1110">',
        "<title>Nueva Gerona · grafo vial procedural</title>",
        "<desc>Plano y detalles generados al leer el paquete de calles de Contravía.</desc>",
        f'<rect width="1440" height="1110" fill="{paper}"/><g font-family="DejaVu Sans,sans-serif">',
    ]

    def text(x, y, value, size=18, bold=False, col=ink):
        items.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>'
        )

    def panel(key, x, y, w, h, centre, span, labels):
        zoom = min(w / span[0], h / span[1])

        def pos(p):
            return ((p[0] - centre[0]) * zoom + x + w / 2, (p[1] - centre[1]) * zoom + y + h / 2)

        def fmt(p):
            a, b = pos(p)
            return f"{a:.2f},{b:.2f}"

        items.append(
            f'<defs><clipPath id="{key}"><rect x="{x}" y="{y}" width="{w}" height="{h}"/></clipPath></defs>'
        )
        items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#fffcf5" stroke="#b6c4b8"/>')
        items.append(
            f'<g clip-path="url(#{key})" fill="none" stroke-linecap="round" stroke-linejoin="round">'
        )
        for e, cs in zip(edges, curves):
            if not len(cs):
                continue
            bounds = cs.reshape(-1, 2)
            if np.any(bounds.max(axis=0) < centre - np.array([w, h]) / (2 * zoom)) or np.any(
                bounds.min(axis=0) > centre + np.array([w, h]) / (2 * zoom)
            ):
                continue
            tags = profiles[e["profile"]]["osm"]
            width = road_width(
                tags["highway"], tags, {tags["highway"]: profiles[e["profile"]]["class_width_m"]}
            )
            color = "#5c7168"
            if tags["highway"] in ("primary", "secondary", "trunk") or tags["highway"].endswith("_link"):
                color = "#ab592a"
            if tags.get("bridge", "no") != "no":
                color = "#165f9a"
            if tags.get("junction") == "roundabout":
                color = "#08745b"
            path = "M" + fmt(cs[0][0]) + " " + " ".join("C" + " ".join(fmt(v) for v in c[1:]) for c in cs)
            items.append(f'<path d="{path}" stroke="{color}" stroke-width="{max(0.83, width * zoom):.2f}"/>')
        for n, col, radius in labels:
            cx, cy = pos(nodes[n]["xz"])
            items.append(
                f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{radius}" fill="{col}" stroke="white" stroke-width="1.3"/>'
            )
        items.append("</g>")
        length = 1000 if key == "map" else 50
        items.append(
            f'<path d="M{x + 14} {y + h - 14}h{length * zoom:.2f}" stroke="{ink}" stroke-width="2"/>'
        )
        text(x + 14, y + h - 22, f"{length} m", 13)

    text(45, 42, "CONTRAVÍA   /   ATLAS DE CALLES", 16, True, "#08745b")
    text(42, 103, "Nueva Gerona", 56, True)
    text(
        45, 141, "Isla de la Juventud · Calles y accesos del recorte urbano reconstruidos desde el grafo", 22
    )
    low, top = positions.min(axis=0), positions.max(axis=0)
    marks = [(n, "#697c83", 3.3) for n, v in nodes.items() if v.get("port")]
    marks += [(r["via"], "#a43858", 5.5) for r in rules] + [(high, "#794399", 6)]
    panel("map", 45, 176, 837, 764, (low + top) / 2, (top - low) * 1.045, marks)
    text(917, 225, f"{len(nodes):,} nodos · {len(edges):,} tramos".replace(",", " "), 26, True)
    length = sum(np.linalg.norm(np.diff(knots(g, e), axis=0), axis=1).sum() for e in edges) / 1000
    text(917, 262, f"{length:.1f} km de ejes OSM".replace(".", ","), 20)
    text(917, 304, "Naranja · vías principales y enlaces", 17, False, "#924b2a")
    text(917, 330, "Azul · tramos etiquetados como puente", 17, False, "#165f9a")
    text(917, 356, "Verde · tramos de rotonda", 17, False, "#08745b")
    text(917, 382, "Gris · punto de continuidad fuera del recorte", 17, False, muted)
    text(917, 434, "Cruce con más brazos", 22, True)
    panel("hub", 917, 453, 470, 166, np.array(nodes[high]["xz"]), [270, 96], [(high, "#794399", 6)])
    text(917, 647, f"{degree[high]} bocas · nodo OSM {high}", 16, False, muted)
    if rules:
        n = rules[0]["via"]
        text(917, 702, "Giros restringidos por OSM", 22, True)
        panel(
            "turns",
            917,
            722,
            470,
            166,
            np.array(nodes[n]["xz"]),
            [320, 114],
            [(r["via"], "#a43858", 5) for r in rules],
        )
        text(917, 917, f"{len(rules)} restricciones resueltas en el plano general", 16, False, muted)
    text(45, 990, "Lectura del plano", 23, True)
    text(
        45,
        1023,
        "El color sigue la clase y la estructura de cada tramo. El ancho usa la regla del juego. Los puntos intermedios guían la curva.",
        18,
    )
    text(
        45,
        1053,
        "Los puntos magenta sitúan restricciones de giro. El violeta localiza el cruce ampliado. Arriba queda el norte de la cuadrícula.",
        17,
        False,
        muted,
    )
    text(
        45,
        1090,
        "Datos © OpenStreetMap contributors · ODbL 1.0 · openstreetmap.org/copyright",
        15,
        False,
        muted,
    )
    Path(output).write_text("".join(items) + "</g></svg>", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="operation", required=True)
    packer = steps.add_parser("pack")
    packer.add_argument("pbf")
    packer.add_argument("output")
    packer.add_argument(
        "--bounds", type=float, nargs=4, default=GERONA, metavar=("WEST", "SOUTH", "EAST", "NORTH")
    )
    preview = steps.add_parser("draw")
    preview.add_argument("pack")
    preview.add_argument("output")
    args = parser.parse_args()
    if args.operation == "pack":
        save(pack(*read(args.pbf, args.bounds), args.bounds), args.output)
    else:
        draw(load(args.pack), args.output)


if __name__ == "__main__":
    main()
