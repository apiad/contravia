"""Street catalog pilot. From the repository root:

    python -m bench.street_graph_pilot pack cuba-latest.osm.pbf roads.json.gz
    python -m bench.street_graph_pilot draw roads.json.gz streets.svg

The source contract uses Contravía world coordinates (x east, z south), metres.
"""

import argparse
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np

from contravia.graph import road_width
from contravia.street_alignment import cubics
from contravia.street_source import clipped, knots, load, movement_rules, pack, read, save

__all__ = ["clipped", "cubics", "knots", "load", "movement_rules", "pack", "read", "save"]

# Urban study window (west, south, east, north), including the northern approaches.
GERONA = (-82.839, 21.853, -82.773, 21.914)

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
