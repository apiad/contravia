"""The Capitolio: its OSM footprint raised 22 m, then a drum, a stepped dome, a lantern and a spire to 92 m."""

from contravia.landmarks.shapes import Piece, circle, dome, prism, pyramid
from contravia.terrain import seat

NAME = "Capitolio"
OSM_ID = 12639209
FOOTPRINT_ID = f"relation/{OSM_ID}"
WALL_HEIGHT = 22
STONE, WHITE, GOLD = (0.86, 0.82, 0.70), (0.90, 0.90, 0.88), (0.75, 0.68, 0.40)


def place(city, mb) -> Piece | None:
    """Add the Capitolio on its footprint; None when the data has no such footprint."""
    ring = city.building(OSM_ID)
    if ring is None:
        return None
    add_model(mb, ring, seat(ring, city.terrain))
    return Piece(replaces={OSM_ID}, walls=[ring])


def add_model(mb, ring, b):
    """Build the model at the same footprint and footing in either renderer."""
    c = ring.mean(axis=0)
    prism(mb, ring, b, b + WALL_HEIGHT, STONE)
    prism(mb, circle(c, 18), b + 22, b + 26, STONE)
    prism(mb, circle(c, 15), b + 26, b + 44, STONE, roof=False)
    dome(mb, c, 15, b + 44, 16, WHITE)
    prism(mb, circle(c, 3, 12), b + 60, b + 76, WHITE)
    pyramid(mb, circle(c, 2, 8), b + 76, b + 92, GOLD)
