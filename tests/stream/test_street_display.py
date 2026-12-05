import numpy as np

from contravia.stream.street_display import road_name


def test_crossing_uses_the_car_heading_even_when_the_cross_street_is_closer():
    roads = [
        ("Neptuno", 8, np.array([[-10, 0], [10, 0]])),
        ("Galiano", 8, np.array([[0, -10], [0, 10]])),
    ]
    assert road_name(roads, (0, 2), (1, 0)) == "Neptuno"
    assert road_name(roads, (2, 0), (0, -1)) == "Galiano"


def test_unnamed_road_and_off_road_clear_the_name():
    roads = [
        ("Neptuno", 8, np.array([[-10, 0], [10, 0]])),
        ("", 8, np.array([[0, -10], [0, 10]])),
    ]
    assert road_name(roads, (0, 0), (0, 1)) == ""
    assert road_name(roads, (30, 30), (0, 1)) == ""
