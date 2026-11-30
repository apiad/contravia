"""The three streaming scenes exist, and every one names the camera it is timed through."""

import json
from pathlib import Path

SCENES = Path("bench/stream.json")


def test_the_three_scenes_are_there():
    spec = json.loads(SCENES.read_text())
    assert {"map", "ground", "route"} <= set(spec)
    for name in ("map", "ground", "route"):
        scene = spec[name]
        assert scene["screen"] in ("map", "ground", "drive")
        assert scene["seconds"] > 0
        assert len(scene["at"]) == 2


def test_the_map_scene_flies_from_the_island_to_the_ground():
    scene = json.loads(SCENES.read_text())["map"]
    assert scene["from_m"] > scene["to_m"] > 0
    assert scene["from_m"] >= 300_000
    assert scene["to_m"] <= 5_000


def test_the_route_scene_has_a_heading_and_a_length():
    scene = json.loads(SCENES.read_text())["route"]
    assert scene["metres"] > 0
    assert -180 <= scene["heading"] <= 180
