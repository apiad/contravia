"""Persist an admitted native frame in the player's existing album format."""

import os
from math import hypot
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from contravia import collect
from contravia.album import Album
from contravia.stream.building_mesh import tile_obstacles


def sight(eye, corners, obstacles):
    """Check the subject's near face against the rendered facades' vertical spans."""
    if not obstacles:
        return True
    walls, spans, _ = zip(*obstacles, strict=True)
    walls, spans = np.asarray(walls), np.asarray(spans)
    start = np.asarray(eye)[[0, 2]]
    faces = corners[np.array([[0, 2], [2, 6], [6, 4], [4, 0]])]
    near = min(faces, key=lambda face: np.linalg.norm(face[:, [0, 2]].mean(axis=0) - start))
    a, b = walls[:, 0], walls[:, 1]
    edge = b - a
    offset = a - start

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    clear = 0
    for u in (0.25, 0.5, 0.75):
        for v in (0.2, 0.5, 0.8):
            end = near[0] * (1 - u) + near[1] * u
            end[1] += v * (corners[1, 1] - corners[0, 1])
            ray = end[[0, 2]] - start
            den = cross(ray, edge)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = cross(offset, edge) / den
                along = cross(offset, ray) / den
                y = eye[1] + t * (end[1] - eye[1])
            # Allow the subject's facade at the ray endpoint.
            blocked = ((den != 0) & (t > 0) & (t < 1 - 1 / max(np.linalg.norm(ray), 1))
                       & (along >= 0) & (along <= 1) & (y >= spans[:, 0]) & (y <= spans[:, 1]))
            clear += not blocked.any()
    return clear >= 5


def opportunity(places, album, terrain, car, aspect, selected=None, *, buildings=True):
    """Find a landmark with a usable composition from the same eye the native camera uses."""
    if abs(car.speed) > 3.0:
        return None
    eye = (car.x, car.y + collect.EYE_HEIGHT, car.z)
    nearby = sorted(places.near(car.x, car.z, collect.REACH_MAX),
                    key=lambda p: (p.id != selected, p.id not in collect.MODELLED.values(),
                                   hypot(p.x - car.x, p.z - car.z)))
    for place in nearby:
        if not collect.in_reach(place, car.x, car.z) or album.has(place.id):
            continue
        ground = place.base if place.base is not None else float(terrain.height(place.x, place.z))
        corners = collect.corners(place, ground)
        target = (place.x, ground + place.h / 2, place.z)
        zoom = collect.start_zoom(eye, target, corners, aspect)
        if collect.framing(eye, target, corners, zoom, aspect).verdict != "good":
            continue
        if buildings:
            plan = np.vstack((corners[:, (0, 2)], (car.x, car.z)))
            bounds = (*plan.min(axis=0), *plan.max(axis=0))
            if not sight(eye, corners, tile_obstacles(terrain.folder, terrain, bounds)):
                continue
        return place, target, collect.fov_for(zoom), corners
    return None


def save(provinces, place_id, game_time, image):
    """Publish the PNG first, then make the collection entry visible to readers."""
    width, height, bgra, pixels = image
    mode = "BGRA" if bgra else "RGBA"
    photo = Image.frombytes("RGBA", (width, height), pixels, "raw", mode).convert("RGB")
    album = Album.load(provinces)
    target = album.photo_path(place_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".png", delete=False) as stream:
        temporary = stream.name
        try:
            photo.save(stream, format="PNG")
            stream.close()
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    album.add(place_id, game_time, "")
    return album
