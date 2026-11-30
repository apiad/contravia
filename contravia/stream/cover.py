"""What the streaming ground is made of: the two classes a .ctr cell carries, their tones and their material.

Slice 1 gave every vertex the flat tone of one WorldCover class. The pack now stores, beside the class,
the second class of the cell and its share (`contravia.stream.pack.cover_levels`), so a boundary between
woods and a field is a mix of the two tones and not a step. The tones and the height tints come from
`rules.cover`, the same palette the map paints its summaries with; the slope shading is `rules.cover.shade`,
which the old map applies from level 3 up.

Two things are only worth paying for near the ground, where a level-0 or level-1 node is on screen: the
game's own grass tone (`rules.ground.grass`, its two noises per vertex) mixed under the green classes, and
the mottling material's surface id (`manifoldx.resources.DETAIL_GROUND`), which draws grass, soil and tufts
up close and fades to the flat tone with distance.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from contravia.cover import CLASSES
from contravia.rules import cover as rules
from contravia.rules.ground import DETAIL_GROUND, grass

IDX = np.full(256, -1, np.int8)  # WorldCover code -> its index in CLASSES, -1 for no data
IDX[np.asarray(CLASSES, np.int64)] = np.arange(len(CLASSES))
GREEN = {10, 20, 30, 40, 90, 95, 100}  # the classes the ground's grass tone and mottling belong to
_FLAT = {50, 60, 70, 80}  # built, bare, snow and water: a flat tone, no tufts


def shares(codes, minors) -> np.ndarray:
    """(..., len(CLASSES)) shares from the class of each cell and its minority byte."""
    codes, minors = np.asarray(codes, np.uint8), np.asarray(minors, np.uint8)
    out = np.zeros(codes.shape + (len(CLASSES),), np.float32)
    first = IDX[codes]
    known = first >= 0
    np.put_along_axis(out, np.maximum(first, 0)[..., None], 1.0, axis=-1)
    second = (minors >> 4).astype(np.int16) - 1
    w2 = (minors & 15).astype(np.float32) / 15.0
    has = (second >= 0) & (second < len(CLASSES)) & known & (w2 > 0)
    np.put_along_axis(out, np.clip(second, 0, len(CLASSES) - 1)[..., None],
                      np.where(has, w2, 0.0)[..., None], axis=-1)
    np.put_along_axis(out, np.maximum(first, 0)[..., None],
                      np.where(known, 1.0 - np.where(has, w2, 0.0), 0.0)[..., None], axis=-1)
    out[~known] = 0.0
    return out


def blend_table(when: datetime | None = None) -> np.ndarray:
    """(256, 256, 3) float32: the tone of a cell, indexed by its class and its minority byte."""
    codes = np.arange(256, dtype=np.uint8)
    minor = np.arange(256, dtype=np.uint8)
    c, m = np.meshgrid(codes, minor, indexing="ij")
    return np.asarray(rules.colours(shares(c, m), when or datetime.now()), np.float32)


def surfaces(codes) -> np.ndarray:
    """The surface id each vertex asks of the material: the game's mottled ground on the green classes, flat
    elsewhere, so no tuft grows on a beach or a roof."""
    codes = np.asarray(codes, np.uint8)
    return np.where(np.isin(codes, list(_FLAT)), 0, DETAIL_GROUND).astype(np.int32)


def green_share(codes, minors) -> np.ndarray:
    """The share of each cell that is one of the classes the game's grass tone belongs to."""
    codes, minors = np.asarray(codes, np.uint8), np.asarray(minors, np.uint8)
    first = np.isin(codes, list(GREEN)).astype(np.float32)
    second = (minors >> 4).astype(np.int16) - 1
    w2 = (minors & 15).astype(np.float32) / 15.0
    valid = (second >= 0) & (second < len(CLASSES))
    c2 = np.where(valid, np.asarray(CLASSES, np.uint8)[np.clip(second, 0, len(CLASSES) - 1)], 0)
    mixed = np.where(valid, np.isin(c2, list(GREEN)).astype(np.float32) * w2, 0.0)
    return np.clip(first * (1.0 - w2) + mixed, 0.0, 1.0)


def close_tone(colour, codes, minors, x, z, slope) -> np.ndarray:
    """colour mixed with the game's grass tone under the green share of its cell, for a node near the camera."""
    g = green_share(codes, minors)[:, None]
    return np.asarray(colour, float) * (1.0 - g) + grass(x, z, slope) * g
