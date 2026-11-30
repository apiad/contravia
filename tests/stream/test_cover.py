"""The cover payload: two classes per cell, their shares, their tones and the material each vertex asks for."""

from datetime import date

import numpy as np

from contravia.cover import CLASSES
from contravia.rules.cover import palette
from contravia.rules.ground import DETAIL_GROUND, GROUND
from contravia.stream.cover import blend_table, green_share, shares, surfaces


def test_a_minority_byte_gives_the_share_of_its_class():
    w = shares(np.uint8(30), np.uint8(((CLASSES.index(50) + 1) << 4) | 8))
    assert np.isclose(w[CLASSES.index(30)], 1 - 8 / 15)
    assert np.isclose(w[CLASSES.index(50)], 8 / 15)
    assert np.isclose(w.sum(), 1.0)


def test_a_cell_with_one_class_is_all_that_class():
    w = shares(np.uint8(30), np.uint8(0))
    assert w[CLASSES.index(30)] == 1.0
    assert np.isclose(w.sum(), 1.0)


def test_no_data_falls_back_to_the_ground_tone():
    table = blend_table()
    assert np.allclose(table[0, 0], np.float32(GROUND))
    assert np.allclose(table[30, 0], np.float32(palette(date(2026, 11, 30))[CLASSES.index(30)]), atol=1e-6)


def test_a_mixed_cell_reads_between_its_two_tones():
    table = blend_table()
    grass = table[30, 0]
    built = table[50, 0]
    middle = table[30, np.uint8(((CLASSES.index(50) + 1) << 4) | 8)]
    assert not np.allclose(middle, grass) and not np.allclose(middle, built)
    assert np.all(middle > np.minimum(grass, built) - 1e-6)
    assert np.all(middle < np.maximum(grass, built) + 1e-6)


def test_green_classes_ask_for_the_mottled_ground_and_bare_ones_do_not():
    assert surfaces(np.uint8(30)) == DETAIL_GROUND
    assert surfaces(np.uint8(10)) == DETAIL_GROUND
    assert surfaces(np.uint8(60)) == 0  # sand
    assert surfaces(np.uint8(50)) == 0  # built-up


def test_the_green_share_adds_the_second_class():
    assert green_share(np.uint8(30), np.uint8(0)) == 1.0
    assert green_share(np.uint8(60), np.uint8(0)) == 0.0
    w = green_share(np.uint8(60), np.uint8(((CLASSES.index(30) + 1) << 4) | 8))
    assert np.isclose(w, 8 / 15)
