"""The layer switch keeps a set of systems on, off, and names each one for the overlay."""

import pytest

from contravia.stream.layers import REGISTERED, TERRAIN, Layers


def test_all_and_none():
    layers = Layers(REGISTERED, "all")
    assert layers.enabled(TERRAIN) and layers.state()[0]["on"]
    layers.only("none")
    assert not layers.enabled(TERRAIN)


def test_a_list_turns_on_only_what_it_names():
    layers = Layers(("terrain", "streets"), "streets")
    assert not layers.enabled("terrain") and layers.enabled("streets")
    with pytest.raises(ValueError, match="unknown layer"):
        layers.only("terrain,roofs")


def test_toggle_and_number_keys():
    layers = Layers(("terrain", "streets"))
    assert layers.key(1) == "terrain" and layers.key(3) is None
    assert layers.toggle("terrain") is False
    assert layers.state()[0]["on"] is False
    assert layers.toggle("terrain") is True


def test_every_slice_registers_in_order():
    assert REGISTERED[0] == TERRAIN
    assert len(set(REGISTERED)) == len(REGISTERED)
