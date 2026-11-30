"""Contravía: the game.

The game runs on manifoldx's Python reference engine. The Rust core is manifoldx's own migration,
still under its gates, and the game has not ported to it; selecting the reference here keeps an
installed native wheel from changing the engine under the game. Remove this when the game migrates.
"""

import os

os.environ.setdefault("MANIFOLDX_CORE", "python")
