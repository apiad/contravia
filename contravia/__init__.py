"""Contravía: the game.

The old game (`contravia play`, deleted by the streaming port's last slice) runs on manifoldx's Python
reference engine, because it was written against it and has not ported to the native one. `contravia
stream` selects the native engine itself (`contravia/stream/cli.py`). Remove this selection when the
port deletes the old path.
"""

import os

os.environ.setdefault("MANIFOLDX_CORE", "python")
