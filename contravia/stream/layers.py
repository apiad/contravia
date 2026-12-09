"""The layers of the port, and which ones a run draws.

The registered layers keep their key order as systems are added. The layers stay in the shipped game, so
a defect is attributed to the system that causes it and the cost of each system stays visible: `--layers
none` plays with the sky and the car alone, `--layers terrain,streets` draws those two, and the overlay
toggles each by its number while the game runs. A layer that is off is not built, not drawn and not
counted. Street visibility leaves the shared driving surface and GPS available. The buildings
layer controls both mapped volumes and their solid facade contacts.
"""

from __future__ import annotations

TERRAIN = "terrain"
COVER = "cover"
NATURE = "nature"
STREETS = "streets"
BUILDINGS = "buildings"
REGISTERED = (TERRAIN, COVER, NATURE, STREETS, BUILDINGS)  # the order the slices add to, which the overlay numbers from 1


class Layers:
    """The registered layers, their on/off state and the milliseconds each one costs."""

    def __init__(self, names=REGISTERED, spec: str = "all"):
        self.names = list(names)
        self.on = {name: True for name in self.names}
        self.cost = {name: 0.0 for name in self.names}
        self.only(spec)

    def only(self, spec: str) -> None:
        """Turn on the layers `spec` names: "all", "none", or a comma-separated list."""
        text = (spec or "all").strip().lower()
        if text == "all":
            wanted = set(self.names)
        elif text == "none":
            wanted = set()
        else:
            wanted = {part.strip() for part in text.split(",") if part.strip()}
            unknown = wanted - set(self.names)
            if unknown:
                raise ValueError(f"unknown layer(s) {', '.join(sorted(unknown))}; known: {', '.join(self.names)}")
        for name in self.names:
            self.on[name] = name in wanted

    def enabled(self, name: str) -> bool:
        """Whether the layer draws and counts."""
        return bool(self.on.get(name, False))

    def toggle(self, name: str) -> bool:
        """Flip one layer and return its new state."""
        if name not in self.on:
            raise KeyError(name)
        self.on[name] = not self.on[name]
        return self.on[name]

    def key(self, number: int) -> str | None:
        """The layer the overlay's number key toggles, or None past the registered ones."""
        return self.names[number - 1] if 1 <= number <= len(self.names) else None

    def state(self) -> list[dict]:
        """One row per layer for the overlay and engine.state."""
        return [{"name": name, "on": self.on[name], "ms": round(self.cost[name], 2)} for name in self.names]
