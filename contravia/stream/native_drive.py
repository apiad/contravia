"""Configure the native player vehicle from the game's model and handling."""

from dataclasses import asdict, replace
from math import asin, atan2

import numpy as np
from manifoldx import Transform, _core_native
from manifoldx.vehicles.assists import ASSISTS
from manifoldx.vehicles.body import matrices

from contravia.car import G, CarState


class NativeDrive:
    """The free-drive car's native Runtime and the state consumed by the HUD and camera."""

    def __init__(self, spec, state, ground, *, desktop=False):
        self.spec = spec
        self.substeps = 0
        self._contact_version = ground.snapshot.version
        sim = _core_native._VehicleSim(asdict(spec))
        sim.set_contact_snapshot(ground.snapshot.native, 1.0)
        sim.place(state.x, state.y, state.z, -state.yaw)
        world = _core_native._NativeWorld(1)
        columns = {}
        for name, row in (("position", (0, 0, 0)), ("rotation", (0, 0, 0, 1)),
                          ("velocity", (0, 0, 0)), ("angular", (0, 0, 0))):
            world.register_component(name, "f32", len(row))
            columns[name] = np.asarray([row], dtype=np.float32)
        handles = world.spawn(1, columns)["handles"]
        self.runtime = _core_native.NativeVehicleRuntime(world, np.frombuffer(handles, "<u8").reshape(1, 2), sim)
        if not desktop:
            self.runtime.begin_frame_steps(6)
        self._steered = [i for i, wheel in enumerate(spec.wheels) if wheel.steered]
        self._rest = [spec.mass * G / len(spec.wheels) / max(wheel.spring, 1.0) for wheel in spec.wheels]
        self._read_placement()

    def desktop_bindings(self, engine, model, handles, contact, feedback, radius, *, recenter=None):
        """Declare the game's solid model, wheels and streamed contact to the desktop owner."""
        def target(handle):
            return engine.world._handles(handle._entities)

        anchor = engine.spawn(Transform())
        wheels = iter(range(len(self.spec.wheels)))
        unit = (1.0, 1.0, 1.0)
        origin = (0.0, 0.0, 0.0)
        parts = []
        for part in model.parts:
            wheel = (next(wheels), tuple(part.pivot)) if part.kind == "wheel" else None
            parts.extend((target(handle), origin, wheel, unit) for handle in handles[part.name])
        return {
            "vehicle": (self.runtime, target(anchor), ([], [], [], [], []), unit, 6),
            "vehicle_parts": parts,
            "vehicle_contact": (contact.feed, radius, 1.0),
            "feedback": feedback,
            "recenter": recenter,
        }

    def _read_placement(self):
        snapshot = self.runtime.snapshot()
        self._read(snapshot, (snapshot["position"], snapshot["rotation"]))

    def set_ground(self, ground):
        snapshot = ground.snapshot
        if snapshot.version != self._contact_version:
            self.runtime.frame_ground(snapshot.native, 1.0)
            self._contact_version = snapshot.version

    def place(self, x, z, yaw, y):
        self.runtime.frame_place((x, y, z), -yaw)
        self.substeps = 0
        self._read_placement()
        return self.state

    def step(self, controls, dt, walls):
        self.substeps, snapshot, drawn = self.runtime.advance_frame(
            (controls.steer, controls.throttle, controls.brake, float(controls.handbrake)), dt,
        )
        self._read(snapshot, drawn)
        return self.state

    def _read(self, snapshot, drawn):
        self._data = snapshot
        self._drawn = drawn
        x, _, z = snapshot["position"]
        axes = matrices(np.asarray([snapshot["rotation"]]))[0]
        ahead, right = axes[:, 0], axes[:, 2]
        velocity = np.asarray(snapshot["velocity"])
        telemetry = dict(snapshot, substeps=self.substeps, bodies=1)
        telemetry["lit"] = dict(zip(ASSISTS, snapshot["lit"], strict=True))
        self.state = CarState(
            x, z, atan2(ahead[2], ahead[0]), float(velocity @ ahead),
            float(np.mean(snapshot["ground_y"])), asin(float(np.clip(ahead[1], -1, 1))),
            -asin(float(np.clip(right[1], -1, 1))), float(velocity @ right),
            snapshot["gear"], snapshot["rpm"], telemetry,
        )

    @property
    def velocity(self):
        return self._data["velocity"]

    def seen(self):
        (x, _, z), rotation = self._drawn
        ahead = matrices(np.asarray([rotation]))[0][:, 0]
        return replace(self.state, x=x, z=z, yaw=atan2(ahead[2], ahead[0]))

    def pose(self):
        position, rotation = self._drawn
        axes = matrices(np.asarray([rotation]))[0]
        position = np.asarray(position) + axes @ self.spec.model_origin
        sample = self._data
        return dict(at=tuple(position), rotation=rotation, wheel_turn=float(np.mean(sample["wheel_turn"])),
                    steer=-float(np.mean([sample["steer_angle"][i] for i in self._steered])),
                    travel=[height - rest for height, rest in zip(sample["compression"], self._rest, strict=True)])

    def close(self):
        self.runtime.close()
