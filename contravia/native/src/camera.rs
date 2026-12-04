//! Camera arithmetic for the native free-drive policy.
use std::f64::consts::{PI, TAU};

use manifoldx_sdk::{FrameInput, FrameOutput};

const PITCH: f64 = 55.0 * PI / 180.0;
const HALF_FOV: f64 = PI / 6.0;
const MIN_HEIGHT: f64 = 150.0;
const MAX_HEIGHT: f64 = 1_200_000.0;
const TURN_DISTANCE: f64 = 80.0;

#[derive(Clone, Copy)]
pub(super) struct Pose {
    eye: [f64; 3],
    target: [f64; 3],
}

impl Pose {
    fn parts(self) -> (f64, f64, f64) {
        let [dx, dy, dz] = std::array::from_fn(|i| self.target[i] - self.eye[i]);
        let distance = dx.hypot(dy).hypot(dz).max(1e-6);
        (
            distance,
            (-dy / distance).clamp(-1.0, 1.0).asin(),
            dz.atan2(dx),
        )
    }

    pub(super) fn write(self, output: &mut FrameOutput, origin: [f64; 2], stretch: f64, far: f64) {
        let [ox, oz] = origin;
        let local = |[x, y, z]: [f64; 3]| [(x - ox) as f32, y as f32, (z - oz) as f32];
        output.set_camera = 1;
        output.eye = local(self.eye);
        output.target = local(self.target);
        output.up = [0.0, 1.0, 0.0];
        output.fov = 60.0;
        output.near = 0.1;
        output.far = far as f32;
        output.vertical_scale = stretch as f32;
    }
}

#[derive(Clone, Copy)]
pub(super) struct MapCamera {
    pub centre: [f64; 2],
    pub height: f64,
    pub yaw: f64,
}

impl MapCamera {
    pub(super) fn new(centre: [f64; 2]) -> Self {
        Self {
            centre,
            height: 200.0,
            yaw: 0.0,
        }
    }

    fn axes(self) -> ([f64; 2], [f64; 2]) {
        let (sin, cos) = self.yaw.sin_cos();
        ([-sin, -cos], [cos, -sin])
    }

    pub(super) fn pose(self) -> Pose {
        let ([fx, fz], _) = self.axes();
        let [x, z] = self.centre;
        let back = self.height / PITCH.tan();
        Pose {
            eye: [x - fx * back, self.height, z - fz * back],
            target: [x, 0.0, z],
        }
    }

    fn ground_at(self, [px, py]: [f64; 2], [width, height]: [u32; 2]) -> Option<[f64; 2]> {
        let width = f64::from(width.max(1));
        let height = f64::from(height.max(1));
        let screen_x = (2.0 * px / width - 1.0) * HALF_FOV.tan() * width / height;
        let screen_y = (1.0 - 2.0 * py / height) * HALF_FOV.tan();
        let (forward, right) = self.axes();
        let (sin, cos) = PITCH.sin_cos();
        let ray_y = -sin + cos * screen_y;
        if ray_y >= -1e-6 {
            return None;
        }
        let k = -self.height / ray_y;
        let eye = self.pose().eye;
        Some(std::array::from_fn(|i| {
            let axis = 2 * i;
            eye[axis] + k * (forward[i] * (cos + sin * screen_y) + right[i] * screen_x)
        }))
    }

    pub(super) fn update(
        &mut self,
        input: &FrameInput,
        pan_key: bool,
        movement: [f64; 2],
        turn: f64,
    ) {
        let [_, wheel] = input.wheel;
        if wheel != 0.0 {
            let height = (self.height * (0.0018 * wheel).exp()).clamp(MIN_HEIGHT, MAX_HEIGHT);
            if let Some(point) = self.ground_at(input.pointer, input.size) {
                let zoom = height / self.height;
                self.centre =
                    std::array::from_fn(|i| point[i] + (self.centre[i] - point[i]) * zoom);
            }
            self.height = height;
        }
        let (forward, right) = self.axes();
        if pan_key {
            let [dx, dy] = input.pointer_delta;
            let metres =
                2.0 * self.height / PITCH.sin() * HALF_FOV.tan() / f64::from(input.size[1].max(1));
            for i in 0..2 {
                self.centre[i] += metres * (right[i] * dx - forward[i] * dy / PITCH.sin());
            }
        }
        let [side, along] = movement;
        let length = side.hypot(along);
        let dt = input.dt.clamp(0.0, 0.05);
        if length > 0.0 {
            for i in 0..2 {
                self.centre[i] +=
                    self.height * 1.2 * dt / length * (right[i] * side + forward[i] * along);
            }
        }
        self.yaw += turn * 0.6 * dt;
    }

    pub(super) fn far(self) -> f64 {
        (self.height / PITCH.sin() * 8.0).max(50_000.0)
    }

    pub(super) fn stretch(self) -> f64 {
        1.0 + 19.0 * ((self.height / 10_000.0).ln() / 100_f64.ln()).clamp(0.0, 1.0)
    }
}

pub(super) fn chase([x, y, z]: [f64; 3], [qx, qy, qz, qw]: [f64; 4]) -> Pose {
    let forward_x = 1.0 - 2.0 * (qy * qy + qz * qz);
    let forward_z = 2.0 * (qx * qz - qw * qy);
    let heading = forward_z.atan2(forward_x);
    Pose {
        eye: [x - heading.cos() * 7.0, y + 2.6, z - heading.sin() * 7.0],
        target: [x, y + 1.0, z],
    }
}

fn ease(value: f64) -> f64 {
    let u = value.clamp(0.0, 1.0);
    u * u * u * (u * (6.0 * u - 15.0) + 10.0)
}

pub(super) struct Flight {
    start: Pose,
    duration: f64,
    elapsed: f64,
}

impl Flight {
    pub(super) fn new(start: Pose, end: Pose) -> Self {
        let scale = (end.parts().0 / start.parts().0).ln().abs();
        Self {
            start,
            duration: (1.2 + 0.2 * scale).clamp(1.5, 3.0),
            elapsed: 0.0,
        }
    }

    pub(super) fn step(&mut self, end: Pose, dt: f64) -> (Pose, bool) {
        self.elapsed += dt.clamp(0.0, 0.05);
        if self.elapsed >= self.duration {
            return (end, true);
        }
        let u = ease(self.elapsed / self.duration);
        let (d0, p0, a0) = self.start.parts();
        let (d1, p1, a1) = end.parts();
        let distance = (d0.ln() + (d1.ln() - d0.ln()) * u).exp();
        let hi = d0.max(d1);
        let lo = d0.min(d1).max(TURN_DISTANCE);
        let blend = if (hi / lo).ln() < 0.5 {
            u
        } else {
            let w = ease((hi / distance).ln() / (hi / lo).ln());
            if d0 >= d1 {
                w
            } else {
                1.0 - w
            }
        };
        let pitch = p0 + (p1 - p0) * u;
        let heading = a0 + ((a1 - a0 + PI).rem_euclid(TAU) - PI) * blend;
        let target = std::array::from_fn(|i| {
            self.start.target[i] + (end.target[i] - self.start.target[i]) * blend
        });
        let horizontal = distance * pitch.cos();
        let eye = [
            target[0] - horizontal * heading.cos(),
            target[1] + distance * pitch.sin(),
            target[2] - horizontal * heading.sin(),
        ];
        (Pose { eye, target }, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_zoom_holds_the_ground_point_under_the_cursor() {
        let mut map = MapCamera {
            centre: [321.0, -422.0],
            height: 430.0,
            yaw: 0.4,
        };
        let input = FrameInput {
            pointer: [520.0, 240.0],
            size: [800, 600],
            wheel: [0.0, -100.0],
            ..FrameInput::default()
        };
        let before = map.ground_at(input.pointer, input.size).unwrap();
        map.update(&input, false, [0.0; 2], 0.0);
        let after = map.ground_at(input.pointer, input.size).unwrap();
        assert!(map.height < 430.0);
        assert!(after.iter().zip(before).all(|(a, b)| (a - b).abs() < 1e-9));
    }

    #[test]
    fn flight_lands_exactly_at_its_destination_pose() {
        let start = chase([12.0, 0.0, 3.0], [0.0, 0.0, 0.0, 1.0]);
        let end = MapCamera::new([12.0, 3.0]).pose();
        let mut flight = Flight::new(start, end);
        let (first, done) = flight.step(end, 0.0);
        assert!(!done);
        assert!(first
            .eye
            .iter()
            .zip(start.eye)
            .all(|(a, b)| (a - b).abs() < 1e-9));
        let last = (0..100)
            .find_map(|_| {
                let (pose, done) = flight.step(end, 0.05);
                done.then_some(pose)
            })
            .unwrap();
        assert_eq!(last.eye, end.eye);
        assert_eq!(last.target, end.target);
    }
}
