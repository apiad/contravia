//! Camera arithmetic for the native free-drive policy.
use std::f64::consts::{PI, TAU};

use manifoldx_sdk::{ContactSample, FrameInput, FrameOutput};

const PITCH: f64 = 55.0 * PI / 180.0;
const HALF_FOV: f64 = PI / 6.0;
const MIN_HEIGHT: f64 = 150.0;
const MAX_HEIGHT: f64 = 1_200_000.0;
const TURN_DISTANCE: f64 = 80.0;

#[derive(Clone, Copy)]
pub(super) struct Pose {
    pub(super) eye: [f64; 3],
    target: [f64; 3],
}

pub(super) fn map_scale(height: f64, viewport: u32) -> f64 {
    2.0 * height * HALF_FOV.tan() / (PITCH.sin() * f64::from(viewport.max(1)))
}

impl Pose {
    pub(super) fn photo(input: &FrameInput, target: [f64; 3]) -> Self {
        let [x, _, z] = input.vehicle_position;
        Self {
            eye: [x, input.vehicle_ground_height + 1.5, z],
            target,
        }
    }

    pub(super) fn pixel(self, point: [f64; 3], [width, height]: [u32; 2]) -> Option<[f64; 2]> {
        let pixel = self.project(point, [width, height])?;
        (pixel[0] >= 0.0
            && pixel[0] <= f64::from(width)
            && pixel[1] >= 0.0
            && pixel[1] <= f64::from(height))
        .then_some(pixel)
    }

    fn project(self, point: [f64; 3], [width, height]: [u32; 2]) -> Option<[f64; 2]> {
        let (_, pitch, heading) = self.parts();
        let (fs, fc) = heading.sin_cos();
        let (ps, pc) = pitch.sin_cos();
        let [dx, dy, dz] = std::array::from_fn(|i| point[i] - self.eye[i]);
        let ahead = dx * fc + dz * fs;
        let depth = ahead * pc - dy * ps;
        if depth <= 0.1 {
            return None;
        }
        let scale = f64::from(height) / (2.0 * HALF_FOV.tan() * depth);
        let pixel = [
            f64::from(width) / 2.0 + (dz * fc - dx * fs) * scale,
            f64::from(height) / 2.0 - (ahead * ps + dy * pc) * scale,
        ];
        Some(pixel)
    }

    pub(super) fn screen_segment(
        self,
        a: [f64; 3],
        b: [f64; 3],
        vertical: f64,
        size: [u32; 2],
    ) -> Option<([f64; 2], [f64; 2])> {
        let project = |[x, z, y]: [f64; 3]| self.project([x, y * vertical, z], size);
        let (a, b) = (project(a)?, project(b)?);
        let (mut lo, mut hi): (f64, f64) = (0.0, 1.0);
        let delta = [b[0] - a[0], b[1] - a[1]];
        for i in 0..2 {
            if delta[i] == 0.0 {
                if !(0.0..=f64::from(size[i])).contains(&a[i]) {
                    return None;
                }
            } else {
                let t0 = -a[i] / delta[i];
                let t1 = (f64::from(size[i]) - a[i]) / delta[i];
                lo = lo.max(t0.min(t1));
                hi = hi.min(t0.max(t1));
            }
        }
        let at = |t| [a[0] + t * delta[0], a[1] + t * delta[1]];
        (hi >= lo).then(|| (at(lo), at(hi)))
    }

    pub(super) fn orbit(x: f64, y: f64, z: f64, yaw: f64, pitch: f64, radius: f64) -> Self {
        let target = [x, y + 1.0, z];
        let horizontal = radius * pitch.cos();
        Self {
            eye: [
                x + horizontal * yaw.cos(),
                target[1] + radius * pitch.sin(),
                z + horizontal * yaw.sin(),
            ],
            target,
        }
    }

    pub(super) fn height_above_target(self) -> f64 {
        (self.eye[1] - self.target[1]).max(1.0)
    }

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

pub(super) struct PhotoView {
    eye: [f64; 3],
    yaw: f64,
    pitch: f64,
    zoom: f64,
}

impl PhotoView {
    pub(super) fn new(input: &FrameInput, target: [f64; 3], fov: f64) -> Self {
        let pose = Pose::photo(input, target);
        let (_, pitch, yaw) = pose.parts();
        Self {
            eye: pose.eye,
            yaw,
            pitch,
            zoom: HALF_FOV.tan() / (fov.to_radians() / 2.0).tan(),
        }
    }

    pub(super) fn adjust(&mut self, input: &FrameInput) {
        let dt = input.dt.clamp(0.0, 0.05) * 0.7;
        let held = |mask| f64::from(input.held & mask != 0);
        self.yaw += dt * (held(super::RIGHT) - held(super::LEFT));
        self.pitch += dt * (held(super::BRAKE) - held(super::THROTTLE));
        if input.held & super::PAN != 0 {
            self.yaw -= input.pointer_delta[0] * 0.002 / self.zoom;
            self.pitch -= input.pointer_delta[1] * 0.002 / self.zoom;
        }
        self.pitch = self.pitch.clamp(-1.48, 1.48);
        // Scroll up (a negative wheel delta, as the desktop reports it) zooms in, the map's direction.
        self.zoom = (self.zoom * (-input.wheel[1].clamp(-8.0, 8.0) * 0.12).exp()).clamp(1.0, 3.0);
    }

    pub(super) fn composition(&self, bounds: [[f64; 3]; 8], size: [u32; 2]) -> (Pose, f64, bool) {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        let [x, y, z] = self.eye;
        let pose = Pose {
            eye: self.eye,
            target: [
                x + cos_yaw * cos_pitch,
                y - sin_pitch,
                z + sin_yaw * cos_pitch,
            ],
        };
        let fov = (2.0 * (HALF_FOV.tan() / self.zoom).atan()).to_degrees();
        let half = size.map(|side| f64::from(side.max(1)) / 2.0);
        let project = |point| {
            pose.project(point, size).map(|p| {
                [
                    (p[0] / half[0] - 1.0) * self.zoom,
                    (p[1] / half[1] - 1.0) * self.zoom,
                ]
            })
        };
        let mut min = [f64::INFINITY; 2];
        let mut max = [f64::NEG_INFINITY; 2];
        let mut center = [0.0; 3];
        for corner in bounds {
            let Some(point) = project(corner) else {
                return (pose, fov, false);
            };
            for i in 0..2 {
                min[i] = min[i].min(point[i]);
                max[i] = max[i].max(point[i]);
            }
            for i in 0..3 {
                center[i] += corner[i] / 8.0;
            }
        }
        let spans = [max[0] - min[0], max[1] - min[1]];
        let inside = (0..2)
            .map(|i| (max[i].min(1.0) - min[i].max(-1.0)).max(0.0) / spans[i].max(1e-12))
            .product::<f64>();
        let framed = (0.30..=0.90).contains(&(spans[0].max(spans[1]) / 2.0))
            && inside >= 0.8
            && project(center).is_some_and(|c| c.iter().all(|v| v.abs() <= 0.6));
        (pose, fov, framed)
    }
}

/// A bounded snapshot of the packed terrain at a fixed pyramid level.
pub(super) struct MapGround {
    origin: [f64; 2],
    step: f64,
    width: usize,
    height: usize,
    samples: Vec<i16>,
}

impl MapGround {
    pub(super) fn new(
        origin: [f64; 2],
        step: f64,
        [height, width]: [usize; 2],
        samples: &[u8],
    ) -> Option<Self> {
        let count = width.checked_mul(height)?;
        if count == 0
            || count > 1_048_576
            || samples.len() != 2 * count
            || !step.is_finite()
            || step <= 0.0
            || !origin.iter().all(|v| v.is_finite())
        {
            return None;
        }
        Some(Self {
            origin,
            step,
            width,
            height,
            samples: samples
                .chunks_exact(2)
                .map(|p| i16::from_le_bytes([p[0], p[1]]))
                .collect(),
        })
    }

    pub(super) fn at(&self, [x, z]: [f64; 2]) -> f64 {
        let u = (x - self.origin[0]) / self.step;
        let v = (z - self.origin[1]) / self.step;
        if !(0.0..=(self.width - 1) as f64).contains(&u)
            || !(0.0..=(self.height - 1) as f64).contains(&v)
        {
            return 0.0;
        }
        let (col, row) = (u as usize, v as usize);
        let next_col = (col + 1).min(self.width - 1);
        let next_row = (row + 1).min(self.height - 1);
        let read = |r, c| f64::from(self.samples[r * self.width + c]);
        let lerp = |a, b, t| a + (b - a) * t;
        let top = lerp(read(row, col), read(row, next_col), u.fract());
        let bottom = lerp(read(next_row, col), read(next_row, next_col), u.fract());
        (lerp(top, bottom, v.fract()) * 0.1).max(0.0)
    }
}

#[derive(Clone, Copy)]
pub(super) struct MapCamera {
    pub centre: [f64; 2],
    pub height: f64,
    pub yaw: f64,
    pub ground: f64,
}

impl MapCamera {
    pub(super) fn new(centre: [f64; 2]) -> Self {
        Self {
            centre,
            height: 200.0,
            yaw: 0.0,
            ground: 0.0,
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
        let ground = self.ground * self.stretch();
        Pose {
            eye: [x - fx * back, ground + self.height, z - fz * back],
            target: [x, ground, z],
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
                self.centre[i] += metres * (-right[i] * dx + forward[i] * dy / PITCH.sin());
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

#[derive(Default)]
pub(super) struct Chase {
    rig: Option<(f64, f64, f64)>,
}

impl Chase {
    pub(super) fn step(&mut self, input: &FrameInput) -> Pose {
        let [x, _, z] = input.vehicle_position;
        let y = input.vehicle_ground_height;
        let [qx, qy, qz, qw] = input.vehicle_rotation;
        let forward_x = 1.0 - 2.0 * (qy * qy + qz * qz);
        let forward_y = 2.0 * (qx * qy + qw * qz);
        let forward_z = 2.0 * (qx * qz - qw * qy);
        let [vx, vy, vz] = input.vehicle_velocity;
        let speed = vx * forward_x + vy * forward_y + vz * forward_z;
        let fast = (speed.abs() / 45.0).min(1.0);
        let want = (forward_z.atan2(forward_x), 7.0 + 3.0 * fast, 2.6 + fast);
        let old = self.rig.unwrap_or(want);
        let ease = 1.0 - (-input.dt.clamp(0.0, 0.05) / 0.25).exp();
        let turn = (want.0 - old.0 + PI).rem_euclid(TAU) - PI;
        let (heading, back, up) = (
            old.0 + turn * ease,
            old.1 + (want.1 - old.1) * ease,
            old.2 + (want.2 - old.2) * ease,
        );
        self.rig = Some((heading, back, up));
        let mut eye = [x - heading.cos() * back, y + up, z - heading.sin() * back];
        if let Some(query) = input.contact_query {
            let mut sample = ContactSample::default();
            // The desktop owner pins this input's contact snapshot during the policy invocation.
            unsafe {
                query(
                    input.contact_context,
                    eye[0],
                    eye[2],
                    y,
                    y + 1.0,
                    &mut sample,
                );
            }
            if sample.flags & 1 != 0 {
                eye[1] = eye[1].max(sample.height + 1.5);
            }
            if sample.flags & 2 != 0 {
                eye[1] = eye[1].min(sample.roof - 0.6);
            }
        }
        Pose {
            eye,
            target: [x, y + 1.0, z],
        }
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
    progress: f64,
}

impl Flight {
    pub(super) fn new(start: Pose, end: Pose) -> Self {
        let scale = (end.parts().0 / start.parts().0).ln().abs();
        Self {
            start,
            duration: (1.5 + 0.2 * scale).clamp(1.5, 3.0),
            elapsed: 0.0,
            progress: 0.0,
        }
    }

    pub(super) fn step(&mut self, end: Pose, dt: f64, ready: bool) -> (Pose, bool) {
        let dt = dt.clamp(0.0, 0.05);
        self.elapsed += dt;
        let short_of_cap =
            self.elapsed + (1.0 - self.progress) * self.duration < self.duration + 1.5;
        let pace = if !ready && self.progress >= 0.65 && short_of_cap {
            0.15
        } else {
            1.0
        };
        self.progress += pace * dt / self.duration;
        if self.progress >= 1.0 {
            return (end, true);
        }
        let u = ease(self.progress);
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
    fn a_descent_slows_after_the_coverage_threshold_with_a_bounded_delay() {
        let start = MapCamera::new([0.0, 0.0]).pose();
        let end = Pose {
            eye: [-8.0, 3.0, 0.0],
            target: [0.0, 1.0, 0.0],
        };
        let steps = |ready| {
            let mut flight = Flight::new(start, end);
            (1..150).find(|_| flight.step(end, 0.05, ready).1).unwrap()
        };
        let normal = steps(true);
        let delayed = steps(false);
        assert!(
            delayed > normal && delayed <= normal + 31,
            "{normal} to {delayed} steps"
        );
    }

    #[test]
    fn chase_keeps_the_native_camera_below_the_tunnel_roof() {
        unsafe extern "C" fn tunnel(
            _: usize,
            _: f64,
            _: f64,
            near: f64,
            above: f64,
            output: *mut ContactSample,
        ) {
            let sample = unsafe { &mut *output };
            if near == 6.0 && above == 7.0 {
                *sample = ContactSample {
                    flags: 3,
                    height: 7.0,
                    roof: 8.5,
                };
            }
        }
        let input = FrameInput {
            vehicle_position: [3.0, 7.0, 4.0],
            vehicle_ground_height: 6.0,
            vehicle_rotation: [0.0, 0.0, 0.0, 1.0],
            vehicle_velocity: [45.0, 0.0, 0.0],
            contact_query: Some(tunnel),
            ..FrameInput::default()
        };
        let pose = Chase::default().step(&input);
        assert_eq!(pose.eye, [-7.0, 7.9, 4.0]);
        assert_eq!(pose.target, [3.0, 7.0, 4.0]);
    }

    #[test]
    fn raised_terrain_keeps_the_same_view_scale() {
        let values = [1000_i16, 2000, 3000, 4000].map(i16::to_le_bytes).concat();
        let grid = MapGround::new([10.0, 20.0], 200.0, [2, 2], &values).unwrap();
        assert_eq!(grid.at([110.0, 120.0]), 250.0);
        assert_eq!(grid.at([210.0, 220.0]), 400.0);
        assert_eq!(grid.at([220.0, 230.0]), 0.0);
        let mut map = MapCamera::new([110.0, 120.0]);
        map.height = 15_000.0;
        map.ground = grid.at(map.centre);
        let pose = map.pose();
        assert_eq!(pose.target[1], 250.0 * map.stretch());
        assert_eq!(pose.height_above_target(), map.height);
    }

    #[test]
    fn map_zoom_holds_the_ground_point_under_the_cursor() {
        let mut map = MapCamera {
            centre: [321.0, -422.0],
            height: 430.0,
            yaw: 0.4,
            ground: 147.0,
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
    fn photo_wheel_zooms_in_when_scrolled_up_like_the_map() {
        let input = FrameInput {
            vehicle_position: [0.0, 0.0, 0.0],
            vehicle_ground_height: 0.0,
            ..FrameInput::default()
        };
        let mut photo = PhotoView::new(&input, [10.0, 5.0, 0.0], 60.0);
        assert_eq!(photo.zoom, 1.0);
        photo.adjust(&FrameInput {
            wheel: [0.0, -100.0],
            ..FrameInput::default()
        });
        assert!(photo.zoom > 1.0, "scroll up must zoom in: {}", photo.zoom);
        photo.adjust(&FrameInput {
            wheel: [0.0, 100.0],
            ..FrameInput::default()
        });
        assert!((photo.zoom - 1.0).abs() < 1e-9, "scroll down must zoom back out: {}", photo.zoom);
    }

    #[test]
    fn flight_lands_exactly_at_its_destination_pose() {
        let start = Chase::default().step(&FrameInput {
            vehicle_position: [12.0, 0.0, 3.0],
            vehicle_rotation: [0.0, 0.0, 0.0, 1.0],
            ..FrameInput::default()
        });
        let end = MapCamera::new([12.0, 3.0]).pose();
        let mut flight = Flight::new(start, end);
        let (first, done) = flight.step(end, 0.0, true);
        assert!(!done);
        assert!(first
            .eye
            .iter()
            .zip(start.eye)
            .all(|(a, b)| (a - b).abs() < 1e-9));
        let last = (0..100)
            .find_map(|_| {
                let (pose, done) = flight.step(end, 0.05, true);
                done.then_some(pose)
            })
            .unwrap();
        assert_eq!(last.eye, end.eye);
        assert_eq!(last.target, end.target);
    }
}
