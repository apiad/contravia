//! Game-owned map symbology using the desktop policy's bounded quad buffer.

use manifoldx_sdk::{FrameInput, FrameOutputV8, FrameQuad};

const PAPER: [f32; 4] = [0.96, 0.94, 0.89, 1.0];
const INK: [f32; 4] = [0.12, 0.14, 0.15, 1.0];
const RED: [f32; 4] = [0.78, 0.20, 0.14, 1.0];
const ROUTE: [f32; 4] = [0.10, 0.57, 0.88, 1.0];
const ROAD: [f32; 4] = [0.46, 0.45, 0.39, 0.80];
const AVENUE: [f32; 4] = [0.66, 0.47, 0.22, 0.94];

pub(super) const MAX_STROKES: usize = 1800;
pub(super) type Stroke = [f64; 5];

pub(super) fn heading(input: &FrameInput) -> [f64; 2] {
    let [x, y, z, w] = input.vehicle_rotation;
    let mut forward = [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * z - w * y)];
    let len = forward[0].hypot(forward[1]);
    if len > 1e-6 {
        forward[0] /= len;
        forward[1] /= len;
    }
    forward
}

fn stroke(output: &mut FrameOutputV8, a: [f64; 2], b: [f64; 2], width: f64, color: [f32; 4]) {
    let Some(quad) = output.quads.get_mut(output.quad_count as usize) else {
        return;
    };
    let [dx, dy] = [b[0] - a[0], b[1] - a[1]];
    let length = dx.hypot(dy);
    if length <= 0.25 {
        return;
    }
    *quad = FrameQuad {
        center: [((a[0] + b[0]) * 0.5) as f32, ((a[1] + b[1]) * 0.5) as f32],
        size: [length as f32, width as f32],
        rotation: dy.atan2(dx) as f32,
        color,
    };
    output.quad_count += 1;
}

pub(super) fn arrow(
    output: &mut FrameOutputV8,
    point: [f64; 2],
    direction: [f64; 2],
    scale: f64,
    color: [f32; 4],
) {
    let [x, y] = point;
    let [dx, dy] = direction.map(|d| d * scale);
    let tip = [x + 8.0 * dx, y + 8.0 * dy];
    let tail = [x - 8.0 * dx, y - 8.0 * dy];
    let left = [x + 6.0 * dy, y - 6.0 * dx];
    let right = [x - 6.0 * dy, y + 6.0 * dx];
    for (width, color) in [(6.0, INK), (3.4, color)] {
        stroke(output, tail, tip, width * scale, color);
        stroke(output, left, tip, width * scale, color);
        stroke(output, right, tip, width * scale, color);
    }
}

fn clip(a: [f64; 2], b: [f64; 2], radius: f64) -> Option<([f64; 2], [f64; 2], f64)> {
    let [dx, dy] = [b[0] - a[0], b[1] - a[1]];
    let length_sq = dx * dx + dy * dy;
    if length_sq <= 1e-6 {
        return None;
    }
    let mid = -(a[0] * dx + a[1] * dy) / length_sq;
    let perpendicular = (a[0] * dy - a[1] * dx).powi(2) / length_sq;
    if perpendicular >= radius * radius {
        return None;
    }
    let half = ((radius * radius - perpendicular) / length_sq).sqrt();
    let (start, end) = ((mid - half).max(0.0), (mid + half).min(1.0));
    if start >= end {
        return None;
    }
    let at = |t| [a[0] + t * dx, a[1] + t * dy];
    Some((at(start), at(end), mid.clamp(0.0, 1.0)))
}

pub(super) struct Minimap {
    range: f64,
}

impl Default for Minimap {
    fn default() -> Self {
        Self {
            range: 175.0 / 1.35,
        }
    }
}

impl Minimap {
    pub(super) fn paint(
        &mut self,
        input: &FrameInput,
        output: &mut FrameOutputV8,
        roads: &[Stroke],
        route: &[[f64; 3]],
    ) {
        let scale = f64::from(input.size[1]) / 720.0;
        if scale <= 0.0 {
            return;
        }
        let origin = [f64::from(input.size[0]) - 119.0 * scale, 119.0 * scale];
        let [x, _, z] = input.vehicle_position;
        let [fx, fz] = heading(input);
        let [vx, _, vz] = input.vehicle_velocity;
        let range = ((vx * fx + vz * fz).abs() * 12.0).clamp(175.0, 600.0) / 1.35;
        self.range += (range - self.range) * (1.0 - (-input.dt.clamp(0.0, 0.05)).exp());
        let ratio = 95.0 / self.range;
        let offset = |ax: f64, az: f64| {
            let (dx, dz) = (ax - x, az - z);
            [
                (-fz * dx + fx * dz) * ratio,
                -(fx * dx + fz * dz) * ratio + 33.25,
            ]
        };
        let screen = |[x, y]: [f64; 2]| [origin[0] + x * scale, origin[1] + y * scale];
        for &[x0, z0, x1, z1, priority] in roads {
            if output.quad_count >= 154 {
                break;
            }
            if let Some((a, b, _)) = clip(offset(x0, z0), offset(x1, z1), 93.0) {
                let (width, color) = if priority >= 2.0 {
                    (2.6, AVENUE)
                } else {
                    (1.5, ROAD)
                };
                stroke(output, screen(a), screen(b), width * scale, color);
            }
        }
        let mut closest = (f64::INFINITY, 0);
        for (index, pair) in route.windows(2).enumerate() {
            let [[x0, z0, _], [x1, z1, _]] = [pair[0], pair[1]];
            let (a, b) = (offset(x0, z0), offset(x1, z1));
            if let Some((start, end, _)) = clip(a, b, 92.0) {
                if output.quad_count < 230 {
                    stroke(output, screen(start), screen(end), 4.0 * scale, ROUTE);
                }
            }
            let (a, b) = ([a[0], a[1] - 33.25], [b[0], b[1] - 33.25]);
            if let Some((_, _, t)) = clip(a, b, 64.0) {
                let distance = (a[0] + t * (b[0] - a[0])).hypot(a[1] + t * (b[1] - a[1]));
                if distance < closest.0 {
                    closest = (distance, index);
                }
            }
        }
        arrow(output, screen([0.0, 33.25]), [0.0, -1.0], scale, RED);
        arrow(
            output,
            screen([-79.0 * fx, 79.0 * fz]),
            [-fx, fz],
            scale * 0.65,
            PAPER,
        );
        if closest.0 < 25.0 {
            let turn = route[closest.1..].windows(3).take(16).find_map(|points| {
                let (a, b, c) = (points[0], points[1], points[2]);
                let (ax, az) = (b[0] - a[0], b[1] - a[1]);
                let (bx, bz) = (c[0] - b[0], c[1] - b[1]);
                let angle = (ax * bz - az * bx).atan2(ax * bx + az * bz);
                (angle.abs() >= 0.55).then_some(angle)
            });
            let dir = turn.map_or([0.0, -1.0], |angle| [angle.sin(), -angle.cos()]);
            arrow(output, screen([-102.0, 80.0]), dir, scale * 1.4, ROUTE);
        }
    }
}

/// Clip before the stroke budget so routes outside the viewport consume no quads.
pub(super) fn map_route(
    output: &mut FrameOutputV8,
    pose: super::camera::Pose,
    size: [u32; 2],
    vertical: f64,
    route: &[[f64; 3]],
) {
    let mut segments = [([0.0; 2], [0.0; 2]); 120];
    let mut count = 0;
    let scale = f64::from(size[1]) / 720.0;
    let mut last_drawn = None;
    let mut last_end = None;
    for pair in route.windows(2) {
        let Some((a, b)) = pose.screen_segment(pair[0], pair[1], vertical, size) else {
            last_drawn = None;
            last_end = None;
            continue;
        };
        let start = if last_end.is_some_and(|[x, y]: [f64; 2]| (x - a[0]).hypot(y - a[1]) < 0.01) {
            last_drawn.unwrap_or(a)
        } else {
            a
        };
        last_end = Some(b);
        if (b[0] - start[0]).hypot(b[1] - start[1]) < 2.5 * scale {
            last_drawn = Some(start);
            continue;
        }
        if count == segments.len() {
            break;
        }
        segments[count] = (start, b);
        count += 1;
        last_drawn = Some(b);
    }
    for (width, color) in [(7.0, INK), (4.0, ROUTE)] {
        for &(a, b) in &segments[..count] {
            stroke(output, a, b, width * scale, color);
        }
    }
    if let Some(&[x, z, y]) = route.last() {
        if let Some([px, py]) = pose.pixel([x, y * vertical, z], size) {
            let r = 5.0 * scale;
            for d in [-r, r] {
                stroke(
                    output,
                    [px - r, py - d],
                    [px + r, py + d],
                    4.0 * scale,
                    ROUTE,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_and_compass_are_visible_without_a_road_publication() {
        let mut minimap = Minimap::default();
        for step in 0..360 {
            let (s, c) = (f64::from(step).to_radians() / 2.0).sin_cos();
            let input = FrameInput {
                size: [1920, 1080],
                vehicle_rotation: [0.0, s, 0.0, c],
                ..FrameInput::default()
            };
            let mut output = FrameOutputV8::default();
            minimap.paint(
                &input,
                &mut output,
                &[],
                &[[-50.0, 0.0, 0.0], [50.0, 0.0, 0.0]],
            );
            let ink = &output.quads[..output.quad_count as usize];
            assert_eq!(ink.iter().filter(|q| q.color == RED).count(), 3);
            assert_eq!(ink.iter().filter(|q| q.color == PAPER).count(), 3);
            assert!(ink.iter().any(|q| q.color == ROUTE));
        }
    }

    #[test]
    fn map_route_keeps_a_segment_crossing_the_viewport_and_draws_its_casing_first() {
        let map = super::super::camera::MapCamera {
            height: 7000.0,
            ..super::super::camera::MapCamera::new([0.0, 0.0])
        };
        let mut output = FrameOutputV8::default();
        map_route(
            &mut output,
            map.pose(),
            [1920, 1080],
            map.stretch(),
            &[[-50_000.0, 0.0, 0.0], [50_000.0, 0.0, 0.0]],
        );
        assert_eq!(output.quad_count, 2);
        assert_eq!(output.quads[0].color, INK);
        assert_eq!(output.quads[1].color, ROUTE);
    }
}
