//! Convert prebuilt facade plans into colored triangles on a stream worker.

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::facade_detail::{self as detail, Style};
use super::facade_portal::{Portal, DEPTH};

type Point = [f32; 3];
pub type Color = [f32; 3];
// Local endpoints, foundation heights, number of bays, street frontage.
pub type Side = (
    [f32; 2],
    [f32; 2],
    f32,
    f32,
    usize,
    bool,
    f32,
    bool,
    bool,
    u64,
);
// Wall and roof colors, band heights, aperture proportions, roof triangles and walls.
type Building = (
    Color,
    Color,
    f32,
    f32,
    f32,
    f32,
    usize,
    [f32; 4],
    bool,
    Vec<[f32; 2]>,
    Vec<Side>,
    Option<(Style, u64, bool, bool, bool)>,
);

#[derive(Default)]
pub struct Mesh {
    vertices: Vec<u8>,
    indices: Vec<u8>,
}

impl Mesh {
    fn face<const N: usize>(&mut self, points: [Point; N], normal: Point, color: Color) {
        let start = (self.vertices.len() / 36) as u32;
        for point in points {
            for value in point.into_iter().chain(normal).chain(color) {
                self.vertices.extend_from_slice(&value.to_le_bytes());
            }
        }
        for k in 1..N as u32 - 1 {
            for i in [start, start + k, start + k + 1] {
                self.indices.extend_from_slice(&i.to_le_bytes());
            }
        }
    }

    pub fn triangle(&mut self, points: [Point; 3], normal: Point, color: Color) {
        self.face(points, normal, color);
    }

    fn quad(&mut self, points: [Point; 4], normal: Point, color: Color) {
        self.face(points, normal, color);
    }
}

pub struct Edge {
    a: [f32; 2],
    along: [f32; 2],
    normal: Point,
    pub length: f32,
}

impl Edge {
    pub fn new(a: [f32; 2], b: [f32; 2]) -> Self {
        let dx = b[0] - a[0];
        let dz = b[1] - a[1];
        let length = dx.hypot(dz);
        let divisor = length.max(1e-8);
        Self {
            a,
            along: [dx / divisor, dz / divisor],
            normal: [-dz / divisor, 0.0, dx / divisor],
            length,
        }
    }

    pub fn point(&self, x: f32, y: f32, depth: f32) -> Point {
        [
            self.a[0] + self.along[0] * x + self.normal[0] * depth,
            y,
            self.a[1] + self.along[1] * x + self.normal[2] * depth,
        ]
    }

    pub fn face(
        &self,
        mesh: &mut Mesh,
        [a, b]: [f32; 2],
        [lo, hi]: [f32; 2],
        d: f32,
        color: Color,
    ) {
        mesh.quad(
            [
                self.point(a, lo, d),
                self.point(b, lo, d),
                self.point(b, hi, d),
                self.point(a, hi, d),
            ],
            self.normal.map(|n| if a < b { n } else { -n }),
            color,
        );
    }

    pub fn reveal(
        &self,
        mesh: &mut Mesh,
        x: f32,
        [a, b]: [f32; 2],
        [lo, hi]: [f32; 2],
        left: bool,
        color: Color,
    ) {
        let (a, b, sign) = if left { (a, b, -1.0) } else { (b, a, 1.0) };
        mesh.quad(
            [
                self.point(x, lo, a),
                self.point(x, lo, b),
                self.point(x, hi, b),
                self.point(x, hi, a),
            ],
            [sign * self.along[0], 0.0, sign * self.along[1]],
            color,
        );
    }

    fn flat(
        &self,
        mesh: &mut Mesh,
        [a, b]: [f32; 2],
        [lo, hi]: [f32; 2],
        y: f32,
        top: bool,
        color: Color,
    ) {
        let (a, b, ny) = if top { (b, a, 1.0) } else { (a, b, -1.0) };
        mesh.quad(
            [
                self.point(a, y, lo),
                self.point(b, y, lo),
                self.point(b, y, hi),
                self.point(a, y, hi),
            ],
            [0.0, ny, 0.0],
            color,
        );
    }

    pub fn block(
        &self,
        mesh: &mut Mesh,
        u: [f32; 2],
        y: [f32; 2],
        d: [f32; 2],
        color: Color,
        back: bool,
    ) {
        self.face(mesh, u, y, d[1], color);
        if back {
            self.face(mesh, [u[1], u[0]], y, d[0], color);
        }
        self.reveal(mesh, u[0], d, y, true, color);
        self.reveal(mesh, u[1], d, y, false, color);
        self.flat(mesh, u, d, y[0], false, color);
        self.flat(mesh, u, d, y[1], true, color);
    }
}

fn portal_floor(
    mesh: &mut Mesh,
    edge: &Edge,
    portal: &Portal,
    base: f32,
    ground: f32,
    foot: [f32; 2],
    color: Color,
) {
    let [a, b] = portal.ends;
    let floor = foot[0].min(foot[1]);
    let span = [floor, ground];
    edge.face(mesh, [0.0, a], span, 0.0, color);
    edge.face(mesh, [b, edge.length], span, 0.0, color);
    edge.reveal(mesh, a, [-DEPTH, 0.0], span, false, color);
    edge.reveal(mesh, b, [-DEPTH, 0.0], span, true, color);
    edge.face(mesh, [a, b], [floor, base], -DEPTH, color);
    edge.flat(
        mesh,
        [a, b],
        [-DEPTH, 0.0],
        ground,
        false,
        shade(color, 1.1),
    );
    for &u in &portal.columns {
        edge.block(
            mesh,
            u,
            span,
            Portal::COLUMN_DEPTH,
            detail::trim(color),
            true,
        );
    }
}

fn shade(color: Color, factor: f32) -> Color {
    color.map(|channel| (channel * factor).min(1.0))
}

fn build(mesh: &mut Mesh, building: Building) {
    let (
        wall,
        roof_color,
        base,
        ground,
        roof,
        top,
        storeys,
        aperture,
        shopfronts,
        triangles,
        sides,
        dressed,
    ) = building;
    for triangle in triangles.chunks_exact(3) {
        let point = |i: usize| [triangle[i][0], roof, triangle[i][1]];
        mesh.triangle([point(0), point(1), point(2)], [0.0, 1.0, 0.0], roof_color);
    }
    let floor = (roof - ground) / (storeys.saturating_sub(1).max(1) as f32);
    let [width, sill, head, trim] = aperture;
    let near = dressed.as_ref().filter(|(_, _, _, near, _)| *near);
    let trim_color = detail::trim(wall);
    if let Some((style, seed, true, true, _)) = &dressed {
        detail::tanks(mesh, roof, &triangles, &sides, style.4, *seed);
    }
    for (a, b, foot_a, foot_b, bays, street, clearance, portal, party, seed) in sides {
        let edge = Edge::new(a, b);
        let dx = b[0] - a[0];
        let dz = b[1] - a[1];
        let length = dx.hypot(dz);
        if length < 1e-5 {
            continue;
        }
        let normal = [-dz / length, 0.0, dx / length];
        let point = |u: f32, y, offset| {
            [
                a[0] + dx * u + normal[0] * offset,
                y,
                a[1] + dz * u + normal[2] * offset,
            ]
        };
        let face = |mesh: &mut Mesh, u: [f32; 2], y: [f32; 2], depth, color| {
            mesh.quad(
                [
                    point(u[0], y[0], depth),
                    point(u[1], y[0], depth),
                    point(u[1], y[1], depth),
                    point(u[0], y[1], depth),
                ],
                normal,
                color,
            );
        };
        let portal = portal.then(|| Portal::new(length, bays));
        if let Some(portal) = &portal {
            portal_floor(mesh, &edge, portal, base, ground, [foot_a, foot_b], wall);
        } else if foot_a < base || foot_b < base {
            mesh.quad(
                [
                    point(0.0, foot_a, 0.0),
                    point(1.0, foot_b, 0.0),
                    point(1.0, base, 0.0),
                    point(0.0, base, 0.0),
                ],
                normal,
                shade(wall, 0.55),
            );
        }
        face(mesh, [0.0, 1.0], [roof, top], 0.0, wall);
        mesh.quad(
            [
                point(1.0, roof, 0.0),
                point(0.0, roof, 0.0),
                point(0.0, top, 0.0),
                point(1.0, top, 0.0),
            ],
            normal.map(|v| -v),
            shade(wall, 0.82),
        );
        if let Some((style, _, _, _, _)) = near {
            if clearance > 0.0 {
                detail::roof_trim(mesh, &edge, style, roof, top, clearance, trim_color);
            }
        }
        for row in 0..storeys {
            let (low, high) = if row == 0 {
                (base, ground)
            } else {
                (
                    ground + (row - 1) as f32 * floor,
                    ground + row as f32 * floor,
                )
            };
            let row_seed = seed.wrapping_add((row as u64) << 32);
            let band = if near.is_some() {
                shade(wall, 0.83 + 0.16 * detail::random(row_seed))
            } else if row == 0 {
                shade(wall, 0.9)
            } else {
                wall
            };
            let (span, depth) = match &portal {
                Some(portal) if row == 0 => (portal.ends.map(|d| d / length), -DEPTH),
                _ => ([0.0, 1.0], 0.0),
            };
            face(mesh, span, [low, high], depth, band);
            if let Some((style, _, _, _, _)) = near {
                if row > 0 && clearance > 0.0 {
                    detail::floor_trim(
                        mesh,
                        &edge,
                        style,
                        low,
                        low + (high - low) * sill,
                        bays,
                        clearance,
                        street,
                        portal.is_none() || row > 1,
                        row_seed,
                        trim_color,
                    );
                }
            }
            if length < 1.2 || party {
                continue;
            }
            let y = |v| low + (high - low) * v;
            let unit = (span[1] - span[0]) / bays as f32;
            for bay in 0..bays {
                let center = span[0] + (bay as f32 + 0.5) * unit;
                let door = street && row == 0 && (shopfronts || bay == bays / 2);
                let bottom = if door { 0.0 } else { sill };
                let (opening_width, opening_head) = if door {
                    if shopfronts {
                        (0.62, 0.82)
                    } else {
                        (0.34, 0.75)
                    }
                } else {
                    (width, head)
                };
                let half = unit * opening_width * 0.5;
                let inset = unit * 0.025;
                let opening = [center - half, center + half];
                face(
                    mesh,
                    [opening[0] - inset, opening[1] + inset],
                    [y((bottom - 0.035).max(0.0)), y(opening_head + 0.035)],
                    depth + 0.012,
                    shade(wall, trim),
                );
                let sample = detail::random(row_seed.wrapping_add(bay as u64 + 173));
                let shutter = near.is_some()
                    && !door
                    && (shopfronts || dressed.as_ref().unwrap().4)
                    && sample < 0.45;
                let fill = if door {
                    [0.17, 0.12, 0.09]
                } else if shutter {
                    detail::SHUTTERS[(detail::random(seed.wrapping_add(3289)) * 4.0) as usize]
                } else {
                    shade(
                        [0.105, 0.135, 0.15],
                        if near.is_some() {
                            0.7 + sample * 0.65
                        } else {
                            1.0
                        },
                    )
                };
                face(
                    mesh,
                    opening,
                    [y(bottom), y(opening_head)],
                    depth + 0.019,
                    fill,
                );
                if shutter {
                    let h = opening_head - bottom;
                    face(
                        mesh,
                        [center - half * 0.045, center + half * 0.045],
                        [y(bottom), y(opening_head)],
                        depth + 0.023,
                        shade(fill, 0.48),
                    );
                    for step in [0.25, 0.5, 0.75] {
                        let slat = bottom + step * h;
                        face(
                            mesh,
                            opening,
                            [y(slat), y(slat + h * 0.045)],
                            depth + 0.021,
                            shade(fill, 0.62),
                        );
                    }
                }
            }
        }
    }
}

#[pyfunction]
pub fn facade_vertices(
    py: Python<'_>,
    buildings: Vec<Building>,
) -> (Bound<'_, PyBytes>, Bound<'_, PyBytes>) {
    let mesh = py.detach(|| {
        let mut mesh = Mesh::default();
        for building in buildings {
            build(&mut mesh, building);
        }
        mesh
    });
    (
        PyBytes::new(py, &mesh.vertices),
        PyBytes::new(py, &mesh.indices),
    )
}
