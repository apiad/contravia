//! Convert prebuilt facade plans into colored triangles on a stream worker.

use pyo3::prelude::*;
use pyo3::types::PyBytes;

type Point = [f32; 3];
type Color = [f32; 3];
// Local endpoints, foundation heights, number of bays, street frontage.
type Side = ([f32; 2], [f32; 2], f32, f32, usize, bool);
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
);

struct Mesh(Vec<u8>);

impl Mesh {
    fn triangle(&mut self, points: [Point; 3], normal: Point, color: Color) {
        for point in points {
            for value in point.into_iter().chain(normal).chain(color) {
                self.0.extend_from_slice(&value.to_le_bytes());
            }
        }
    }

    fn quad(&mut self, [a, b, c, d]: [Point; 4], normal: Point, color: Color) {
        self.triangle([a, b, c], normal, color);
        self.triangle([a, c, d], normal, color);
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
    ) = building;
    for triangle in triangles.chunks_exact(3) {
        let point = |i: usize| [triangle[i][0], roof, triangle[i][1]];
        mesh.triangle([point(0), point(1), point(2)], [0.0, 1.0, 0.0], roof_color);
    }
    let floor = (roof - ground) / (storeys.saturating_sub(1).max(1) as f32);
    let [width, sill, head, trim] = aperture;
    for (a, b, foot_a, foot_b, bays, street) in sides {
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
        if foot_a < base || foot_b < base {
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
        for row in 0..storeys {
            let (low, high) = if row == 0 {
                (base, ground)
            } else {
                (
                    ground + (row - 1) as f32 * floor,
                    ground + row as f32 * floor,
                )
            };
            let band = if row == 0 { shade(wall, 0.9) } else { wall };
            face(mesh, [0.0, 1.0], [low, high], 0.0, band);
            if length < 1.2 {
                continue;
            }
            let y = |v| low + (high - low) * v;
            let unit = 1.0 / bays as f32;
            for bay in 0..bays {
                let center = (bay as f32 + 0.5) * unit;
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
                    0.012,
                    shade(wall, trim),
                );
                face(
                    mesh,
                    opening,
                    [y(bottom), y(opening_head)],
                    0.019,
                    if door {
                        [0.17, 0.12, 0.09]
                    } else {
                        [0.105, 0.135, 0.15]
                    },
                );
            }
        }
    }
}

#[pyfunction]
pub fn facade_vertices(py: Python<'_>, buildings: Vec<Building>) -> Bound<'_, PyBytes> {
    let vertices = py.detach(|| {
        let mut mesh = Mesh(Vec::new());
        for building in buildings {
            build(&mut mesh, building);
        }
        mesh.0
    });
    PyBytes::new(py, &vertices)
}
