//! Close facade dressing in the building mesh batch.
use super::facade::{Color, Edge, Mesh, Side};

pub type Style = (
    Option<[f32; 2]>,
    Option<[f32; 2]>,
    u8,
    bool,
    [usize; 2],
    bool,
);
const IRON: Color = [0.07, 0.07, 0.08];
const TANKS: [Color; 3] = [[0.10, 0.12, 0.17], [0.62, 0.62, 0.60], [0.15, 0.15, 0.16]];
pub const SHUTTERS: [Color; 4] = [
    [0.05, 0.19, 0.09],
    [0.04, 0.11, 0.24],
    [0.17, 0.08, 0.03],
    [0.55, 0.55, 0.50],
];

pub fn random(seed: u64) -> f32 {
    let n = (seed ^ (seed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let n = (n ^ (n >> 27)).wrapping_mul(0x94d049bb133111eb);
    (n >> 40) as f32 / 16_777_216.0
}

pub fn trim(wall: Color) -> Color {
    std::array::from_fn(|i| wall[i] * 0.3 + [0.93, 0.90, 0.82][i] * 0.7)
}

fn balcony(
    mesh: &mut Mesh,
    edge: &Edge,
    u: [f32; 2],
    y: f32,
    depth: f32,
    bars: usize,
    color: Color,
) {
    edge.block(mesh, u, [y - 0.15, y], [0.0, depth], color, false);
    let rail = [depth - 0.07, depth - 0.01];
    edge.block(mesh, u, [y + 0.95, y + 1.0], rail, IRON, false);
    for k in 0..=bars {
        let x = u[0] + (u[1] - u[0] - 0.05) * k as f32 / bars as f32;
        // Two perpendicular faces keep the ironwork legible from either approach.
        edge.face(mesh, [x, x + 0.05], [y, y + 0.95], rail[0], IRON);
        edge.reveal(mesh, x, rail, [y, y + 0.95], true, IRON);
    }
}

pub fn roof_trim(
    mesh: &mut Mesh,
    edge: &Edge,
    style: &Style,
    roof: f32,
    top: f32,
    depth: f32,
    color: Color,
) {
    let u = [0.04, edge.length - 0.04];
    if let Some([out, h]) = style.1 {
        if depth >= out {
            edge.block(mesh, u, [roof - h, roof], [0.0, out], color, false);
        }
    }
    if style.5 && top > roof && depth >= 0.16 {
        edge.block(mesh, u, [top - 0.10, top], [-0.08, 0.16], color, true);
    }
}

pub fn floor_trim(
    mesh: &mut Mesh,
    edge: &Edge,
    style: &Style,
    y: f32,
    sill: f32,
    bays: usize,
    depth: f32,
    street: bool,
    balcony_allowed: bool,
    seed: u64,
    color: Color,
) {
    if let Some([out, h]) = style.0 {
        if depth >= out {
            edge.block(
                mesh,
                [0.04, edge.length - 0.04],
                [y, y + h],
                [0.0, out],
                color,
                false,
            );
        }
    }
    if !street {
        return;
    }
    let unit = edge.length / bays as f32;
    if style.2 == 2 && depth >= 0.9 {
        balcony(
            mesh,
            edge,
            [0.04, edge.length - 0.04],
            y,
            0.9,
            bays * 4,
            color,
        );
    }
    for k in 0..bays {
        let center = unit * (k as f32 + 0.5);
        if style.2 == 1
            && balcony_allowed
            && depth >= 0.8
            && random(seed.wrapping_add(k as u64)) < 0.7
        {
            balcony(
                mesh,
                edge,
                [center - unit * 0.36, center + unit * 0.36],
                y,
                0.8,
                4,
                color,
            );
        }
        if style.3 && depth >= 0.16 {
            edge.block(
                mesh,
                [center - unit * 0.3, center + unit * 0.3],
                [sill - 0.08, sill],
                [0.0, 0.16],
                color,
                false,
            );
        }
    }
}

fn cross(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn distance_sq(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let q = [p[0] - a[0], p[1] - a[1]];
    let t = ((d[0] * q[0] + d[1] * q[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-8)).clamp(0.0, 1.0);
    (q[0] - t * d[0]).powi(2) + (q[1] - t * d[1]).powi(2)
}

pub fn tanks(
    mesh: &mut Mesh,
    roof: f32,
    triangles: &[[f32; 2]],
    sides: &[Side],
    count: [usize; 2],
    seed: u64,
) {
    if count[1] == 0 || triangles.is_empty() {
        return;
    }
    let area: f32 = triangles
        .chunks_exact(3)
        .map(|t| cross(t[0], t[1], t[2]).abs() * 0.5)
        .sum();
    if area < 30.0 {
        return;
    }
    let mut low = [f32::INFINITY; 2];
    let mut high = [f32::NEG_INFINITY; 2];
    for p in triangles {
        for axis in 0..2 {
            low[axis] = low[axis].min(p[axis]);
            high[axis] = high[axis].max(p[axis]);
        }
    }
    let sample = |i| random(seed.wrapping_add(i));
    let target = if area > 120.0 {
        count[0] + (sample(0) * (count[1] - count[0] + 1) as f32) as usize
    } else {
        count[0]
    };
    let mut placed = Vec::new();
    for attempt in 0..(12 * target) as u64 {
        let i = 1 + attempt * 5;
        let p = std::array::from_fn(|axis| {
            low[axis] + (high[axis] - low[axis]) * sample(i + axis as u64)
        });
        if placed.iter().any(|q| distance_sq(p, *q, *q) < 2.2 * 2.2)
            || sides
                .iter()
                .any(|side| distance_sq(p, side.0, side.1) < 1.5 * 1.5)
            || !triangles.chunks_exact(3).any(|t| {
                let signs = [
                    cross(t[0], t[1], p),
                    cross(t[1], t[2], p),
                    cross(t[2], t[0], p),
                ];
                signs.iter().all(|&s| s >= 0.0) || signs.iter().all(|&s| s <= 0.0)
            })
        {
            continue;
        }
        let r = 0.55 + 0.30 * sample(i + 2);
        let height = 1.0 + 0.5 * sample(i + 3);
        let color = TANKS[(3.0 * sample(i + 4)) as usize];
        let support = Edge::new([p[0] - r * 0.65, p[1]], [p[0] + r * 0.65, p[1]]);
        support.block(
            mesh,
            [0.0, support.length],
            [roof, roof + 0.45],
            [-r * 0.65, r * 0.65],
            [0.45, 0.45, 0.44],
            true,
        );
        let y = roof + 0.45;
        let top = y + height;
        for k in 0..8 {
            let at = |k| {
                let angle = -(k as f32) * std::f32::consts::TAU / 8.0;
                [p[0] + r * angle.cos(), p[1] + r * angle.sin()]
            };
            let edge = Edge::new(at(k), at(k + 1));
            edge.face(mesh, [0.0, edge.length], [y, top], 0.0, color);
            mesh.triangle(
                [
                    edge.point(0.0, top, 0.0),
                    edge.point(edge.length, top, 0.0),
                    [p[0], top, p[1]],
                ],
                [0.0, 1.0, 0.0],
                color,
            );
        }
        placed.push(p);
        if placed.len() == target {
            break;
        }
    }
}
