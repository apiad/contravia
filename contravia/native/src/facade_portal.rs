//! The same portal outline supplies the streamed mesh and contact worker.
use pyo3::prelude::*;

pub const DEPTH: f32 = 3.5;
const END: f32 = 0.8;
const COLUMN: f32 = 0.55;

pub struct Portal {
    pub ends: [f32; 2],
    pub columns: Vec<[f32; 2]>,
}

impl Portal {
    pub fn new(length: f32, bays: usize) -> Self {
        let ends = [END, length - END];
        let first = ends[0] + COLUMN * 0.5;
        let last = ends[1] - COLUMN * 0.5;
        let columns = (0..=bays)
            .map(|k| {
                let center = first + (last - first) * k as f32 / bays as f32;
                [center - COLUMN * 0.5, center + COLUMN * 0.5]
            })
            .collect();
        Self { ends, columns }
    }

    pub const COLUMN_DEPTH: [f32; 2] = [-COLUMN * 1.1, -COLUMN * 0.1];
}

#[pyfunction]
pub fn portal_contact(length: f32, bays: usize) -> Vec<[[f32; 2]; 2]> {
    let portal = Portal::new(length, bays);
    let [a, b] = portal.ends;
    let mut walls = vec![
        [[0.0, 0.0], [a, 0.0]],
        [[b, 0.0], [length, 0.0]],
        [[a, 0.0], [a, -DEPTH]],
        [[a, -DEPTH], [b, -DEPTH]],
        [[b, -DEPTH], [b, 0.0]],
    ];
    let [near, far] = Portal::COLUMN_DEPTH;
    for [left, right] in portal.columns {
        walls.extend([
            [[left, near], [right, near]],
            [[right, near], [right, far]],
            [[right, far], [left, far]],
            [[left, far], [left, near]],
        ]);
    }
    walls
}
