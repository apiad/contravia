# Block faces, pilot #173

Native 1440 x 900 captures of the Cuba pack with the closed ground-level block faces of
`contravia.stream.blocks` drawn over the streets. Face numbers and areas are the ones the module returned
for a 200 m x 200 m window; the images are review evidence, not a rendered layer.

| image | site | world (x, z) | faces | area |
| --- | --- | --- | ---: | ---: |
| `2026-12-03-block-faces-linea.png` | Línea y G, La Habana | (-3367, -655) | 11 | 91,825 m² |
| `2026-12-03-block-faces-linea-seam.png` | Línea y G, two adjacent level-0 tiles | x = -3400 | 12 / 11, 5 shared | 0.0 m² symmetric difference |
| `2026-12-03-block-faces-colon.png` | Colón, Matanzas | (149456, 45301) | 10 | 73,807 m² |
| `2026-12-03-block-faces-santa-clara.png` | Santa Clara, Villa Clara | (246587, 78780) | 9 | 73,753 m² |

The seam image draws the left request in blue and the right one in red; faces both requests return are
filled green and labelled with the shared identifier. The white line is the tile border.

For the same windows the union of ground-level road triangles overlaps the faces by at most 0.4 m² in
total (shared-edge rounding), with no double ownership and no invalid face. The #196 sidewalk audit is
unchanged: 2.2 m land-facing and 0 m median-facing on Paseo, zero sidewalk at Tapaste and A1, 30.263 m
shared across the sidewalk seam with a 1.8 x 10⁻⁸ m mismatch.
