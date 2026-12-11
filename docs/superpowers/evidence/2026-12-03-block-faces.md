# Block faces, pilot #173

Native 1440 x 900 captures of the Cuba pack with the closed ground-level block faces of
`contravia.stream.blocks` drawn over the streets. Face numbers and areas are the ones the module returned
for a 200 m x 200 m window; the images are review evidence, not a rendered layer.

Pack: `cuba-latest.osm.pbf` sha256 `3af3cc84e9159c0dbd467bb9f1623cfb341a04c12a76d2d31fc264ab9be411db`;
`streets.ctg` is CTG v4 with road rules 5, 434,066 edges and 337,568 nodes (772,952,064 bytes), and
`island.ctr` is 16,661,411 bytes. The street topology and rules did not change between the slice base
`4b559f0` and the integrated base this evidence was checked against.

| image | site | world (x, z) | faces | area |
| --- | --- | --- | ---: | ---: |
| `2026-12-03-block-faces-linea.png` | Línea y G, La Habana | (-3367, -655) | 11 | 91,825 m² |
| `2026-12-03-block-faces-linea-seam.png` | Línea y G, two adjacent level-0 tiles | x = -3400 | 12 / 11, 5 shared | 0.0 m² symmetric difference |
| `2026-12-03-block-faces-colon.png` | Colón, Matanzas | (149456, 45301) | 10 | 73,807 m² |
| `2026-12-03-block-faces-santa-clara.png` | Santa Clara, Villa Clara | (246587, 78780) | 9 | 73,753 m² |

The seam image draws the left request in blue and the right one in red; faces both requests return are
filled green and labelled with the shared identifier. The white line is the tile border.

The maximum overlap with ground-road triangles for one face is 0.32 m² at Línea y G,
0.38 m² in Colón (Matanzas) and 0.33 m² in Santa Clara. Summed over the faces, the corresponding
overlaps are 1.47, 1.58 and 1.52 m². All measured faces are valid and none double-own area.

A separate 200 m × 200 m query at the Cementerio de Colón in Havana (−3702.31, 1373.43)
returns 21 complete faces totalling 55,120.9 m². The maximum measured ground-road overlap
per face is 0.22 m² and the total is 2.21 m², with no invalid or double-owned face.
The city of Colón in the overlay above is a separate site.

The sidewalk audit still measures 2.2 m land-facing and 0 m median-facing on Paseo, zero sidewalk at Tapaste and A1, 30.263 m
shared across the sidewalk seam with a 1.8 x 10⁻⁸ m mismatch.
