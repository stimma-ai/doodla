//! Knotwork from a grid of cells.
//!
//! Take any set of square cells. Every cell edge between two cells is a crossing
//! point, every edge on the outside of the set is a wall, and any inner edge can be
//! made a wall too (a break). Inside each cell the four edge midpoints are joined
//! corner to corner, so strands run diagonally from midpoint to midpoint. At a
//! crossing a strand goes straight on; at a wall it turns back into the cell it came
//! from, bending around the wall. The strands that result are the lines of a
//! Celtic knot (the medial graph of the cells); interlacing them alternately gives
//! the knotwork. No breaks gives plaitwork; breaks make the loops and turns of
//! knots; a ring of cells gives a frame.

use crate::common::rand;

/// What happens at an inner edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// Strands cross.
    Cross,
    /// A wall along the edge: strands turn back.
    Wall,
    /// A wall across the edge: strands turn the other way.
    Across,
}

/// The cells of a knot and its breaks.
pub struct Grid {
    /// Cells across.
    pub nx: usize,
    /// Cells down.
    pub ny: usize,
    /// Which cells are part of the knot.
    pub cells: Vec<bool>,
    /// Horizontal edges: `(nx) x (ny + 1)`; edge `(i, j)` is the top of cell `(i, j)`.
    pub h: Vec<Edge>,
    /// Vertical edges: `(nx + 1) x (ny)`; edge `(i, j)` is the left of cell `(i, j)`.
    pub v: Vec<Edge>,
}

impl Grid {
    /// All cells in, no breaks.
    pub fn full(nx: usize, ny: usize) -> Self {
        Grid {
            nx,
            ny,
            cells: vec![true; nx * ny],
            h: vec![Edge::Cross; nx * (ny + 1)],
            v: vec![Edge::Cross; (nx + 1) * ny],
        }
    }

    fn cell(&self, i: i64, j: i64) -> bool {
        i >= 0
            && j >= 0
            && (i as usize) < self.nx
            && (j as usize) < self.ny
            && self.cells[j as usize * self.nx + i as usize]
    }

    /// A ring `band` cells wide around the edge of the grid.
    pub fn ring(nx: usize, ny: usize, band: usize) -> Self {
        let mut g = Grid::full(nx, ny);
        for j in 0..ny {
            for i in 0..nx {
                let inner = i >= band && j >= band && i + band < nx && j + band < ny;
                g.cells[j * nx + i] = !inner;
            }
        }
        g
    }
}

/// Medial vertices: one per edge that touches a cell.
#[derive(Clone, Copy, Debug)]
struct Vert {
    /// Midpoint in cell units.
    x: f64,
    y: f64,
    /// Horizontal edge (true) or vertical.
    horiz: bool,
    /// How strands pass here.
    kind: Edge,
}

/// Ports: NE, NW, SE, SW as (dx, dy) signs.
const PORTS: [(i32, i32); 4] = [(1, -1), (-1, -1), (1, 1), (-1, 1)];

fn port_index(dx: i32, dy: i32) -> usize {
    PORTS.iter().position(|&p| p == (dx, dy)).unwrap()
}

/// The strands of the knot as closed polylines in cell units (a cell is 1 x 1, the
/// grid's top-left corner at the origin). `turn` is how far a strand swings into a
/// cell as it turns at a wall (0.2 to 0.35 look right); `samples` points per step.
pub fn strands(g: &Grid, turn: f64, samples: usize) -> Vec<Vec<[f64; 2]>> {
    // Vertices.
    let mut verts: Vec<Vert> = Vec::new();
    let mut hid = vec![usize::MAX; g.nx * (g.ny + 1)];
    let mut vid = vec![usize::MAX; (g.nx + 1) * g.ny];
    for j in 0..=g.ny {
        for i in 0..g.nx {
            let (a, b) = (g.cell(i as i64, j as i64 - 1), g.cell(i as i64, j as i64));
            if a || b {
                let kind = if a && b { g.h[j * g.nx + i] } else { Edge::Wall };
                hid[j * g.nx + i] = verts.len();
                verts.push(Vert { x: i as f64 + 0.5, y: j as f64, horiz: true, kind });
            }
        }
    }
    for j in 0..g.ny {
        for i in 0..=g.nx {
            let (a, b) = (g.cell(i as i64 - 1, j as i64), g.cell(i as i64, j as i64));
            if a || b {
                let kind = if a && b { g.v[j * (g.nx + 1) + i] } else { Edge::Wall };
                vid[j * (g.nx + 1) + i] = verts.len();
                verts.push(Vert { x: i as f64, y: j as f64 + 0.5, horiz: false, kind });
            }
        }
    }
    // Links inside each cell: top-right, right-bottom, bottom-left, left-top. Each
    // vertex port points at the vertex across that link.
    let nv = verts.len();
    let mut link: Vec<[usize; 4]> = vec![[usize::MAX; 4]; nv];
    for j in 0..g.ny {
        for i in 0..g.nx {
            if !g.cells[j * g.nx + i] {
                continue;
            }
            let t = hid[j * g.nx + i];
            let b = hid[(j + 1) * g.nx + i];
            let l = vid[j * (g.nx + 1) + i];
            let r = vid[j * (g.nx + 1) + i + 1];
            for (p, q) in [(t, r), (r, b), (b, l), (l, t)] {
                let (vp, vq) = (verts[p], verts[q]);
                let dx = (vq.x - vp.x).signum() as i32;
                let dy = (vq.y - vp.y).signum() as i32;
                link[p][port_index(dx, dy)] = q;
                link[q][port_index(-dx, -dy)] = p;
            }
        }
    }
    // Where a strand arriving through `port` leaves.
    let out_port = |v: &Vert, port: usize| -> usize {
        let (dx, dy) = PORTS[port];
        let (ox, oy) = match (v.kind, v.horiz) {
            (Edge::Cross, _) => (-dx, -dy),
            // A wall along a horizontal edge bounces y; along a vertical edge, x.
            (Edge::Wall, true) | (Edge::Across, false) => (-dx, dy),
            (Edge::Wall, false) | (Edge::Across, true) => (dx, -dy),
        };
        port_index(ox, oy)
    };
    // Walk every link once. A traversal arrives at vertex `v` through `port`.
    let mut used = vec![[false; 4]; nv];
    let mut out = Vec::new();
    for v0 in 0..nv {
        for p0 in 0..4 {
            if used[v0][p0] || link[v0][p0] == usize::MAX {
                continue;
            }
            // Events: each vertex passed, with the port in and the port out.
            let mut events: Vec<(usize, usize, usize)> = Vec::new();
            let (mut v, mut p) = (v0, p0); // leaving v through port p
            loop {
                used[v][p] = true;
                let w = link[v][p];
                let (dx, dy) = PORTS[p];
                let pin = port_index(-dx, -dy);
                used[w][pin] = true;
                let pout = out_port(&verts[w], pin);
                events.push((w, pin, pout));
                if link[w][pout] == usize::MAX {
                    break;
                }
                v = w;
                p = pout;
                if v == v0 && p == p0 {
                    break;
                }
                if events.len() > 4 * nv + 8 {
                    break;
                }
            }
            out.push(curve(&verts, &events, turn, samples));
        }
    }
    out
}

/// Where a strand passes a vertex, and its direction there.
fn pass(v: &Vert, pin: usize, pout: usize, turn: f64) -> ([f64; 2], [f64; 2]) {
    let (ix, iy) = PORTS[pin];
    let (ox, oy) = PORTS[pout];
    // Travel direction: from the in port to the out port.
    let d = [(ox - ix) as f64, (oy - iy) as f64];
    let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
    let t = [d[0] / len, d[1] / len];
    if v.kind == Edge::Cross {
        return ([v.x, v.y], t);
    }
    // Turning: swing into the side both ports share.
    let side = [(ix + ox) as f64 * 0.5, (iy + oy) as f64 * 0.5];
    ([v.x + side[0] * turn, v.y + side[1] * turn], t)
}

/// A smooth closed curve through the events.
fn curve(verts: &[Vert], events: &[(usize, usize, usize)], turn: f64, samples: usize) -> Vec<[f64; 2]> {
    let n = events.len();
    let pts: Vec<([f64; 2], [f64; 2])> =
        events.iter().map(|&(v, pin, pout)| pass(&verts[v], pin, pout, turn)).collect();
    let mut out = Vec::with_capacity(n * samples);
    for k in 0..n {
        let (p0, t0) = pts[k];
        let (p3, t3) = pts[(k + 1) % n];
        let d = ((p3[0] - p0[0]).powi(2) + (p3[1] - p0[1]).powi(2)).sqrt();
        let h = d * 0.42;
        let p1 = [p0[0] + t0[0] * h, p0[1] + t0[1] * h];
        let p2 = [p3[0] - t3[0] * h, p3[1] - t3[1] * h];
        for s in 0..samples {
            let u = s as f64 / samples as f64;
            let a = (1.0 - u).powi(3);
            let b = 3.0 * u * (1.0 - u).powi(2);
            let c = 3.0 * u * u * (1.0 - u);
            let e = u.powi(3);
            out.push([a * p0[0] + b * p1[0] + c * p2[0] + e * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + e * p3[1]]);
        }
    }
    out
}

/// Breaks for a pattern: `knot` places walls at random with four-fold mirror
/// symmetry, `chain` makes a chain of linked rings, `plait` none.
pub fn breaks(g: &mut Grid, pattern: &str, density: f64, seed: u64) {
    let (nx, ny) = (g.nx, g.ny);
    match pattern {
        "knot" => {
            // Decide for the top-left quarter and mirror.
            for j in 1..ny {
                for i in 0..nx {
                    let (mi, mj) = (i.min(nx - 1 - i), j.min(ny - j));
                    let r = rand(seed, (mj * 1000 + mi) as u64, 1);
                    if r < density && (i + j) % 2 == 0 {
                        g.h[j * nx + i] = Edge::Wall;
                    }
                }
            }
            for j in 0..ny {
                for i in 1..nx {
                    let (mi, mj) = (i.min(nx - i), j.min(ny - 1 - j));
                    let r = rand(seed, (mj * 1000 + mi) as u64, 2);
                    if r < density && (i + j) % 2 == 0 {
                        g.v[j * (nx + 1) + i] = Edge::Wall;
                    }
                }
            }
        }
        "chain" => {
            for j in 0..ny {
                for i in 1..nx {
                    if i % 2 == 0 && (j % 2 == 0) {
                        g.v[j * (nx + 1) + i] = Edge::Wall;
                    }
                }
            }
            for j in 1..ny {
                for i in 0..nx {
                    if i % 2 == 1 && j % 2 == 0 {
                        g.h[j * nx + i] = Edge::Wall;
                    }
                }
            }
        }
        "ring" => {
            // A frame: walls across the band at intervals make it a chain of knots.
            let step = (density * 10.0).round().max(2.0) as usize;
            for j in 0..ny {
                for i in 1..nx {
                    if i % step == 0 && (j == 0 || j == ny - 1) {
                        g.v[j * (nx + 1) + i] = Edge::Wall;
                    }
                }
            }
            for j in 1..ny {
                for i in 0..nx {
                    if j % step == 0 && (i == 0 || i == nx - 1) {
                        g.h[j * nx + i] = Edge::Wall;
                    }
                }
            }
        }
        _ => {}
    }
}
