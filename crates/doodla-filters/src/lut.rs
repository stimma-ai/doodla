//! Color lookup tables in the `.cube` text format: 3D tables with tetrahedral
//! interpolation and 1D (per-channel) tables, with optional input domains.

use crate::util::map_rgb;
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::{Error, Result};

/// Adds the lut op.
pub fn register(reg: &mut Registry) {
    reg.add(LUT);
}

/// A parsed `.cube` table.
#[derive(Clone, Debug, PartialEq)]
pub struct Cube {
    /// Entries per side of a 3D table, or 0.
    pub size3: usize,
    /// Entries of a 1D table, or 0.
    pub size1: usize,
    /// Input domain minimum per channel.
    pub min: [f32; 3],
    /// Input domain maximum per channel.
    pub max: [f32; 3],
    /// RGB entries; for 3D, red varies fastest, then green, then blue.
    pub data: Vec<[f32; 3]>,
}

/// Parses `.cube` text.
pub fn parse_cube(text: &str) -> Result<Cube> {
    let mut c = Cube { size3: 0, size1: 0, min: [0.0; 3], max: [1.0; 3], data: Vec::new() };
    let three = |rest: &str, what: &str| -> Result<[f32; 3]> {
        let mut it = rest.split_whitespace();
        let (Some(a), Some(b), Some(d), None) = (it.next(), it.next(), it.next(), it.next()) else {
            return Err(Error::value(format!("lut: {what} needs three numbers")));
        };
        let (Ok(a), Ok(b), Ok(d)) = (a.parse::<f32>(), b.parse::<f32>(), d.parse::<f32>()) else {
            return Err(Error::value(format!("lut: {what} needs three numbers")));
        };
        Ok([a, b, d])
    };
    for (n, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let first = line.as_bytes()[0];
        if first.is_ascii_digit() || first == b'-' || first == b'+' || first == b'.' {
            let mut it = line.split_whitespace();
            let (Some(a), Some(b), Some(d), None) = (it.next(), it.next(), it.next(), it.next()) else {
                return Err(Error::value(format!("lut: line {} should hold three numbers", n + 1)));
            };
            let (Ok(a), Ok(b), Ok(d)) = (a.parse::<f32>(), b.parse::<f32>(), d.parse::<f32>()) else {
                return Err(Error::value(format!(
                    "lut: line {} is neither a keyword nor three numbers: '{line}'",
                    n + 1
                )));
            };
            c.data.push([a, b, d]);
            continue;
        }
        let mut it = line.splitn(2, char::is_whitespace);
        let key = it.next().unwrap_or("");
        let rest = it.next().unwrap_or("").trim();
        match key.to_ascii_uppercase().as_str() {
            "TITLE" => {}
            "LUT_3D_SIZE" => {
                c.size3 = rest.parse().map_err(|_| Error::value(format!("lut: bad LUT_3D_SIZE on line {}", n + 1)))?;
                if c.size3 >= 2 && c.size3 <= 256 {
                    c.data.reserve(c.size3 * c.size3 * c.size3);
                }
            }
            "LUT_1D_SIZE" => {
                c.size1 = rest.parse().map_err(|_| Error::value(format!("lut: bad LUT_1D_SIZE on line {}", n + 1)))?;
                if c.size1 >= 2 && c.size1 <= 65536 {
                    c.data.reserve(c.size1);
                }
            }
            "DOMAIN_MIN" => c.min = three(rest, "DOMAIN_MIN")?,
            "DOMAIN_MAX" => c.max = three(rest, "DOMAIN_MAX")?,
            "LUT_3D_INPUT_RANGE" | "LUT_1D_INPUT_RANGE" => {
                let mut vit = rest.split_whitespace();
                if let (Some(a), Some(b), None) = (vit.next(), vit.next(), vit.next()) {
                    if let (Ok(a), Ok(b)) = (a.parse::<f32>(), b.parse::<f32>()) {
                        c.min = [a; 3];
                        c.max = [b; 3];
                    }
                }
            }
            _ => {
                return Err(Error::value(format!(
                    "lut: line {} is neither a keyword nor three numbers: '{line}'",
                    n + 1
                )));
            }
        }
    }
    if c.size3 == 0 && c.size1 == 0 {
        return Err(Error::value(
            "lut: the text has no LUT_3D_SIZE or LUT_1D_SIZE line; pass the contents of a .cube file",
        ));
    }
    let want = if c.size3 > 0 { c.size3.pow(3) } else { c.size1 };
    if c.size3 == 1 || c.size1 == 1 {
        return Err(Error::value("lut: a table needs at least two entries per side"));
    }
    if c.data.len() != want {
        return Err(Error::value(format!("lut: expected {want} entries, found {}", c.data.len())));
    }
    Ok(c)
}

impl Cube {
    /// Looks up an encoded color.
    #[inline]
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let u = [
            if self.max[0] > self.min[0] { ((rgb[0] - self.min[0]) / (self.max[0] - self.min[0])).clamp(0.0, 1.0) } else { 0.0 },
            if self.max[1] > self.min[1] { ((rgb[1] - self.min[1]) / (self.max[1] - self.min[1])).clamp(0.0, 1.0) } else { 0.0 },
            if self.max[2] > self.min[2] { ((rgb[2] - self.min[2]) / (self.max[2] - self.min[2])).clamp(0.0, 1.0) } else { 0.0 },
        ];
        if self.size3 > 0 { self.tetra(u) } else { self.one_d(u) }
    }

    #[inline]
    fn one_d(&self, u: [f32; 3]) -> [f32; 3] {
        let n = self.size1 - 1;
        let nf = n as f32;
        let lookup = |x: f32, k: usize| -> f32 {
            let f = x * nf;
            let i = (f as usize).min(n - 1);
            let t = f - i as f32;
            self.data[i][k] + (self.data[i + 1][k] - self.data[i][k]) * t
        };
        [lookup(u[0], 0), lookup(u[1], 1), lookup(u[2], 2)]
    }

    /// Tetrahedral interpolation: the unit cell is split into six tetrahedra along
    /// its main diagonal; each lookup blends four corners, which keeps grays gray.
    #[inline]
    fn tetra(&self, u: [f32; 3]) -> [f32; 3] {
        let n = self.size3;
        let n2 = n * n;
        let m = (n - 1) as f32;
        let fr = u[0] * m;
        let fg = u[1] * m;
        let fb = u[2] * m;
        let ir = (fr as usize).min(n - 2);
        let ig = (fg as usize).min(n - 2);
        let ib = (fb as usize).min(n - 2);
        let r = fr - ir as f32;
        let g = fg - ig as f32;
        let b = fb - ib as f32;
        let base = ib * n2 + ig * n + ir;
        let d = &self.data;
        let c000 = d[base];
        let c111 = d[base + n2 + n + 1];
        // Corners visited from 000 to 111 in decreasing order of the fractions.
        let (w0, c1, w1, c2, w2, w3) = if r > g {
            if g > b {
                (1.0 - r, d[base + 1], r - g, d[base + n + 1], g - b, b)
            } else if r > b {
                (1.0 - r, d[base + 1], r - b, d[base + n2 + 1], b - g, g)
            } else {
                (1.0 - b, d[base + n2], b - r, d[base + n2 + 1], r - g, g)
            }
        } else if b > g {
            (1.0 - b, d[base + n2], b - g, d[base + n2 + n], g - r, r)
        } else if b > r {
            (1.0 - g, d[base + n], g - b, d[base + n2 + n], b - r, r)
        } else {
            (1.0 - g, d[base + n], g - r, d[base + n + 1], r - b, b)
        };
        [
            w0 * c000[0] + w1 * c1[0] + w2 * c2[0] + w3 * c111[0],
            w0 * c000[1] + w1 * c1[1] + w2 * c2[1] + w3 * c111[1],
            w0 * c000[2] + w1 * c1[2] + w2 * c2[2] + w3 * c111[2],
        ]
    }
}

/// Apply a `.cube` lookup table.
pub const LUT: OpSpec = OpSpec {
    name: "lut",
    family: "filters",
    kind: OpKind::Filter,
    doc: "Applies a color lookup table in the .cube format (a film look, a grade): pass the file's path or its text. 3D tables use tetrahedral interpolation.",
    params: &[ParamSpec::str("cube", "").required().doc("Path to a .cube file, or the text of one.")],
    run: lut,
};

fn lut(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let cube = parse_cube(p.s("cube"))?;
    let inv = [
        if cube.max[0] > cube.min[0] { 1.0 / (cube.max[0] - cube.min[0]) } else { 0.0 },
        if cube.max[1] > cube.min[1] { 1.0 / (cube.max[1] - cube.min[1]) } else { 0.0 },
        if cube.max[2] > cube.min[2] { 1.0 / (cube.max[2] - cube.min[2]) } else { 0.0 },
    ];
    let min = cube.min;
    if cube.size3 > 0 {
        map_rgb(ctx.layer()?, |c| {
            let u = [
                ((c[0] - min[0]) * inv[0]).clamp(0.0, 1.0),
                ((c[1] - min[1]) * inv[1]).clamp(0.0, 1.0),
                ((c[2] - min[2]) * inv[2]).clamp(0.0, 1.0),
            ];
            cube.tetra(u)
        });
    } else {
        map_rgb(ctx.layer()?, |c| {
            let u = [
                ((c[0] - min[0]) * inv[0]).clamp(0.0, 1.0),
                ((c[1] - min[1]) * inv[1]).clamp(0.0, 1.0),
                ((c[2] - min[2]) * inv[2]).clamp(0.0, 1.0),
            ];
            cube.one_d(u)
        });
    }
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(n: usize) -> String {
        let mut s = format!("TITLE \"id\"\nLUT_3D_SIZE {n}\n");
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let k = (n - 1) as f32;
                    s += &format!("{} {} {}\n", r as f32 / k, g as f32 / k, b as f32 / k);
                }
            }
        }
        s
    }

    #[test]
    fn identity_cube_is_exact() {
        let c = parse_cube(&identity(5)).unwrap();
        for rgb in [[0.1, 0.5, 0.9], [0.33, 0.33, 0.33], [1.0, 0.0, 0.7]] {
            let o = c.apply(rgb);
            for k in 0..3 {
                assert!((o[k] - rgb[k]).abs() < 1e-5, "{rgb:?} -> {o:?}");
            }
        }
    }

    #[test]
    fn one_d_and_errors() {
        let c = parse_cube("LUT_1D_SIZE 2\n0 0 0\n0.5 1 1\n").unwrap();
        assert_eq!(c.apply([1.0, 0.5, 0.0]), [0.5, 0.5, 0.0]);
        assert!(parse_cube("hello").unwrap_err().message.contains("neither"));
        assert!(parse_cube("LUT_3D_SIZE 2\n0 0 0\n").unwrap_err().message.contains("expected 8"));
    }
}
