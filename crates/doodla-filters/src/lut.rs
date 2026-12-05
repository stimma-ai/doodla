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
        let v: Vec<f32> = rest.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        if v.len() != 3 {
            return Err(Error::value(format!("lut: {what} needs three numbers")));
        }
        Ok([v[0], v[1], v[2]])
    };
    for (n, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.splitn(2, char::is_whitespace);
        let key = it.next().unwrap_or("");
        let rest = it.next().unwrap_or("").trim();
        match key.to_ascii_uppercase().as_str() {
            "TITLE" => {}
            "LUT_3D_SIZE" => {
                c.size3 = rest.parse().map_err(|_| Error::value(format!("lut: bad LUT_3D_SIZE on line {}", n + 1)))?
            }
            "LUT_1D_SIZE" => {
                c.size1 = rest.parse().map_err(|_| Error::value(format!("lut: bad LUT_1D_SIZE on line {}", n + 1)))?
            }
            "DOMAIN_MIN" => c.min = three(rest, "DOMAIN_MIN")?,
            "DOMAIN_MAX" => c.max = three(rest, "DOMAIN_MAX")?,
            "LUT_3D_INPUT_RANGE" | "LUT_1D_INPUT_RANGE" => {
                let v: Vec<f32> = rest.split_whitespace().filter_map(|t| t.parse().ok()).collect();
                if v.len() == 2 {
                    c.min = [v[0]; 3];
                    c.max = [v[1]; 3];
                }
            }
            _ => {
                let v: Vec<f32> = line
                    .split_whitespace()
                    .map(|t| t.parse::<f32>())
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|_| {
                        Error::value(format!("lut: line {} is neither a keyword nor three numbers: '{line}'", n + 1))
                    })?;
                if v.len() != 3 {
                    return Err(Error::value(format!("lut: line {} should hold three numbers", n + 1)));
                }
                c.data.push([v[0], v[1], v[2]]);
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
        let u: [f32; 3] = std::array::from_fn(|k| {
            let span = self.max[k] - self.min[k];
            if span > 0.0 { ((rgb[k] - self.min[k]) / span).clamp(0.0, 1.0) } else { 0.0 }
        });
        if self.size3 > 0 { self.tetra(u) } else { self.one_d(u) }
    }

    fn one_d(&self, u: [f32; 3]) -> [f32; 3] {
        let n = self.size1 - 1;
        std::array::from_fn(|k| {
            let f = u[k] * n as f32;
            let i = (f as usize).min(n - 1);
            let t = f - i as f32;
            self.data[i][k] + (self.data[i + 1][k] - self.data[i][k]) * t
        })
    }

    /// Tetrahedral interpolation: the unit cell is split into six tetrahedra along
    /// its main diagonal; each lookup blends four corners, which keeps grays gray.
    fn tetra(&self, u: [f32; 3]) -> [f32; 3] {
        let n = self.size3;
        let m = (n - 1) as f32;
        let f = [u[0] * m, u[1] * m, u[2] * m];
        let i0: [usize; 3] = std::array::from_fn(|k| (f[k] as usize).min(n - 2));
        let t: [f32; 3] = std::array::from_fn(|k| f[k] - i0[k] as f32);
        let at = |dr: usize, dg: usize, db: usize| self.data[(i0[2] + db) * n * n + (i0[1] + dg) * n + i0[0] + dr];
        let (r, g, b) = (t[0], t[1], t[2]);
        let c000 = at(0, 0, 0);
        let c111 = at(1, 1, 1);
        // Corners visited from 000 to 111 in decreasing order of the fractions.
        let (w0, c1, w1, c2, w2, w3) = if r > g {
            if g > b {
                (1.0 - r, at(1, 0, 0), r - g, at(1, 1, 0), g - b, b)
            } else if r > b {
                (1.0 - r, at(1, 0, 0), r - b, at(1, 0, 1), b - g, g)
            } else {
                (1.0 - b, at(0, 0, 1), b - r, at(1, 0, 1), r - g, g)
            }
        } else if b > g {
            (1.0 - b, at(0, 0, 1), b - g, at(0, 1, 1), g - r, r)
        } else if b > r {
            (1.0 - g, at(0, 1, 0), g - b, at(0, 1, 1), b - r, r)
        } else {
            (1.0 - g, at(0, 1, 0), g - r, at(1, 1, 0), r - b, b)
        };
        std::array::from_fn(|k| w0 * c000[k] + w1 * c1[k] + w2 * c2[k] + w3 * c111[k])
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
    map_rgb(ctx.layer()?, |c| cube.apply(c));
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
