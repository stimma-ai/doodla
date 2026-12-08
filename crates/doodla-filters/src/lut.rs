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
    /// A 1D shaper that runs before a 3D table (a file with both sizes): its entries
    /// and its own input domain. Its output is in the 3D table's input domain.
    pub shaper: Option<Shaper>,
}

/// A per-channel 1D table applied before a 3D table.
#[derive(Clone, Debug, PartialEq)]
pub struct Shaper {
    /// Input domain minimum per channel.
    pub min: [f32; 3],
    /// Input domain maximum per channel.
    pub max: [f32; 3],
    /// The entries.
    pub data: Vec<[f32; 3]>,
}

/// Largest 3D table side accepted.
const MAX_3D: usize = 256;
/// Largest 1D table accepted.
const MAX_1D: usize = 65536;

/// Parses `.cube` text.
pub fn parse_cube(text: &str) -> Result<Cube> {
    let mut c = Cube { size3: 0, size1: 0, min: [0.0; 3], max: [1.0; 3], data: Vec::new(), shaper: None };
    // Separate input ranges for the 1D and 3D stages of a file that has both.
    let mut range1: Option<([f32; 3], [f32; 3])> = None;
    let mut range3: Option<([f32; 3], [f32; 3])> = None;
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
            if !(a.is_finite() && b.is_finite() && d.is_finite()) {
                return Err(Error::value(format!("lut: line {} holds a value that is not a finite number", n + 1)));
            }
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
                if c.size3 > MAX_3D {
                    return Err(Error::value(format!("lut: LUT_3D_SIZE {} is larger than {MAX_3D}", c.size3)));
                }
            }
            "LUT_1D_SIZE" => {
                c.size1 = rest.parse().map_err(|_| Error::value(format!("lut: bad LUT_1D_SIZE on line {}", n + 1)))?;
                if c.size1 > MAX_1D {
                    return Err(Error::value(format!("lut: LUT_1D_SIZE {} is larger than {MAX_1D}", c.size1)));
                }
            }
            "DOMAIN_MIN" => c.min = three(rest, "DOMAIN_MIN")?,
            "DOMAIN_MAX" => c.max = three(rest, "DOMAIN_MAX")?,
            "LUT_3D_INPUT_RANGE" | "LUT_1D_INPUT_RANGE" => {
                let mut vit = rest.split_whitespace();
                let (Some(a), Some(b), None) = (vit.next(), vit.next(), vit.next()) else {
                    return Err(Error::value(format!("lut: {key} on line {} needs two numbers", n + 1)));
                };
                let (Ok(a), Ok(b)) = (a.parse::<f32>(), b.parse::<f32>()) else {
                    return Err(Error::value(format!("lut: {key} on line {} needs two numbers", n + 1)));
                };
                let r = Some(([a; 3], [b; 3]));
                if key.eq_ignore_ascii_case("LUT_1D_INPUT_RANGE") {
                    range1 = r;
                } else {
                    range3 = r;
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
    if c.size3 == 1 || c.size1 == 1 {
        return Err(Error::value("lut: a table needs at least two entries per side"));
    }
    if !(c.min.iter().chain(&c.max).all(|v| v.is_finite())) {
        return Err(Error::value("lut: the domain must be finite numbers"));
    }
    // Sizes are bounded above, so these cannot overflow.
    let n3 = c.size3.pow(3);
    let want = n3 + c.size1;
    if c.data.len() != want {
        return Err(Error::value(format!("lut: expected {want} entries, found {}", c.data.len())));
    }
    if c.size3 > 0 && c.size1 > 0 {
        // A 1D shaper (listed first) feeds the 3D table.
        let (smin, smax) = range1.unwrap_or((c.min, c.max));
        let (min3, max3) = range3.unwrap_or(([0.0; 3], [1.0; 3]));
        let rest = c.data.split_off(c.size1);
        c.shaper = Some(Shaper { min: smin, max: smax, data: std::mem::replace(&mut c.data, rest) });
        c.min = min3;
        c.max = max3;
        c.size1 = 0;
    } else if let Some((a, b)) = range3.or(range1) {
        c.min = a;
        c.max = b;
    }
    Ok(c)
}

impl Cube {
    /// Looks up an encoded color.
    #[inline]
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let rgb = self.shape(rgb);
        let u = [
            if self.max[0] > self.min[0] {
                ((rgb[0] - self.min[0]) / (self.max[0] - self.min[0])).clamp(0.0, 1.0)
            } else {
                0.0
            },
            if self.max[1] > self.min[1] {
                ((rgb[1] - self.min[1]) / (self.max[1] - self.min[1])).clamp(0.0, 1.0)
            } else {
                0.0
            },
            if self.max[2] > self.min[2] {
                ((rgb[2] - self.min[2]) / (self.max[2] - self.min[2])).clamp(0.0, 1.0)
            } else {
                0.0
            },
        ];
        if self.size3 > 0 { self.tetra(u) } else { self.one_d(u) }
    }

    /// Runs the shaper, if any.
    #[inline]
    pub fn shape(&self, rgb: [f32; 3]) -> [f32; 3] {
        let Some(sh) = &self.shaper else { return rgb };
        let u: [f32; 3] = std::array::from_fn(|k| {
            if sh.max[k] > sh.min[k] { ((rgb[k] - sh.min[k]) / (sh.max[k] - sh.min[k])).clamp(0.0, 1.0) } else { 0.0 }
        });
        one_d_table(&sh.data, u)
    }

    #[inline]
    fn one_d(&self, u: [f32; 3]) -> [f32; 3] {
        one_d_table(&self.data, u)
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

/// Per-channel linear lookup in a 1D table of at least two entries.
#[inline]
fn one_d_table(data: &[[f32; 3]], u: [f32; 3]) -> [f32; 3] {
    let n = data.len() - 1;
    let nf = n as f32;
    let lookup = |x: f32, k: usize| -> f32 {
        let f = x * nf;
        let i = (f as usize).min(n - 1);
        let t = f - i as f32;
        data[i][k] + (data[i + 1][k] - data[i][k]) * t
    };
    [lookup(u[0], 0), lookup(u[1], 1), lookup(u[2], 2)]
}

struct CompiledCube {
    cube: Cube,
    /// Padded 4-float entries for 16-byte SIMD loads in 3D tetrahedral lookup.
    data4: Vec<[f32; 4]>,
}

fn hash_str(s: &str) -> u64 {
    // FNV-1a 64-bit hash for fast cache key pre-check.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn parse_cached(text: &str) -> Result<std::sync::Arc<CompiledCube>> {
    use std::sync::{Arc, Mutex, OnceLock};
    type Entry = (u64, String, Arc<CompiledCube>);
    static CACHE: OnceLock<Mutex<Option<Entry>>> = OnceLock::new();
    let h = hash_str(text);
    let lock = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = lock.lock() {
        if let Some((eh, ref es, ref ec)) = *guard {
            if eh == h && es == text {
                return Ok(Arc::clone(ec));
            }
        }
    }
    let cube = parse_cube(text)?;
    let data4: Vec<[f32; 4]> = cube.data.iter().map(|c| [c[0], c[1], c[2], 0.0]).collect();
    let compiled = Arc::new(CompiledCube { cube, data4 });
    if let Ok(mut guard) = lock.lock() {
        *guard = Some((h, text.to_owned(), Arc::clone(&compiled)));
    }
    Ok(compiled)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn lut3d_chunk_fma(chunk: &mut [f32], data4: &[[f32; 4]], n: usize, min: [f32; 3], scale: [f32; 3]) {
    use std::arch::x86_64::*;
    unsafe {
        let n2 = n * n;
        let max_i = n - 2;
        let m = (n - 1) as f32;
        let dptr = data4.as_ptr();
        let (min0, min1, min2) = (min[0], min[1], min[2]);
        let (sc0, sc1, sc2) = (scale[0], scale[1], scale[2]);

        for px in chunk.chunks_exact_mut(4) {
            let a = px[3];
            if a <= 0.0 {
                continue;
            }
            let (cr, cg, cb) = if a == 1.0 {
                (px[0], px[1], px[2])
            } else {
                let inv = 1.0 / a;
                (px[0] * inv, px[1] * inv, px[2] * inv)
            };
            let fr = ((cr - min0) * sc0).clamp(0.0, m);
            let fg = ((cg - min1) * sc1).clamp(0.0, m);
            let fb = ((cb - min2) * sc2).clamp(0.0, m);
            let ir = (fr as usize).min(max_i);
            let ig = (fg as usize).min(max_i);
            let ib = (fb as usize).min(max_i);
            let r = fr - ir as f32;
            let g = fg - ig as f32;
            let b = fb - ib as f32;
            let base = ib * n2 + ig * n + ir;
            let (w0, i1, w1, i2, w2, w3) = if r > g {
                if g > b {
                    (1.0 - r, base + 1, r - g, base + n + 1, g - b, b)
                } else if r > b {
                    (1.0 - r, base + 1, r - b, base + n2 + 1, b - g, g)
                } else {
                    (1.0 - b, base + n2, b - r, base + n2 + 1, r - g, g)
                }
            } else if b > g {
                (1.0 - b, base + n2, b - g, base + n2 + n, g - r, r)
            } else if b > r {
                (1.0 - g, base + n, g - b, base + n2 + n, b - r, r)
            } else {
                (1.0 - g, base + n, g - r, base + n + 1, r - b, b)
            };
            let v0 = _mm_loadu_ps((*dptr.add(base)).as_ptr());
            let v1 = _mm_loadu_ps((*dptr.add(i1)).as_ptr());
            let v2 = _mm_loadu_ps((*dptr.add(i2)).as_ptr());
            let v3 = _mm_loadu_ps((*dptr.add(base + n2 + n + 1)).as_ptr());
            let acc = _mm_fmadd_ps(
                v3,
                _mm_set1_ps(w3),
                _mm_fmadd_ps(v2, _mm_set1_ps(w2), _mm_fmadd_ps(v1, _mm_set1_ps(w1), _mm_mul_ps(v0, _mm_set1_ps(w0)))),
            );
            let out = if a == 1.0 { acc } else { _mm_mul_ps(acc, _mm_set1_ps(a)) };
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(tmp.as_mut_ptr(), out);
            px[0] = tmp[0];
            px[1] = tmp[1];
            px[2] = tmp[2];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn lut3d_chunk_neon(chunk: &mut [f32], data4: &[[f32; 4]], n: usize, min: [f32; 3], scale: [f32; 3]) {
    use std::arch::aarch64::*;
    let n2 = n * n;
    let max_i = n - 2;
    let m = (n - 1) as f32;
    let dptr = data4.as_ptr();
    let (min0, min1, min2) = (min[0], min[1], min[2]);
    let (sc0, sc1, sc2) = (scale[0], scale[1], scale[2]);

    for px in chunk.chunks_exact_mut(4) {
        let a = px[3];
        if a <= 0.0 {
            continue;
        }
        let (cr, cg, cb) = if a == 1.0 {
            (px[0], px[1], px[2])
        } else {
            let inv = 1.0 / a;
            (px[0] * inv, px[1] * inv, px[2] * inv)
        };
        let fr = ((cr - min0) * sc0).clamp(0.0, m);
        let fg = ((cg - min1) * sc1).clamp(0.0, m);
        let fb = ((cb - min2) * sc2).clamp(0.0, m);
        let ir = (fr as usize).min(max_i);
        let ig = (fg as usize).min(max_i);
        let ib = (fb as usize).min(max_i);
        let r = fr - ir as f32;
        let g = fg - ig as f32;
        let b = fb - ib as f32;
        let base = ib * n2 + ig * n + ir;
        let (w0, i1, w1, i2, w2, w3) = if r > g {
            if g > b {
                (1.0 - r, base + 1, r - g, base + n + 1, g - b, b)
            } else if r > b {
                (1.0 - r, base + 1, r - b, base + n2 + 1, b - g, g)
            } else {
                (1.0 - b, base + n2, b - r, base + n2 + 1, r - g, g)
            }
        } else if b > g {
            (1.0 - b, base + n2, b - g, base + n2 + n, g - r, r)
        } else if b > r {
            (1.0 - g, base + n, g - b, base + n2 + n, b - r, r)
        } else {
            (1.0 - g, base + n, g - r, base + n + 1, r - b, b)
        };
        let (v0, v1, v2, v3) = unsafe {
            (
                vld1q_f32((*dptr.add(base)).as_ptr()),
                vld1q_f32((*dptr.add(i1)).as_ptr()),
                vld1q_f32((*dptr.add(i2)).as_ptr()),
                vld1q_f32((*dptr.add(base + n2 + n + 1)).as_ptr()),
            )
        };
        let acc = vfmaq_f32(
            vfmaq_f32(vfmaq_f32(vmulq_f32(v0, vdupq_n_f32(w0)), v1, vdupq_n_f32(w1)), v2, vdupq_n_f32(w2)),
            v3,
            vdupq_n_f32(w3),
        );
        let out = if a == 1.0 { acc } else { vmulq_f32(acc, vdupq_n_f32(a)) };
        let mut tmp = [0.0f32; 4];
        unsafe { vst1q_f32(tmp.as_mut_ptr(), out) };
        px[0] = tmp[0];
        px[1] = tmp[1];
        px[2] = tmp[2];
    }
}

/// Apply a `.cube` lookup table.
pub const LUT: OpSpec = OpSpec {
    name: "lut",
    family: "filters",
    kind: OpKind::Filter,
    doc: "Applies a color grade: call it as lut(cube=...) with a lookup table in the .cube format (a path or the file's text; 3D tables use tetrahedral interpolation), or as lut(look=...) with a built-in look: warm_film, cool, faded, bleach_bypass, cross_process or teal_orange. With both, the table runs first; look='none' passes the image through unchanged. amount= dials the grade back. A path is read when the op runs, so the file is one of the program's inputs.",
    params: &[
        ParamSpec::str("cube", "").optional().doc("Path to a .cube file, or the text of one."),
        ParamSpec::choice("look", &LOOK_NAMES, "none")
            .optional()
            .doc("A built-in grade to apply (after the table, if any)."),
    ],
    run: lut,
};

/// Names of the built-in looks.
pub const LOOK_NAMES: [&str; 7] =
    ["none", "warm_film", "cool", "faded", "bleach_bypass", "cross_process", "teal_orange"];

/// A grade as plain numbers, applied to encoded color in this order: per-channel
/// gamma, per-channel S-curves, overall contrast around middle gray, saturation,
/// shadow and highlight tints, then black and white points.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    /// Per-channel gamma (above 1 darkens that channel's midtones).
    pub gamma: [f32; 3],
    /// Per-channel S-curve strength; negative flattens (a cross-processed look).
    pub cross: [f32; 3],
    /// Overall S-curve strength around middle gray; negative lowers contrast.
    pub contrast: f32,
    /// Saturation multiplier around each color's luma.
    pub saturation: f32,
    /// Color added in the shadows (fades out toward white).
    pub shadows: [f32; 3],
    /// Color added in the highlights (fades out toward black).
    pub highlights: [f32; 3],
    /// Output black level (a lifted, matte black above 0).
    pub black: f32,
    /// Output white level (rolled-off highlights below 1).
    pub white: f32,
}

impl Look {
    const NEUTRAL: Look = Look {
        gamma: [1.0; 3],
        cross: [0.0; 3],
        contrast: 0.0,
        saturation: 1.0,
        shadows: [0.0; 3],
        highlights: [0.0; 3],
        black: 0.0,
        white: 1.0,
    };

    /// The built-in look with this name.
    pub fn named(name: &str) -> Option<Look> {
        let n = Look::NEUTRAL;
        Some(match name {
            // Warm, gently compressed print stock: amber highlights, slightly green-
            // blue shadows, a soft matte black and highlights that roll off.
            "warm_film" => Look {
                gamma: [0.96, 1.0, 1.07],
                contrast: 0.22,
                saturation: 0.9,
                shadows: [-0.01, 0.01, 0.025],
                highlights: [0.05, 0.02, -0.035],
                black: 0.035,
                white: 0.965,
                ..n
            },
            // Daylight-balanced for a cool, clean, overcast feel.
            "cool" => Look {
                gamma: [1.05, 1.0, 0.95],
                contrast: 0.08,
                saturation: 0.92,
                shadows: [-0.015, 0.005, 0.035],
                highlights: [-0.02, 0.005, 0.03],
                ..n
            },
            // Washed out: low contrast, lifted blacks, muted color.
            "faded" => {
                Look { contrast: -0.2, saturation: 0.72, shadows: [0.02, 0.012, 0.0], black: 0.11, white: 0.93, ..n }
            }
            // Silver kept in the print: low saturation, hard contrast, dense blacks.
            "bleach_bypass" => Look { contrast: 0.45, saturation: 0.42, black: 0.015, white: 0.98, ..n },
            // Slide film in negative chemistry: punchy red, flattened blue, yellow-
            // green highlights over cyan-blue shadows.
            "cross_process" => Look {
                gamma: [0.92, 0.95, 1.12],
                cross: [0.35, 0.18, -0.3],
                saturation: 1.12,
                shadows: [-0.01, 0.015, 0.06],
                highlights: [0.02, 0.035, -0.07],
                black: 0.03,
                ..n
            },
            // Teal shadows against warm highlights, the common blockbuster split.
            "teal_orange" => Look {
                contrast: 0.18,
                saturation: 1.08,
                shadows: [-0.045, 0.02, 0.05],
                highlights: [0.06, 0.02, -0.05],
                ..n
            },
            "none" => n,
            _ => return None,
        })
    }

    /// The look applied to one encoded color.
    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        let s_curve = |x: f32, k: f32| -> f32 {
            let x = x.clamp(0.0, 1.0);
            let s = x * x * (3.0 - 2.0 * x);
            x + (s - x) * k
        };
        let mut v: [f32; 3] = std::array::from_fn(|i| s_curve(c[i].clamp(0.0, 1.0).powf(self.gamma[i]), self.cross[i]));
        for x in &mut v {
            *x = s_curve(*x, self.contrast);
        }
        let l = crate::util::luma(v);
        for x in &mut v {
            *x = l + (*x - l) * self.saturation;
        }
        let (ws, wh) = ((1.0 - l).powi(2), l * l);
        for i in 0..3 {
            v[i] += self.shadows[i] * ws + self.highlights[i] * wh;
            v[i] = (self.black + (self.white - self.black) * v[i]).clamp(0.0, 1.0);
        }
        v
    }

    /// The look baked into a 3D table of `n` entries per side.
    fn bake(&self, n: usize) -> Cube {
        let k = (n - 1) as f32;
        let mut data = Vec::with_capacity(n * n * n);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    data.push(self.apply([r as f32 / k, g as f32 / k, b as f32 / k]));
                }
            }
        }
        Cube { size3: n, size1: 0, min: [0.0; 3], max: [1.0; 3], data, shaper: None }
    }
}

/// The baked table of a built-in look, made once.
fn look_cube(name: &str) -> Option<std::sync::Arc<CompiledCube>> {
    use std::sync::{Arc, OnceLock};
    static TABLES: OnceLock<Vec<(&'static str, Arc<CompiledCube>)>> = OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        LOOK_NAMES[1..]
            .iter()
            .map(|&n| {
                let cube = Look::named(n).unwrap().bake(33);
                let data4 = cube.data.iter().map(|c| [c[0], c[1], c[2], 0.0]).collect();
                (n, Arc::new(CompiledCube { cube, data4 }))
            })
            .collect()
    });
    tables.iter().find(|(n, _)| *n == name).map(|(_, c)| Arc::clone(c))
}

fn lut(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    if !p.is_set("cube") && !p.is_set("look") {
        return Err(doodla_core::Error::type_(
            "lut() needs cube= (a .cube file or its text) or look= (warm_film, cool, faded, bleach_bypass, \
             cross_process, teal_orange); look='none' passes the image through",
        ));
    }
    let text = if p.is_set("cube") { p.s("cube") } else { "" };
    if !text.is_empty() {
        let compiled = parse_cached(text)?;
        apply_compiled(ctx.layer()?, &compiled);
    }
    if let Some(c) = look_cube(if p.is_set("look") { p.s("look") } else { "none" }) {
        apply_compiled(ctx.layer()?, &c);
    }
    Ok(Value::None)
}

fn apply_compiled(layer: &mut doodla_core::Layer, compiled: &CompiledCube) {
    let cube = &compiled.cube;
    let inv = [
        if cube.max[0] > cube.min[0] { 1.0 / (cube.max[0] - cube.min[0]) } else { 0.0 },
        if cube.max[1] > cube.min[1] { 1.0 / (cube.max[1] - cube.min[1]) } else { 0.0 },
        if cube.max[2] > cube.min[2] { 1.0 / (cube.max[2] - cube.min[2]) } else { 0.0 },
    ];
    let min = cube.min;
    if cube.size3 > 0 {
        #[cfg(target_arch = "x86_64")]
        if cube.shaper.is_none() && crate::simd::has_avx2_fma() {
            let m = (cube.size3 - 1) as f32;
            let scale = [inv[0] * m, inv[1] * m, inv[2] * m];
            doodla_core::par::chunks_mut(&mut layer.data, 4 * 4096, |_, ch| unsafe {
                lut3d_chunk_fma(ch, &compiled.data4, cube.size3, min, scale);
            });
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if cube.shaper.is_none() && crate::simd::has_neon() {
            let m = (cube.size3 - 1) as f32;
            let scale = [inv[0] * m, inv[1] * m, inv[2] * m];
            doodla_core::par::chunks_mut(&mut layer.data, 4 * 4096, |_, ch| unsafe {
                lut3d_chunk_neon(ch, &compiled.data4, cube.size3, min, scale);
            });
            return;
        }
        map_rgb(layer, |c| {
            let c = cube.shape(c);
            let u = [
                ((c[0] - min[0]) * inv[0]).clamp(0.0, 1.0),
                ((c[1] - min[1]) * inv[1]).clamp(0.0, 1.0),
                ((c[2] - min[2]) * inv[2]).clamp(0.0, 1.0),
            ];
            cube.tetra(u)
        });
    } else {
        map_rgb(layer, |c| {
            let u = [
                ((c[0] - min[0]) * inv[0]).clamp(0.0, 1.0),
                ((c[1] - min[1]) * inv[1]).clamp(0.0, 1.0),
                ((c[2] - min[2]) * inv[2]).clamp(0.0, 1.0),
            ];
            cube.one_d(u)
        });
    }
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
        assert!(parse_cube("LUT_3D_SIZE 4294967296\n").unwrap_err().message.contains("larger"));
        assert!(parse_cube("LUT_1D_SIZE 2\n0 0 0\nNaN 1 1\n").is_err());
        assert!(parse_cube("LUT_1D_SIZE 2\n0 0 0\ninf 1 1\n").is_err());
    }

    #[test]
    fn looks_keep_gray_near_gray_and_differ_from_each_other() {
        let mut seen = Vec::new();
        for &n in &LOOK_NAMES[1..] {
            let l = Look::named(n).unwrap();
            let o = l.apply([0.5, 0.2, 0.7]);
            assert!(o.iter().all(|v| (0.0..=1.0).contains(v)), "{n}: {o:?}");
            let g = l.apply([0.5, 0.5, 0.5]);
            let spread = g.iter().fold(0.0f32, |a, &v| a.max(v)) - g.iter().fold(1.0f32, |a, &v| a.min(v));
            // Cross processing casts its midtones yellow-green; the others stay close.
            assert!(spread < if n == "cross_process" { 0.12 } else { 0.06 }, "{n}: mid gray {g:?}");
            assert!(
                seen.iter().all(|s: &[f32; 3]| (0..3).any(|k| (s[k] - o[k]).abs() > 0.01)),
                "{n} duplicates a look"
            );
            seen.push(o);
            // The baked table reproduces the look.
            let c = look_cube(n).unwrap();
            let t = c.cube.apply([0.3, 0.6, 0.45]);
            let d = l.apply([0.3, 0.6, 0.45]);
            assert!((0..3).all(|k| (t[k] - d[k]).abs() < 0.01), "{n}: {t:?} {d:?}");
        }
        let id = Look::named("none").unwrap().apply([0.3, 0.6, 0.45]);
        assert!((id[0] - 0.3).abs() < 1e-6 && (id[1] - 0.6).abs() < 1e-6 && (id[2] - 0.45).abs() < 1e-6);
    }

    #[test]
    fn shaper_feeds_the_cube() {
        // A shaper that squares its input over a 0..4 domain into the cube's 0..1
        // domain, then an identity cube.
        let mut t =
            String::from("LUT_1D_SIZE 3\nLUT_3D_SIZE 2\nLUT_1D_INPUT_RANGE 0 4\n0 0 0\n0.25 0.25 0.25\n1 1 1\n");
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    t += &format!("{r} {g} {b}\n");
                }
            }
        }
        let c = parse_cube(&t).unwrap();
        assert!(c.shaper.is_some());
        let o = c.apply([2.0, 4.0, 0.0]);
        assert!((o[0] - 0.25).abs() < 1e-6 && (o[1] - 1.0).abs() < 1e-6 && o[2].abs() < 1e-6, "{o:?}");
    }

    #[test]
    fn vector_lookup_matches_scalar() {
        let mut t = String::from("LUT_3D_SIZE 5\n");
        let mut r = doodla_core::rng::rng(1, 0);
        for _ in 0..125 {
            t += &format!("{} {} {}\n", r.f32(), r.f32(), r.f32());
        }
        let compiled = parse_cached(&t).unwrap();
        let c = &compiled.cube;
        for &w in &[1usize, 7, 8, 9, 33] {
            let mut px: Vec<f32> = (0..w * 4)
                .map(|i| if i % 4 == 3 { [1.0, 0.5, 0.0, 0.25][i / 4 % 4] } else { r.f32() * 1.2 - 0.1 })
                .collect();
            let want: Vec<f32> = px
                .chunks_exact(4)
                .flat_map(|p| {
                    let a = p[3];
                    if a <= 0.0 {
                        return [p[0], p[1], p[2], a];
                    }
                    let o = c.apply([p[0] / a, p[1] / a, p[2] / a]);
                    [o[0] * a, o[1] * a, o[2] * a, a]
                })
                .collect();
            #[cfg(target_arch = "x86_64")]
            if crate::simd::has_avx2_fma() {
                let m = (c.size3 - 1) as f32;
                unsafe { lut3d_chunk_fma(&mut px, &compiled.data4, c.size3, c.min, [m, m, m]) };
                let err = px.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 1e-5, "w={w} err={err}");
            }
            #[cfg(target_arch = "aarch64")]
            if crate::simd::has_neon() {
                let m = (c.size3 - 1) as f32;
                unsafe { lut3d_chunk_neon(&mut px, &compiled.data4, c.size3, c.min, [m, m, m]) };
                let err = px.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 1e-5, "w={w} err={err}");
            }
        }
    }
}
