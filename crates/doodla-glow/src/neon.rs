//! Neon tubing: bent glass tubes of glowing gas mounted off a wall.
//!
//! Each tube is shaded as a glass cylinder seen from the front: the gas column is
//! brightest down the middle where the light passes through the most gas, the core
//! runs to white, the glass carries a highlight, and the tube's light spills onto
//! the wall behind it, lighting the wall's own colors. Painted-out runs (crossovers
//! bent behind the letters, and sections with a brightness of 0) are black glass;
//! open tube ends carry dark electrode boots; supports clip the tube to the wall.

use crate::beam::{FLICKER, GLOW, SEED, T, flicker_gain, frame};
use crate::geom::{P2, dist, fillet};
use crate::input;
use crate::light::{self, LightBuf, lin, scale3};
use doodla_core::blur::{self, Edge};
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::{Result, par};

const BAND: usize = 16;

/// One tube run in pixels.
struct Run {
    pts: Vec<P2>,
    /// Lit amount per point (0 painted out, 1 lit).
    lit: Vec<f32>,
    /// Cumulative length per point.
    acc: Vec<f32>,
    /// A connector bent behind the sign (always painted, drawn underneath).
    behind: bool,
    /// Electrode boots at the start and end.
    boots: (bool, bool),
    /// Brightness multiplier (flicker).
    gain: f32,
}

/// What lies under one pixel: the nearest point of the topmost tube.
#[derive(Clone, Copy)]
struct Hit {
    d: f32,
    nx: f32,
    ny: f32,
    lit: f32,
    s: f32,
    run: u32,
}

const NONE: Hit = Hit { d: f32::INFINITY, nx: 0.0, ny: 0.0, lit: 0.0, s: 0.0, run: u32::MAX };

/// Neon tubes.
pub const NEON_TUBE: OpSpec = OpSpec {
    name: "neon_tube",
    family: "glow",
    kind: OpKind::Material,
    doc: "Neon tubing along paths, mounted off the wall: a hot core, colored glow, glass highlights, \
          electrode boots at the tube ends, clips holding it to the wall, and light spilled onto the wall \
          behind. Points with a brightness of 0 (a third column) are painted out black; connect=True joins \
          successive paths with painted-out crossovers behind the sign.",
    params: &[
        crate::beam::POINTS,
        ParamSpec::color("color", "#ff3b22")
            .doc("Color of the light: neon gas burns red-orange, argon blue; coated tubes give any color."),
        ParamSpec::length("width", 12.0).range(0.0, 1e5).sweep(4.0, 30.0).doc("Outer diameter of the tube."),
        ParamSpec::float("brightness", 1.0)
            .range(0.0, 50.0)
            .sweep(0.0, 3.0)
            .doc("How bright the gas burns; 0 is switched off."),
        ParamSpec::length("bend", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Radius tube corners are bent to; default about the tube's width."),
        ParamSpec::bool("connect", false).doc("Join each path to the next with a painted-out crossover."),
        ParamSpec::bool("electrodes", true).doc("Dark electrode boots where tubes end."),
        ParamSpec::length("supports", 0.0)
            .range(0.0, 1e9)
            .sweep(0.0, 300.0)
            .doc("Spacing of the clips holding the tube; 0 for none."),
        ParamSpec::float("glass", 1.0).range(0.0, 4.0).sweep(0.0, 2.0).doc("Strength of the reflections on the glass."),
        ParamSpec::float("spill", 1.0).range(0.0, 20.0).sweep(0.0, 3.0).doc("Light thrown onto the wall behind."),
        ParamSpec::float("shadow", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Shadow the tubes cast on the wall in room light."),
        GLOW,
        ParamSpec::length("glow_radius", 50.0).range(0.0, 1e6).sweep(5.0, 150.0).doc("Reach of the halo."),
        ParamSpec::float("whiten", 0.3)
            .range(0.0, 8.0)
            .sweep(0.0, 2.0)
            .doc("How fast the hot core runs to white while the glow keeps its color."),
        FLICKER,
        T,
        SEED,
    ],
    run: neon_tube,
};

fn neon_tube(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let lines = input::lines(p.get("points"), "neon_tube: points")?;
    let seed = p.seed("seed");
    let f = frame(p.f("t"));
    let flick = p.f("flicker") as f32;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let width = p.len("width") as f32;
    let rad = (width * 0.5).max(0.5);
    let bend = if p.is_set("bend") { p.len("bend") as f32 } else { width * 1.1 };
    let connect = p.b("connect");
    let electrodes = p.b("electrodes");

    // Runs: connectors first (underneath), then the tubes in order.
    let mut tubes: Vec<Run> = Vec::new();
    let mut behind: Vec<Run> = Vec::new();
    let n = lines.len();
    let mut prev_end: Option<P2> = None;
    for (i, l) in lines.iter().enumerate() {
        let px = l.to_px(layer);
        let lv: Vec<f32> = (0..l.pts.len()).map(|k| l.level_at(k)).collect();
        let (pts, lit) = fillet(&px, &lv, bend);
        if let (true, Some(e)) = (connect, prev_end) {
            behind.push(make_run(vec![e, pts[0]], vec![0.0, 0.0], true, (false, false), 1.0));
        }
        prev_end = pts.last().copied();
        let closed = input::is_closed(&pts);
        let boots = if !electrodes || closed {
            (false, false)
        } else if connect {
            (i == 0, i == n - 1)
        } else {
            (true, true)
        };
        let gain = flicker_gain(seed, i as i64, f, flick);
        tubes.push(make_run(pts, lit, false, boots, gain));
    }
    behind.extend(tubes);
    let runs = behind;

    // Nearest tube per pixel, topmost run wins where tubes overlap.
    let reach = rad * 1.5 + 1.0;
    let hits = nearest(&runs, w, h, reach, rad * 1.3 + 1.0);

    let color = lin(p.color("color"));
    let brightness = p.f("brightness") as f32;
    let glass = p.f("glass") as f32;
    let boot_len = width * 1.6;
    let spacing = p.len("supports") as f32;

    // Emission of the gas, and the tube's own color painted over the wall.
    let mut emit = LightBuf::new(w, h);
    let mut paint = vec![0.0f32; w * h * 4]; // linear rgb + coverage
    let mut cover = vec![0.0f32; w * h];
    {
        let ctx = Shade { runs: &runs, color, brightness, glass, rad, boot_len, spacing };
        par::rows_mut(&mut paint, w * 4, |y, row| {
            for x in 0..w {
                let hit = hits[y * w + x];
                if hit.run == u32::MAX {
                    continue;
                }
                let (pc, cov, _) = ctx.shade(&hit);
                row[x * 4..x * 4 + 3].copy_from_slice(&pc);
                row[x * 4 + 3] = cov;
            }
        });
        par::rows_mut(&mut emit.data, w * 3, |y, row| {
            for x in 0..w {
                let hit = hits[y * w + x];
                if hit.run == u32::MAX {
                    continue;
                }
                let (_, _, e) = ctx.shade(&hit);
                row[x * 3..x * 3 + 3].copy_from_slice(&e);
            }
        });
        for (c, p) in cover.iter_mut().zip(paint.chunks_exact(4)) {
            *c = p[3];
        }
    }

    // Light on the wall: the gas light spread wide (the tube stands off the wall).
    let spill = p.f("spill") as f32;
    let glow_r = p.len("glow_radius") as f32;
    let wall_light = if spill > 0.0 && brightness > 0.0 {
        let mut s = emit.clone();
        light::scatter(&mut s, &[glow_r * 0.35, glow_r * 1.0, glow_r * 2.2], &[0.5 * spill, 0.9 * spill, 0.9 * spill]);
        // The scatter adds to the original; keep only the spread part.
        s.data.iter_mut().zip(&emit.data).for_each(|(a, b)| *a -= b);
        Some(s)
    } else {
        None
    };
    // Shadow of the tubes on the wall in room light, offset down and to the right.
    let shadow = p.f("shadow") as f32;
    let shade_map = (shadow > 0.0).then(|| {
        let mut c = cover.clone();
        blur::gaussian_planes::<1>(&mut c, w, h, rad * 0.9, rad * 0.9, Edge::Transparent);
        c
    });
    let off = (rad * 0.8, rad * 1.3);

    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let px = &mut row[x * 4..x * 4 + 4];
            let a = px[3].clamp(0.0, 1.0);
            let mut c = [0.0f32; 3];
            if a > 0.0 {
                for k in 0..3 {
                    c[k] = srgb_to_linear_fast((px[k] / a).clamp(0.0, 1.0));
                }
            }
            if let Some(sm) = &shade_map {
                let sx = (x as f32 - off.0).round() as isize;
                let sy = (y as f32 - off.1).round() as isize;
                if sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h {
                    let k = 1.0 - shadow * 0.75 * sm[sy as usize * w + sx as usize];
                    c.iter_mut().for_each(|v| *v *= k);
                }
            }
            if let Some(wl) = &wall_light {
                let l = &wl.data[(y * w + x) * 3..(y * w + x) * 3 + 3];
                // The wall reflects the light by its own color (lit brick glows red, not white).
                for k in 0..3 {
                    c[k] += c[k] * l[k];
                }
            }
            // Tube over wall, premultiplied.
            let tp = &paint[(y * w + x) * 4..(y * w + x) * 4 + 4];
            let cov = tp[3];
            let na = cov + a * (1.0 - cov);
            if na <= 0.0 {
                continue;
            }
            for k in 0..3 {
                let v = (tp[k] + c[k] * a * (1.0 - cov)) / na;
                px[k] = linear_to_srgb_fast(v.clamp(0.0, 1.0)) * na;
            }
            px[3] = na;
        }
    });
    drop(wall_light);
    // The halo of a tube: little tight bloom (the glass is not a lens), a soft wide glow.
    let g = p.f("glow") as f32;
    if g > 0.0 {
        light::scatter(&mut emit, &[glow_r * 0.1, glow_r * 0.35, glow_r], &[0.2 * g, 0.3 * g, 0.22 * g]);
    }
    light::expose(layer, &emit, 1.0, p.f("whiten") as f32);
    Ok(Value::None)
}

fn make_run(pts: Vec<P2>, lit: Vec<f32>, behind: bool, boots: (bool, bool), gain: f32) -> Run {
    let mut acc = Vec::with_capacity(pts.len());
    let mut s = 0.0;
    for i in 0..pts.len() {
        if i > 0 {
            s += dist(pts[i - 1], pts[i]);
        }
        acc.push(s);
    }
    Run { pts, lit, acc, behind, boots, gain }
}

/// For every pixel, the nearest point of the topmost run within `reach` pixels. A
/// later run takes a pixel where it covers it (within `cover_r`).
fn nearest(runs: &[Run], w: usize, h: usize, reach: f32, cover_r: f32) -> Vec<Hit> {
    let mut hits = vec![NONE; w * h];
    if w == 0 || h == 0 {
        return hits;
    }
    let nb = h.div_ceil(BAND);
    let mut buckets: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nb];
    for (ri, r) in runs.iter().enumerate() {
        for si in 0..r.pts.len().saturating_sub(1) {
            let (a, b) = (r.pts[si], r.pts[si + 1]);
            let (y0, y1) = (a[1].min(b[1]) - reach, a[1].max(b[1]) + reach);
            if y1 < 0.0 || y0 > h as f32 {
                continue;
            }
            let b0 = y0.max(0.0) as usize / BAND;
            let b1 = (y1.min(h as f32 - 1.0).max(0.0) as usize / BAND).min(nb - 1);
            for bk in buckets.iter_mut().take(b1 + 1).skip(b0) {
                bk.push((ri as u32, si as u32));
            }
        }
    }
    par::bands_mut(&mut hits, w, BAND, |y0, band| {
        let rows = band.len() / w;
        for &(ri, si) in &buckets[y0 / BAND] {
            let r = &runs[ri as usize];
            let (a, b) = (r.pts[si as usize], r.pts[si as usize + 1]);
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let l2 = (dx * dx + dy * dy).max(1e-12);
            let len = l2.sqrt();
            let xs = (a[0].min(b[0]) - reach).floor().max(0.0) as usize;
            let xe = ((a[0].max(b[0]) + reach).ceil().max(0.0) as usize).min(w);
            for j in 0..rows {
                let py = (y0 + j) as f32 + 0.5;
                if py < a[1].min(b[1]) - reach || py > a[1].max(b[1]) + reach {
                    continue;
                }
                for x in xs..xe {
                    let px = x as f32 + 0.5;
                    let t = (((px - a[0]) * dx + (py - a[1]) * dy) / l2).clamp(0.0, 1.0);
                    let (qx, qy) = (a[0] + dx * t, a[1] + dy * t);
                    let (vx, vy) = (px - qx, py - qy);
                    let d = (vx * vx + vy * vy).sqrt();
                    if d > reach {
                        continue;
                    }
                    let cur = &mut band[j * w + x];
                    // A later run covers an earlier one; within a run the nearest point wins.
                    let take = if cur.run == ri || cur.run == u32::MAX {
                        d < cur.d
                    } else {
                        d <= cover_r || (cur.d > cover_r && d < cur.d)
                    };
                    if take {
                        let li = si as usize;
                        let lit = r.lit[li] + (r.lit[li + 1] - r.lit[li]) * t;
                        let inv = if d > 1e-6 { 1.0 / d } else { 0.0 };
                        *cur = Hit { d, nx: vx * inv, ny: vy * inv, lit, s: r.acc[li] + t * len, run: ri };
                    }
                }
            }
        }
    });
    hits
}

struct Shade<'a> {
    runs: &'a [Run],
    color: [f32; 3],
    brightness: f32,
    glass: f32,
    rad: f32,
    boot_len: f32,
    spacing: f32,
}

impl Shade<'_> {
    /// Tube paint (linear, premultiplied), its opacity, and gas emission.
    fn shade(&self, hit: &Hit) -> ([f32; 3], f32, [f32; 3]) {
        let run = &self.runs[hit.run as usize];
        let total = *run.acc.last().unwrap_or(&0.0);
        let rad = self.rad;
        // Electrode boots: a slightly fatter dark sleeve over the tube end.
        let in_boot = (run.boots.0 && hit.s < self.boot_len) || (run.boots.1 && hit.s > total - self.boot_len);
        // Clips: a band across the tube every `spacing`.
        let clip = if self.spacing > 0.0 && !run.behind && total > self.spacing * 0.5 {
            let k = ((hit.s - self.spacing * 0.5) / self.spacing).round();
            let c = self.spacing * 0.5 + k * self.spacing;
            let inside = c > self.boot_len && c < total - self.boot_len;
            if inside { ((rad * 0.3 + 0.5 - (hit.s - c).abs()).clamp(0.0, 1.0), c) } else { (0.0, 0.0) }
        } else {
            (0.0, 0.0)
        };
        let r_out = if in_boot {
            rad * 1.22
        } else if clip.0 > 0.0 {
            rad * 1.3
        } else {
            rad
        };
        let cov_tube = (rad + 0.5 - hit.d).clamp(0.0, 1.0);
        let cov = (r_out + 0.5 - hit.d).clamp(0.0, 1.0);
        if cov <= 0.0 {
            return ([0.0; 3], 0.0, [0.0; 3]);
        }
        let r = (hit.d / r_out).min(1.0);
        let z = (1.0 - r * r).max(0.0).sqrt();
        // Glass normal and a highlight from a window up and to the left.
        let n = [hit.nx * r, hit.ny * r, z];
        let hl = [-0.36f32, -0.62, 0.70];
        let hv = {
            let v = [hl[0], hl[1], hl[2] + 1.0];
            let m = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / m, v[1] / m, v[2] / m]
        };
        let ndh = (n[0] * hv[0] + n[1] * hv[1] + n[2] * hv[2]).max(0.0);
        let spec = ndh.powf(90.0) * 0.9 + ndh.powf(12.0) * 0.06;
        let lit = if in_boot || run.behind { 0.0 } else { ((hit.lit - 0.4) / 0.2).clamp(0.0, 1.0) };
        let on = lit * self.brightness * run.gain;
        let mut e = [0.0f32; 3];
        // Base color, how opaque it is, and reflected light added on top.
        let (base, opacity, sheen);
        if in_boot || clip.0 > 0.0 && cov > cov_tube {
            // Dark rubber or plastic: a dull sheen.
            base = [0.006, 0.006, 0.007];
            opacity = 1.0;
            sheen = spec * 0.3 * self.glass;
        } else {
            // Painted-out glass is black; clear glass is a pale tube the wall shows through.
            let painted = if run.behind { 1.0 } else { 1.0 - ((hit.lit - 0.4) / 0.2).clamp(0.0, 1.0) };
            let edge = r.powi(4);
            let clear = [
                0.30 + 0.12 * self.color[0] + 0.3 * edge,
                0.31 + 0.12 * self.color[1] + 0.3 * edge,
                0.33 + 0.12 * self.color[2] + 0.3 * edge,
            ];
            let black = [0.0015, 0.0015, 0.0017];
            let on1 = on.min(1.0);
            let mut c = [0.0f32; 3];
            for k in 0..3 {
                c[k] = clear[k] * (1.0 - painted) + black[k] * painted;
                // A lit tube shows the gas color through the glass even before its glow.
                c[k] = c[k] * (1.0 - on1) + 0.12 * on1 * self.color[k];
            }
            base = c;
            // Clear glass passes most of the wall in the middle and is denser at its rims.
            let clear_op = 0.35 + 0.65 * edge;
            opacity = painted + (1.0 - painted) * (clear_op + (1.0 - clear_op) * on1);
            // Black paint is matte; glass is glossy.
            sheen = spec * self.glass * (1.0 - 0.8 * painted);
            if on > 0.0 {
                // The gas column is brightest through the middle of the tube.
                let prof = 0.3 + 0.55 * z * z + 1.1 * z.powi(10);
                e = scale3(self.color, on * prof * cov_tube);
            }
        }
        let mut pc = [0.0f32; 3];
        for k in 0..3 {
            pc[k] = (base[k] * opacity + sheen) * cov;
        }
        let mut alpha = opacity * cov;
        if clip.0 > 0.0 && cov_tube > 0.0 && !in_boot {
            // A dark wire tie across the tube.
            let k = clip.0;
            e = scale3(e, 1.0 - k);
            for v in &mut pc {
                *v = *v * (1.0 - k) + 0.015 * k * cov;
            }
            alpha = alpha * (1.0 - k) + k * cov;
        }
        (pc, alpha, e)
    }
}

#[cfg(test)]
mod tests {
    use crate::register;
    use doodla_core::op::{Array, Env, Registry, Target, Value};
    use doodla_core::{Color, Layer};

    fn run(l: &mut Layer, args: Vec<(&str, Value)>) {
        let mut reg = Registry::new();
        register(&mut reg);
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        reg.call("neon_tube", Target::Layer(l), args, Env::default()).unwrap();
    }

    fn pts(data: Vec<f32>, cols: usize) -> Value {
        Value::Array(Array { shape: vec![data.len() / cols, cols], data })
    }

    #[test]
    fn a_lit_tube_glows_in_its_color_and_lights_the_wall() {
        let mut l = Layer::filled(160, 80, 1.0, Color::rgb(0.3, 0.3, 0.3));
        run(
            &mut l,
            vec![
                ("points", pts(vec![20.0, 40.0, 140.0, 40.0], 2)),
                ("width", Value::Float(10.0)),
                ("electrodes", Value::Bool(false)),
            ],
        );
        let core = l.pixel(80, 40);
        let wall = l.pixel(80, 70);
        let far = l.pixel(2, 2);
        assert!(core[0] > 0.9, "core {core:?}");
        assert!(wall[0] > wall[2] + 0.05, "wall should be lit red: {wall:?}");
        assert!(wall[0] > far[0]);
    }

    #[test]
    fn painted_sections_stay_dark() {
        let mut l = Layer::filled(160, 60, 1.0, Color::rgb(0.3, 0.3, 0.3));
        let p = pts(vec![10.0, 30.0, 1.0, 70.0, 30.0, 1.0, 80.0, 30.0, 0.0, 150.0, 30.0, 0.0], 3);
        run(
            &mut l,
            vec![
                ("points", p),
                ("width", Value::Float(10.0)),
                ("glow", Value::Float(0.0)),
                ("spill", Value::Float(0.0)),
                ("bend", Value::Float(0.0)),
            ],
        );
        assert!(l.pixel(40, 30)[0] > 0.8);
        assert!(l.pixel(130, 30)[0] < 0.2, "{:?}", l.pixel(130, 30));
    }

    #[test]
    fn switched_off_tubes_are_glass() {
        let mut l = Layer::filled(100, 40, 1.0, Color::rgb(0.1, 0.1, 0.1));
        run(
            &mut l,
            vec![
                ("points", pts(vec![10.0, 20.0, 90.0, 20.0], 2)),
                ("width", Value::Float(12.0)),
                ("brightness", Value::Float(0.0)),
            ],
        );
        let c = l.pixel(50, 20);
        assert!(c[0] < 0.7 && c[0] > 0.1, "{c:?}");
    }
}
