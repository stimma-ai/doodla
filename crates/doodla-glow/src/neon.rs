//! Neon tubing: bent glass tubes of glowing gas mounted off a wall.
//!
//! Each tube is shaded as a glass cylinder seen from the front: the gas column is
//! brightest down the middle where the light passes through the most gas, the core
//! runs to white, the glass carries a highlight, and the tube's light spills onto
//! the wall behind it, lighting the wall's own colors. Painted-out runs (crossovers
//! bent behind the letters, and sections with a brightness of 0) are black glass;
//! open tube ends carry dark electrode boots; supports clip the tube to the wall.

use crate::beam::{FLICKER, GLOW, LINEAR, SEED, color3, flicker_gain};
use crate::geom::{P2, dist, fillet};
use crate::input;
use crate::light::{self, LightBuf, scale3};
use doodla_core::blur::{self, Edge};
use doodla_core::op::{
    MAX_BYTES, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value, check_alloc, check_count, check_grid,
};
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
          successive paths with painted-out crossovers behind the sign. text= bends the words in script \
          (or block) lettering, fitted and centered on the document, joined like a sign maker would.\n\n\
          Examples:\n\
          p.background(26, 14, 12); p.neon_tube(text=\"Open\", color=\"hotpink\")  # a sign on a dark wall\n\
          p.neon_tube(text=\"BAR\", font=\"block\", color=\"#3ab4ff\", supports=200)\n\
          p.neon_tube(dd.vector_text(\"Neon\", 500, 620, font_size=240, align=\"center\", style=\"script\"), connect=True)",
    params: &[
        ParamSpec::new("points", ParamKind::Any, doodla_core::op::DefaultValue::None).placed().doc(
            "The tube paths in document units: an (N, 2) array of x, y, a list of them, a Path, an SVG path \
             string, or letter outlines. A third column of 0 paints a run out. Curves are easiest as Paths: \
             dd.Path().move_to(x, y).arc_to(...), dd.Path.circle(x, y, r), and boolean shapes such as a \
             crescent, dd.Path.circle(500, 400, 120) - dd.Path.circle(550, 370, 110).",
        ),
        ParamSpec::str("text", "")
            .doc("Words to bend in tube, fitted and centered on the document (instead of points)."),
        ParamSpec::choice("font", &["script", "block"], "script")
            .doc("Lettering for text=: flowing script or block capitals."),
        ParamSpec::color("color", "#ff3b22")
            .doc("Color of the light: neon gas burns red-orange, argon blue; coated tubes give any color."),
        ParamSpec::length("diameter", 12.0)
            .optional()
            .range(0.0, 1e5)
            .sweep(4.0, 30.0)
            .doc("Outer diameter of the tube; default 12, or with text= a share of the letter height."),
        ParamSpec::float("brightness", 1.0)
            .range(0.0, 50.0)
            .sweep(0.0, 3.0)
            .doc("How bright the gas burns; 0 is switched off."),
        ParamSpec::length("bend", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Radius tube corners are bent to; default about the tube's width."),
        ParamSpec::bool("connect", false)
            .optional()
            .doc("Join each path to the next with a painted-out crossover; default on for text=."),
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
        ParamSpec::float("t", 0.0)
            .optional()
            .range(-1e9, 1e9)
            .sweep(0.0, 1.0)
            .doc("Time in seconds; drives the flicker."),
        SEED,
        LINEAR,
    ],
    run: neon_tube,
};

/// Most tubes `connect=` may join (finding crossovers compares every pair).
const MAX_CONNECT: usize = 20_000;

/// Most points the tubes may hold once their corners are bent.
const MAX_BENT_POINTS: usize = 16_000_000;

/// Most (segment, band of rows) pairs the nearest-tube search may list.
const MAX_BUCKET_ENTRIES: usize = 1 << 25;

/// The halo and wall-spill scales of a tube with glow radius `r` pixels.
fn spill_scales(r: f32, spill: f32) -> ([f32; 3], [f32; 3]) {
    ([r * 0.35, r, r * 2.2], [0.5 * spill, 0.9 * spill, 0.9 * spill])
}

fn halo_scales(r: f32, g: f32) -> ([f32; 3], [f32; 3]) {
    ([r * 0.1, r * 0.35, r], [0.2 * g, 0.3 * g, 0.22 * g])
}

/// Shadow deviation and offset (pixels) for a tube of radius `rad` pixels.
fn shadow_geom(rad: f32) -> (f32, (f32, f32)) {
    (rad * 0.9, (rad * 0.8, rad * 1.3))
}

/// Tube width in pixels: the argument, or for text a share of the fitted letters.
fn tube_width(p: &Params, lines: &[input::Line], density: f64) -> f32 {
    if p.is_set("diameter") || p.s("text").is_empty() {
        return if p.is_set("diameter") { p.len("diameter") as f32 } else { (12.0 * density) as f32 };
    }
    // Letters drawn with tube about a fourteenth of their height read as a sign.
    let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
    for q in lines.iter().flat_map(|l| l.pts.iter()) {
        y0 = y0.min(q[1]);
        y1 = y1.max(q[1]);
    }
    let lines_n = p.s("text").split('\n').count().max(1) as f64;
    (((y1 - y0).max(0.0) / lines_n / 14.0).max(1.0) * density) as f32
}

fn neon_reach(p: &Params) -> f64 {
    let r = p.len("glow_radius") as f32;
    let width = if p.is_set("diameter") { p.len("diameter") } else { 12.0 * p.density() };
    let lit = p.f("brightness") > 0.0 && r > 0.0;
    let mut reach = 0.0f64;
    let spill = p.f("spill") as f32;
    if lit && spill > 0.0 {
        let (s, w) = spill_scales(r, spill);
        reach = reach.max(light::scatter_reach(&s, &w));
    }
    let g = p.f("glow") as f32;
    if lit && g > 0.0 {
        let (s, w) = halo_scales(r, g);
        reach = reach.max(light::scatter_reach(&s, &w));
    }
    if p.f("shadow") > 0.0 {
        let (sigma, off) = shadow_geom((width as f32 * 0.5).max(0.5));
        reach = reach.max((off.0.hypot(off.1) + (3.5 * sigma).ceil() + 3.0) as f64);
    }
    // Text is fitted to the document: unknown from the arguments alone.
    if !p.s("text").is_empty() && !p.is_set("diameter") {
        return f64::INFINITY;
    }
    reach
}

/// Declares how far `neon_tube` reads around a pixel.
pub(crate) fn set_reach(reg: &mut doodla_core::op::Registry) {
    reg.set_reach("neon_tube", doodla_core::op::Reach::Fn(neon_reach));
}

fn neon_tube(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let lines = crate::beam::paths_or_text(ctx, p, "neon_tube: points", p.s("font"), 0.45)?;
    let r_doc = p.len("glow_radius");
    ctx.check_count_f64("glow_radius in pixels", r_doc, crate::beam::MAX_GLOW_PX)?;
    let text_mode = !p.s("text").is_empty();
    let linear = p.b("linear");
    let seed = p.seed("seed");
    let t = p.f_or("t", 0.0);
    let flick = p.f("flicker") as f32;
    let width = tube_width(p, &lines, ctx.density);
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let rad = (width * 0.5).max(0.5);
    let bend = if p.is_set("bend") { p.len("bend") as f32 } else { width * 1.1 };
    let connect = if p.is_set("connect") { p.b("connect") } else { text_mode };
    let electrodes = p.b("electrodes");
    if connect {
        check_count("neon_tube", "tubes joined by connect", lines.len(), MAX_CONNECT)?;
    }

    // Runs: connectors first (underneath), then the tubes in order.
    let mut tubes: Vec<Run> = Vec::with_capacity(lines.len());
    let n = lines.len();
    let mut bent = 0usize;
    for (i, l) in lines.iter().enumerate() {
        let px = l.to_px(layer);
        let lv: Vec<f32> = (0..l.pts.len()).map(|k| l.level_at(k)).collect();
        let (pts, lit) = fillet(&px, &lv, bend);
        bent += pts.len();
        check_count("neon_tube", "points after bending corners", bent, MAX_BENT_POINTS)?;
        let closed = input::is_closed(&pts);
        let boots = if !electrodes || closed {
            (false, false)
        } else if connect {
            (i == 0, i == n - 1)
        } else {
            (true, true)
        };
        let gain = flicker_gain(seed, i as i64, t, flick);
        tubes.push(make_run(pts, lit, false, boots, gain));
    }
    let mut behind = if connect { route_crossovers(&tubes, width) } else { Vec::new() };
    behind.extend(tubes);
    let runs = behind;

    // Tight bounding box of all runs, padded by reach.
    let reach = rad * 1.5 + 1.0;
    let cover_r = rad * 1.3 + 1.0;
    let (mut rmin_x, mut rmin_y, mut rmax_x, mut rmax_y) =
        (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for r in &runs {
        for &pt in &r.pts {
            rmin_x = rmin_x.min(pt[0]);
            rmin_y = rmin_y.min(pt[1]);
            rmax_x = rmax_x.max(pt[0]);
            rmax_y = rmax_y.max(pt[1]);
        }
    }
    if !rmin_x.is_finite() || w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let tx0 = (rmin_x - reach).floor().clamp(0.0, w as f32) as usize;
    let ty0 = (rmin_y - reach).floor().clamp(0.0, h as f32) as usize;
    let tx1 = (rmax_x + reach).ceil().clamp(0.0, w as f32) as usize;
    let ty1 = (rmax_y + reach).ceil().clamp(0.0, h as f32) as usize;
    let (tw, th) = (tx1.saturating_sub(tx0), ty1.saturating_sub(ty0));

    let color = color3(p.color("color"), linear);
    let brightness = p.f("brightness") as f32;
    let glass = p.f("glass") as f32;
    let boot_len = width * 1.6;
    let spacing = p.len("supports") as f32;
    let shadow = p.f("shadow") as f32;

    // Shading inside [tx0..tx1, ty0..ty1]: tube paint (linear rgb + coverage), its
    // coverage for the shadow, and gas emission. The nearest tube is found band by band.
    let mut emit = LightBuf::try_like(layer, "neon_tube")?;
    let crop = check_grid("neon_tube", "tube area", tw, th, usize::MAX)?;
    check_alloc("neon_tube", "tube paint", crop, 4 * std::mem::size_of::<f32>(), MAX_BYTES)?;
    let mut paint = vec![0.0f32; crop * 4];
    let mut cover = if shadow > 0.0 { vec![0.0f32; crop] } else { Vec::new() };
    if crop > 0 {
        emit.expand_bounds(tx0, ty0, tx1, ty1);
        let buckets = bucket(&runs, ty0, th, reach)?;
        let shade_ctx = Shade { runs: &runs, color, brightness, glass, rad, boot_len, spacing };
        let emit_ptr = emit.data.as_mut_ptr() as usize;
        let cov_ptr = cover.as_mut_ptr() as usize;
        let has_cov = shadow > 0.0;
        par::bands_mut(&mut paint, tw * 4, BAND, |ly0, pband| {
            let rows = pband.len() / (tw * 4);
            let hits = band_hits(&runs, &buckets[ly0 / BAND], tx0, ty0, tw, ly0, rows, reach, cover_r);
            for j in 0..rows {
                let ly = ly0 + j;
                let y = ty0 + ly;
                // SAFETY: each band covers its own rows `ly`, which map to distinct rows `y`
                // of `emit` and distinct rows of `cover`.
                let erow =
                    unsafe { std::slice::from_raw_parts_mut((emit_ptr as *mut f32).add((y * w + tx0) * 4), tw * 4) };
                let prow = &mut pband[j * tw * 4..(j + 1) * tw * 4];
                let hrow = &hits[j * tw..(j + 1) * tw];
                for lx in 0..tw {
                    let hit = hrow[lx];
                    if hit.run == u32::MAX {
                        continue;
                    }
                    let (pc, cov, e) = shade_ctx.shade(&hit);
                    let o = lx * 4;
                    prow[o..o + 3].copy_from_slice(&pc);
                    prow[o + 3] = cov;
                    erow[o..o + 3].copy_from_slice(&e);
                }
                if has_cov {
                    let crow = unsafe { std::slice::from_raw_parts_mut((cov_ptr as *mut f32).add(ly * tw), tw) };
                    for lx in 0..tw {
                        crow[lx] = prow[lx * 4 + 3];
                    }
                }
            }
        });
    }

    // Shadow of the tubes on the wall in room light, blurred inside a padded tube box
    // whose corner sits on the document grid the blur reduces on, so a region render
    // blurs exactly as the full one does.
    let (shadow_sigma, off) = shadow_geom(rad);
    let org = input::origin_px(layer);
    let shade_map = (shadow > 0.0 && crop > 0).then(|| -> Result<_> {
        let pad = (shadow_sigma * 3.5).ceil() as i64 + 2;
        let mut align = 1i64;
        while shadow_sigma / align as f32 >= 8.0 {
            align *= 2;
        }
        let (ox, oy) = (org[0] as i64, org[1] as i64);
        let gx0 = (ox + tx0 as i64 - pad).div_euclid(align) * align - ox;
        let gy0 = (oy + ty0 as i64 - pad).div_euclid(align) * align - oy;
        let (sw, sh) = ((tx1 as i64 + pad - gx0) as usize, (ty1 as i64 + pad - gy0) as usize);
        let n = check_grid("neon_tube", "shadow", sw, sh, usize::MAX)?;
        check_alloc("neon_tube", "shadow", n, std::mem::size_of::<f32>(), MAX_BYTES)?;
        let mut c = vec![0.0f32; n];
        let (dx, dy) = ((tx0 as i64 - gx0) as usize, (ty0 as i64 - gy0) as usize);
        for ly in 0..th {
            c[(ly + dy) * sw + dx..(ly + dy) * sw + dx + tw].copy_from_slice(&cover[ly * tw..(ly + 1) * tw]);
        }
        blur::gaussian_planes::<1>(&mut c, sw, sh, shadow_sigma, shadow_sigma, Edge::Transparent);
        Ok((gx0 as isize, gy0 as isize, sw, sh, c))
    });
    let shade_map = shade_map.transpose()?;
    drop(cover);

    // One shared Gaussian pyramid of `emit` serves both wall spill and tube halo.
    let spill = p.f("spill") as f32;
    let g = p.f("glow") as f32;
    let glow_r = r_doc as f32;
    let need_wall = spill > 0.0 && brightness > 0.0 && glow_r > 0.0;
    let need_halo = g > 0.0 && brightness > 0.0 && glow_r > 0.0;
    let max_sigma = if need_wall {
        glow_r * 2.2
    } else if need_halo {
        glow_r
    } else {
        0.0
    };
    let pyr = if max_sigma > 0.0 { light::Pyramid::build(&emit, max_sigma) } else { None };
    let (wall_tight, wall_half) = match (&pyr, need_wall) {
        (Some(py), true) => {
            let (s, wt) = spill_scales(glow_r, spill);
            py.eval(&emit, &s, &wt)
        }
        _ => (None, None),
    };
    let (halo_tight, halo_half) = match (&pyr, need_halo) {
        (Some(py), true) => {
            let (s, wt) = halo_scales(glow_r, g);
            py.eval(&emit, &s, &wt)
        }
        _ => (None, None),
    };
    let whiten = p.f("whiten") as f32;
    let off_ix = off.0.round() as isize;
    let off_iy = off.1.round() as isize;

    // Single fused pass: wall shadow + wall spill + tube glass + gas emission + halo + expose.
    par::rows_mut_init(
        &mut layer.data,
        w * 4,
        || (vec![0.0f32; w * 4], vec![0.0f32; w * 4]),
        |(wrow, hrow), y, row| {
            if let Some(wb) = &wall_half {
                wb.upsample_row(y, w, wrow);
            }
            if let Some(hb) = &halo_half {
                hb.upsample_row(y, w, hrow);
            }
            let (has_wall_half, has_halo_half) = (wall_half.is_some(), halo_half.is_some());
            let in_tube_y = y >= ty0 && y < ty1;
            let in_shadow_y = shade_map.as_ref().is_some_and(|&(_, sy0, _, sh, _)| {
                let sy = y as isize - off_iy - sy0;
                sy >= 0 && (sy as usize) < sh
            });
            let in_wt_y = wall_tight.as_ref().is_some_and(|&(b, _)| y >= b[1] && y < b[3]);
            let in_ht_y = halo_tight.as_ref().is_some_and(|&(b, _)| y >= b[1] && y < b[3]);
            if !in_tube_y && !in_shadow_y && !has_wall_half && !has_halo_half && !in_wt_y && !in_ht_y {
                return;
            }
            if linear {
                doodla_core::color::to_linear_premul(row);
            }
            let erow = &emit.data[y * w * 4..(y + 1) * w * 4];
            let prow = if in_tube_y { Some(&paint[(y - ty0) * tw * 4..(y - ty0 + 1) * tw * 4]) } else { None };
            for x in 0..w {
                let o = x * 4;
                let a = row[o + 3].clamp(0.0, 1.0);
                // Convert premultiplied `row` to straight wall reflectance `c`.
                let wall = if a > 0.0 {
                    let inv_a = 1.0 / a;
                    [row[o] * inv_a, row[o + 1] * inv_a, row[o + 2] * inv_a]
                } else {
                    [0.0; 3]
                };
                let mut c = wall;
                if let Some(&(sx0, sy0, sw, sh, ref sm)) = shade_map.as_ref() {
                    let sx = x as isize - off_ix - sx0;
                    let sy = y as isize - off_iy - sy0;
                    if sx >= 0 && sy >= 0 && (sx as usize) < sw && (sy as usize) < sh {
                        let k = 1.0 - shadow * 0.75 * sm[sy as usize * sw + sx as usize];
                        c[0] *= k;
                        c[1] *= k;
                        c[2] *= k;
                    }
                }
                if has_wall_half || in_wt_y {
                    let mut wl = if has_wall_half { [wrow[o], wrow[o + 1], wrow[o + 2]] } else { [0.0; 3] };
                    if let Some(&(b, ref wt)) = wall_tight.as_ref() {
                        if y >= b[1] && y < b[3] && x >= b[0] && x < b[2] {
                            let to = ((y - b[1]) * (b[2] - b[0]) + (x - b[0])) * 4;
                            wl[0] += wt[to];
                            wl[1] += wt[to + 1];
                            wl[2] += wt[to + 2];
                        }
                    }
                    // The wall reflects the spill up to white, never dimming a brighter wall.
                    for k in 0..3 {
                        c[k] = (c[k] + c[k] * wl[k]).min(wall[k].max(1.0));
                    }
                }
                // Composite tube over wall.
                let (mut under, mut na) = match prow {
                    Some(pr) if x >= tx0 && x < tx1 => {
                        let po = (x - tx0) * 4;
                        let cov = pr[po + 3];
                        let na = cov + a * (1.0 - cov);
                        let inv_c = a * (1.0 - cov);
                        ([pr[po] + c[0] * inv_c, pr[po + 1] + c[1] * inv_c, pr[po + 2] + c[2] * inv_c], na)
                    }
                    _ => ([c[0] * a, c[1] * a, c[2] * a], a),
                };
                // Add emission + halo and expose.
                let mut l = [erow[o], erow[o + 1], erow[o + 2]];
                if has_halo_half {
                    l[0] += hrow[o];
                    l[1] += hrow[o + 1];
                    l[2] += hrow[o + 2];
                }
                if let Some(&(b, ref ht)) = halo_tight.as_ref() {
                    if y >= b[1] && y < b[3] && x >= b[0] && x < b[2] {
                        let to = ((y - b[1]) * (b[2] - b[0]) + (x - b[0])) * 4;
                        l[0] += ht[to];
                        l[1] += ht[to + 1];
                        l[2] += ht[to + 2];
                    }
                }
                let mut px = [under[0], under[1], under[2], na];
                light::expose_pixel(&mut px, l, whiten);
                under = [px[0], px[1], px[2]];
                na = px[3];
                row[o] = under[0];
                row[o + 1] = under[1];
                row[o + 2] = under[2];
                row[o + 3] = na;
            }
            if linear {
                doodla_core::color::to_srgb_premul(row);
            }
        },
    );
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

/// Routes painted-out behind-the-glass crossovers between `tubes` the way a sign maker
/// bends them: strokes that touch or cross an existing run (such as crossbars on `E`, `A`,
/// `F`, `H`, `T`, `t`) double back hidden behind the lit glass, while detached runs (next
/// letter or floating dot) link across the shortest clear gap, preferring the baseline on
/// parallel vertical edges so crossovers never slash through letter interiors.
fn route_crossovers(tubes: &[Run], width: f32) -> Vec<Run> {
    if tubes.len() < 2 {
        return Vec::new();
    }
    let boxes: Vec<[f32; 4]> = tubes.iter().map(|r| poly_bbox(&r.pts)).collect();
    let touch_lim = (width * 0.75).max(1.0);
    let tie_eps = (width * 0.15).max(0.5);
    let mut behind = Vec::new();

    for i in 1..tubes.len() {
        let cur = &tubes[i].pts;
        if cur.len() < 2 {
            continue;
        }
        let cb = boxes[i];
        let mut best_d = f32::INFINITY;
        let mut best_y = f32::NEG_INFINITY;
        let mut best_pair: Option<(P2, P2)> = None;

        // Check previously placed runs (most recent first so immediate neighbors win fast).
        for j in (0..i).rev() {
            if bbox_dist(boxes[j], cb) > best_d + tie_eps {
                continue;
            }
            if let Some((pa, pb, d)) = poly_closest_pair(&tubes[j].pts, cur, best_d + tie_eps, tie_eps) {
                let my = 0.5 * (pa[1] + pb[1]);
                let better = d + tie_eps < best_d || ((d - best_d).abs() <= tie_eps && my > best_y);
                if better {
                    best_d = best_d.min(d);
                    best_y = my;
                    best_pair = Some((pa, pb));
                    if best_d <= touch_lim {
                        break;
                    }
                }
            }
        }
        if let Some((pa, pb)) = best_pair {
            if best_d > touch_lim {
                behind.push(make_run(vec![pa, pb], vec![0.0, 0.0], true, (false, false), 1.0));
            }
        }
    }
    behind
}

fn poly_bbox(pts: &[P2]) -> [f32; 4] {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &p in pts {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    [x0, y0, x1, y1]
}

#[inline]
fn bbox_dist(a: [f32; 4], b: [f32; 4]) -> f32 {
    let dx = (a[0] - b[2]).max(b[0] - a[2]).max(0.0);
    let dy = (a[1] - b[3]).max(b[1] - a[3]).max(0.0);
    (dx * dx + dy * dy).sqrt()
}

fn poly_closest_pair(a: &[P2], b: &[P2], max_d: f32, tie_eps: f32) -> Option<(P2, P2, f32)> {
    let mut best_d = max_d;
    let mut best_y = f32::NEG_INFINITY;
    let mut best: Option<(P2, P2)> = None;
    for sa in a.windows(2) {
        let ab = [sa[0][0].min(sa[1][0]), sa[0][1].min(sa[1][1]), sa[0][0].max(sa[1][0]), sa[0][1].max(sa[1][1])];
        for sb in b.windows(2) {
            let bb = [sb[0][0].min(sb[1][0]), sb[0][1].min(sb[1][1]), sb[0][0].max(sb[1][0]), sb[0][1].max(sb[1][1])];
            if bbox_dist(ab, bb) > best_d + tie_eps {
                continue;
            }
            let (pa, pb, d) = seg_seg_closest(sa[0], sa[1], sb[0], sb[1], tie_eps);
            let my = 0.5 * (pa[1] + pb[1]);
            if d + tie_eps < best_d || ((d - best_d).abs() <= tie_eps && my > best_y) {
                best_d = best_d.min(d);
                best_y = my;
                best = Some((pa, pb));
                if best_d == 0.0 {
                    return Some((pa, pb, 0.0));
                }
            }
        }
    }
    best.map(|(pa, pb)| (pa, pb, best_d))
}

#[inline]
fn pt_seg_closest(p: P2, a: P2, b: P2) -> (P2, f32) {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 1e-12 { ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2 } else { 0.0 }.clamp(0.0, 1.0);
    let q = [a[0] + dx * t, a[1] + dy * t];
    (q, dist(p, q))
}

#[inline]
fn cross2(a: P2, b: P2, c: P2) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn segs_intersect(a0: P2, a1: P2, b0: P2, b1: P2) -> bool {
    let d1 = cross2(b0, b1, a0);
    let d2 = cross2(b0, b1, a1);
    let d3 = cross2(a0, a1, b0);
    let d4 = cross2(a0, a1, b1);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}

fn seg_seg_closest(a0: P2, a1: P2, b0: P2, b1: P2, tie_eps: f32) -> (P2, P2, f32) {
    if segs_intersect(a0, a1, b0, b1) {
        let mid = [0.5 * (a0[0] + a1[0]), 0.5 * (a0[1] + a1[1])];
        return (mid, mid, 0.0);
    }
    let (qb0, d0) = pt_seg_closest(a0, b0, b1);
    let (qb1, d1) = pt_seg_closest(a1, b0, b1);
    let (qa0, d2) = pt_seg_closest(b0, a0, a1);
    let (qa1, d3) = pt_seg_closest(b1, a0, a1);
    let cands = [(a0, qb0, d0), (a1, qb1, d1), (qa0, b0, d2), (qa1, b1, d3)];
    let mut best = cands[0];
    let mut best_y = 0.5 * (best.0[1] + best.1[1]);
    for c in cands.into_iter().skip(1) {
        let cy = 0.5 * (c.0[1] + c.1[1]);
        if c.2 + tie_eps < best.2 || ((c.2 - best.2).abs() <= tie_eps && cy > best_y) {
            best = c;
            best_y = cy;
        }
    }
    best
}

/// For each band of `BAND` rows of the tube box (from row `ty0`, `th` rows), the
/// segments `(run, segment)` that come within `reach` of it, in drawing order.
fn bucket(runs: &[Run], ty0: usize, th: usize, reach: f32) -> Result<Vec<Vec<(u32, u32)>>> {
    let nb = th.div_ceil(BAND);
    let mut buckets: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nb];
    if nb == 0 {
        return Ok(buckets);
    }
    let (fy0, fy1) = (ty0 as f32, (ty0 + th) as f32);
    let mut entries = 0usize;
    for (ri, r) in runs.iter().enumerate() {
        for si in 0..r.pts.len().saturating_sub(1) {
            let (a, b) = (r.pts[si], r.pts[si + 1]);
            let (y0, y1) = (a[1].min(b[1]) - reach, a[1].max(b[1]) + reach);
            if y1 < fy0 || y0 > fy1 {
                continue;
            }
            let b0 = ((y0 - fy0).max(0.0) as usize) / BAND;
            let b1 = (((y1 - fy0).min(th as f32 - 1.0).max(0.0) as usize) / BAND).min(nb - 1);
            entries += b1 + 1 - b0;
            check_count("neon_tube", "tube segments per band", entries, MAX_BUCKET_ENTRIES)?;
            for bk in buckets.iter_mut().take(b1 + 1).skip(b0) {
                bk.push((ri as u32, si as u32));
            }
        }
    }
    Ok(buckets)
}

/// For `rows` rows of the tube box starting at box row `ly0`, the nearest point of the
/// topmost run within `reach` pixels of every pixel. A later run takes a pixel where it
/// covers it (within `cover_r`).
#[allow(clippy::too_many_arguments)]
fn band_hits(
    runs: &[Run],
    segs: &[(u32, u32)],
    tx0: usize,
    ty0: usize,
    tw: usize,
    ly0: usize,
    rows: usize,
    reach: f32,
    cover_r: f32,
) -> Vec<Hit> {
    let mut band = vec![NONE; tw * rows];
    let reach2 = reach * reach;
    for &(ri, si) in segs {
        let r = &runs[ri as usize];
        let (a, b) = (r.pts[si as usize], r.pts[si as usize + 1]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l2 = (dx * dx + dy * dy).max(1e-12);
        let inv_l2 = 1.0 / l2;
        let len = l2.sqrt();
        let xs_f = (a[0].min(b[0]) - reach - tx0 as f32).floor().max(0.0) as usize;
        let xe_f = ((a[0].max(b[0]) + reach - tx0 as f32).ceil().max(0.0) as usize).min(tw);
        if xs_f >= xe_f {
            continue;
        }
        let min_y = a[1].min(b[1]) - reach;
        let max_y = a[1].max(b[1]) + reach;
        let li = si as usize;
        let lit0 = r.lit[li];
        let dlit = r.lit[li + 1] - lit0;
        let acc0 = r.acc[li];
        for j in 0..rows {
            let py = (ty0 + ly0 + j) as f32 + 0.5;
            if py < min_y || py > max_y {
                continue;
            }
            let ry = py - a[1];
            let ry_dy = ry * dy;
            let row = &mut band[j * tw..(j + 1) * tw];
            for lx in xs_f..xe_f {
                let px = (tx0 + lx) as f32 + 0.5;
                let t = (((px - a[0]) * dx + ry_dy) * inv_l2).clamp(0.0, 1.0);
                let vx = px - (a[0] + dx * t);
                let vy = py - (a[1] + dy * t);
                let d2 = vx * vx + vy * vy;
                if d2 > reach2 {
                    continue;
                }
                let d = d2.sqrt();
                let cur = &mut row[lx];
                let take = if cur.run == ri || cur.run == u32::MAX {
                    d < cur.d
                } else {
                    d <= cover_r || (cur.d > cover_r && d < cur.d)
                };
                if take {
                    let inv = if d > 1e-6 { 1.0 / d } else { 0.0 };
                    *cur = Hit { d, nx: vx * inv, ny: vy * inv, lit: lit0 + dlit * t, s: acc0 + t * len, run: ri };
                }
            }
        }
    }
    band
}

#[inline]
fn fast_spec(ndh: f32) -> f32 {
    let p2 = ndh * ndh;
    let p4 = p2 * p2;
    let p8 = p4 * p4;
    let p12 = p8 * p4;
    let p16 = p8 * p8;
    let p32 = p16 * p16;
    let p64 = p32 * p32;
    let p90 = p64 * p16 * p8 * p2;
    p90 * 0.9 + p12 * 0.06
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
        // Normalized half-vector for light [-0.36, -0.62, 0.70] + view [0, 0, 1].
        const HV: [f32; 3] = [-0.195_099_1, -0.336_004, 0.921_301_3];
        let ndh = (hit.nx * r * HV[0] + hit.ny * r * HV[1] + z * HV[2]).max(0.0);
        let spec = fast_spec(ndh);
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
            let painted = if run.behind { 1.0 } else { 1.0 - lit };
            let r2 = r * r;
            let edge = r2 * r2;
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
                let z2 = z * z;
                let z4 = z2 * z2;
                let z10 = z4 * z4 * z2;
                let prof = 0.3 + 0.55 * z2 + 1.1 * z10;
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
                ("diameter", Value::Float(10.0)),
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
                ("diameter", Value::Float(10.0)),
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
                ("diameter", Value::Float(12.0)),
                ("brightness", Value::Float(0.0)),
            ],
        );
        let c = l.pixel(50, 20);
        assert!(c[0] < 0.7 && c[0] > 0.1, "{c:?}");
    }

    #[test]
    fn touching_letter_strokes_have_no_exposed_crossovers() {
        for word in ["E", "A", "H", "T", "F"] {
            let lines = crate::font::layout(word, 0.0, 100.0, 100.0, 0.25, 1.5, "left", 0.0);
            let tubes: Vec<super::Run> = lines
                .into_iter()
                .map(|ln| {
                    let pts: Vec<crate::geom::P2> = ln.into_iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
                    let n = pts.len();
                    super::make_run(pts, vec![1.0; n], false, (true, true), 1.0)
                })
                .collect();
            let behind = super::route_crossovers(&tubes, 10.0);
            assert!(
                behind.is_empty(),
                "letter {word:?} has touching strokes and should not emit exposed crossovers, got {}",
                behind.len()
            );
        }
        // Two separate letters ("E A") emit exactly one bridge between them.
        let ea = crate::font::layout("EA", 0.0, 100.0, 100.0, 0.25, 1.5, "left", 0.0);
        let tubes: Vec<super::Run> = ea
            .into_iter()
            .map(|ln| {
                let pts: Vec<crate::geom::P2> = ln.into_iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
                let n = pts.len();
                super::make_run(pts, vec![1.0; n], false, (true, true), 1.0)
            })
            .collect();
        let behind = super::route_crossovers(&tubes, 10.0);
        assert_eq!(behind.len(), 1, "expected 1 bridge between E and A, got {}", behind.len());
    }
}
