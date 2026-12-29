//! Sourceless vapor: fog, mist and haze (with light shafts and dust motes in the
//! light), and skies of clouds. Both drift with the wind and evolve slowly, evaluated
//! in closed form at time `t`.

use crate::fast_noise::{Fbm3Plane, grad2, seed_key};
use crate::shade::{self, Lighting, bilinear};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{hash3, unit_f32};
use doodla_core::{Field, Layer, Result, par};

const fn opt_len(name: &'static str) -> ParamSpec {
    ParamSpec::new(name, ParamKind::Length, DefaultValue::None)
}

fn or(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.f(name) } else { default }
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------------------
// fog

/// Fog, mist or haze.
pub const FOG: OpSpec = OpSpec {
    name: "fog",
    family: "smoke",
    kind: OpKind::Material,
    doc: "Lays fog over the layer: ground fog pooling low with a soft drifting top, patchy mist, or an even haze. \
          Give a light position to get shafts of light through the fog where occluders let it pass, and dust \
          motes glinting in the light. t drifts and evolves it.\n\n\
          Examples:\n\
          p.fog(t=t)  # ground fog over the lower half of the scene\n\
          p.fog(kind=\"haze\", light_position=(900, -100), dust=0.5, t=t)  # shafts through the dark parts\n\
          p.fog(kind=\"mist\", patchiness=0.8, density=0.6, t=t)  # patchy mist everywhere",
    params: &[
        ParamSpec::choice("kind", &["ground", "mist", "haze"], "ground")
            .doc("ground (pools low with a wavy top), mist (patchy, everywhere), or haze (even and soft)."),
        ParamSpec::float("t", 0.0)
            .optional()
            .range(-1e6, 1e6)
            .sweep(0.0, 20.0)
            .doc("Time in seconds; the fog drifts with the wind."),
        ParamSpec::float("density", 1.0).range(0.0, 50.0).sweep(0.2, 3.0).doc("How thick the fog is."),
        opt_len("top").doc("For ground fog: the height (y) of its top, document units. Default 55% down the canvas."),
        opt_len("height")
            .range(0.0, 1e7)
            .doc("How gradually ground fog fades out above its top. Default 15% of the canvas height."),
        opt_len("scale").range(1e-3, 1e7).doc("Size of the drifting patches and wisps. Default a third of the canvas."),
        ParamSpec::float("patchiness", 0.6)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("0 even, 1 broken into banks and clear gaps."),
        opt_len("wind").range(-1e7, 1e7).doc("Drift speed to the right, document units per second. Default slow."),
        ParamSpec::color("color", "#dde1e6").doc("Fog color in the ambient light."),
        ParamSpec::point("light_position")
            .geo(doodla_core::op::Geo::None)
            .doc("(x, y) of a light shining through the fog (it may be off canvas). No light, no shafts."),
        ParamSpec::float("shafts", 1.0).range(0.0, 50.0).sweep(0.0, 3.0).doc("Brightness of the light in the fog."),
        ParamSpec::color("light_color", "#fff0d2").doc("Color of the light."),
        ParamSpec::new("occluder", ParamKind::Any, DefaultValue::None).doc(
            "What blocks the light: a Field (1 solid) or a Layer's alpha. Default: the dark parts of the layer being \
             drawn on (silhouettes against a bright sky).",
        ),
        ParamSpec::float("dust", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Dust motes glinting in the light: 0 none, 1 many."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
        crate::LINEAR,
    ],
    run: fog_op,
};

struct FogShape {
    kind: u8,
    density: f32,
    top: f32,
    height: f32,
    scale: f64,
    patch: f32,
    drift: f64,
    noise: Fbm3Plane,
    warp: Fbm3Plane,
}

impl FogShape {
    /// Fog optical depth at a document point.
    #[inline]
    fn at(&self, x: f64, y: f64) -> f32 {
        let s = self.scale;
        // Stretched sideways: fog lies in layers.
        let (u, v) = ((x - self.drift) / s, y / (s * 0.32));
        let wx = self.warp.eval(u * 0.7, v * 0.7) as f64;
        let wy = self.warp.eval(u * 0.7 + 5.2, v * 0.7 + 1.3) as f64;
        let profile = match self.kind {
            0 => {
                // Ground fog: a soft, wavy top over a dense bed.
                let top = self.top + self.height * 0.6 * (wx as f32);
                smoothstep(top - self.height, top + self.height * 0.6, y as f32)
            }
            1 => 1.0,
            _ => 0.75 + 0.25 * smoothstep(self.top - self.height * 4.0, self.top + self.height * 4.0, y as f32),
        };
        if profile <= 0.0 {
            return 0.0;
        }
        // A gentle warp and a smooth transfer: soft banks and gaps, never thin veins
        // (a strong warp of the fine octaves reads as marble).
        let n = self.noise.eval(u + 0.45 * wx, v + 0.3 * wy);
        let bank = smoothstep(-0.6, 0.55, n);
        let patches = (1.0 - self.patch) + self.patch * (0.08 + 1.35 * bank);
        self.density * profile * patches
    }
}

fn occluder_from(layer: &Layer) -> Field {
    // Dark, opaque parts of the layer block the light.
    let data = layer
        .data
        .chunks_exact(4)
        .map(|p| {
            let a = p[3];
            if a <= 1e-4 {
                return 0.0;
            }
            let lum = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) / a;
            a * smoothstep(0.55, 0.2, lum)
        })
        .collect();
    Field::from_data(layer.width, layer.height, layer.extent(), data)
}

fn fog_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let c = crate::canvas_of(ctx)?;
    let long = c.w.max(c.h);
    let t = p.f_or("t", 0.0);
    let scale = or(p, "scale", long / 3.0).max(1e-6);
    let wind = or(p, "wind", long * 0.012);
    let seed = p.seed("seed");
    let kind = match p.s("kind") {
        "ground" => 0,
        "mist" => 1,
        _ => 2,
    };
    let occluder = crate::field_arg(p, "occluder")?;
    let light = p.point_doc("light_position").map(|[x, y]| (x as f32, y as f32));
    let shafts = p.f("shafts") as f32;
    let dust = p.f("dust") as f32;
    let lin = p.b("linear");
    let fog_col = shade::working(p.color("color"), lin);
    let light_col = shade::working(p.color("light_color"), lin);
    let layer = ctx.layer()?;
    let (w, h, d) = (layer.width, layer.height, layer.density);
    let org = layer.origin;
    let drift = wind * t;
    let z = t * 0.03;

    // Fog is soft: evaluate it on a grid of `f x f` document pixels and interpolate.
    // The grid is anchored to the document's pixel grid (not the layer's corner), so a
    // region render samples exactly the same points as a full render.
    let f = ((d * long / 512.0).round() as usize).clamp(1, 4);
    let fd = f as f64;
    let (px0, py0) = ((org.0 * d).round(), (org.1 * d).round());
    let (i0, j0) = ((px0 / fd).floor() - 1.0, (py0 / fd).floor() - 1.0);
    let (gw, gh) = (w.div_ceil(f) + 3, h.div_ceil(f) + 3);
    // Grid coordinate (cell centers at `i + 0.5`) of local pixel `x`, `y`.
    let (gx_off, gy_off) = ((px0 - i0 * fd) as f32, (py0 - j0 * fd) as f32);
    let gorg = (i0 * fd / d, j0 * fd / d);
    let u0 = (gorg.0 - drift) / scale;
    let u1 = (gorg.0 + (gw * f) as f64 / d - drift) / scale;
    let v0 = gorg.1 / (scale * 0.32);
    let v1 = (gorg.1 + (gh * f) as f64 / d) / (scale * 0.32);
    let shape = FogShape {
        kind,
        density: p.f("density") as f32,
        top: or(p, "top", c.y + c.h * 0.55) as f32,
        height: or(p, "height", c.h * 0.15).max(1e-6) as f32,
        scale,
        patch: if kind == 2 { p.f("patchiness") as f32 * 0.4 } else { p.f("patchiness") as f32 },
        drift,
        noise: Fbm3Plane::new_px(seed ^ 0xf06, z, 6.0, scale * 0.32 * d, 0.45, u0 - 1.2, u1 + 1.2, v0 - 0.8, v1 + 0.8),
        warp: Fbm3Plane::new(seed ^ 0xf07, z, 3.0, 0.5, u0 * 0.7, u1 * 0.7 + 5.5, v0 * 0.7, v1 * 0.7 + 1.5),
    };
    let mut fog = vec![0f32; gw * gh];
    par::rows_mut(&mut fog, gw, |j, row| {
        let y = gorg.1 + (j as f64 + 0.5) * fd / d;
        for (i, o) in row.iter_mut().enumerate() {
            *o = shape.at(gorg.0 + (i as f64 + 0.5) * fd / d, y);
        }
    });

    // Light reaching each point through the gaps: how open the way toward the light
    // is, averaged along it (screen-space shafts: openings toward the light send
    // beams outward, occluders cast shadow beams).
    let vis = light.map(|(lx, ly)| {
        let occ: Field = match &occluder {
            Some(o) => (**o).clone(),
            None => occluder_from(layer),
        };
        let occ = occ.on_grid_of(&Layer {
            width: gw,
            height: gh,
            density: d / fd,
            origin: gorg,
            data: Vec::new(),
            dirty_rows: None,
        });
        let (ow, oh) = (occ.width, occ.height);
        let cell = (fd / d) as f32;
        let max_len = 1.5 * long as f32;
        const RAY_STEPS: usize = 120;
        // Rays step up to `max_len / RAY_STEPS` at a time; soften the openings to that
        // scale first so sharp edges (a window frame) do not alias into a plaid.
        let mut open = Field::from_data(
            ow,
            oh,
            doodla_core::Rect::new(0.0, 0.0, ow as f64, oh as f64),
            occ.data.iter().map(|v| (1.0 - v).clamp(0.0, 1.0)).collect(),
        );
        let soft = 0.5 * max_len / cell / RAY_STEPS as f32;
        if soft > 0.6 {
            doodla_core::blur::gaussian_field(&mut open, soft, soft, doodla_core::blur::Edge::Extend);
        }
        let open = open.data;
        let mut v = vec![0f32; gw * gh];
        par::rows_mut(&mut v, gw, |j, row| {
            let py = gorg.1 as f32 + (j as f32 + 0.5) * cell;
            for (i, o) in row.iter_mut().enumerate() {
                let px = gorg.0 as f32 + (i as f32 + 0.5) * cell;
                let (dx, dy) = (lx - px, ly - py);
                let dist = (dx * dx + dy * dy).sqrt().max(1e-6);
                let len = dist.min(max_len);
                let steps = ((len / cell) as usize).clamp(4, RAY_STEPS);
                let st = len / cell / steps as f32;
                let (sx, sy) = (dx / dist, dy / dist);
                let mut acc = 0.0;
                for s in 0..steps {
                    let k = (s as f32 + 0.5) * st;
                    acc += bilinear(&open, ow, oh, i as f32 + 0.5 + sx * k, j as f32 + 0.5 + sy * k);
                }
                let m = acc / steps as f32;
                *o = m * m;
            }
        });
        v
    });

    // Brightness falls off with distance from the light, relative to the canvas
    // center, computed in f64 so far-off lights stay finite.
    let reach2 = (long * 0.5).powi(2);
    let rc2 = light.map_or(0.0, |(lx, ly)| {
        let (cx, cy) = (c.x + c.w * 0.5, c.y + c.h * 0.5);
        (lx as f64 - cx).powi(2) + (ly as f64 - cy).powi(2)
    });
    let dust_cell = (long / 70.0) as f32;
    let dust_r = ((long / 900.0) as f32).max(0.7 / d as f32);
    let dseed = seed ^ 0xd057;
    let inv_f = 1.0 / f as f32;
    let inv_d = 1.0 / d;
    let enc_fog = [shade::encode(fog_col[0], lin), shade::encode(fog_col[1], lin), shade::encode(fog_col[2], lin)];

    par::rows_mut(&mut layer.data, w * 4, |y, dst| {
        let gy = (y as f32 + gy_off + 0.5) * inv_f;
        let py = org.1 + (y as f64 + 0.5) * inv_d;
        for x in 0..w {
            let gx = (x as f32 + gx_off + 0.5) * inv_f;
            let od = bilinear(&fog, gw, gh, gx, gy).max(0.0);
            let alpha = shade::coverage(od);
            if let (Some((lx, ly)), Some(v)) = (light, &vis) {
                let px = org.0 + (x as f64 + 0.5) * inv_d;
                let vv = bilinear(v, gw, gh, gx, gy);
                let r2 = (px - lx as f64).powi(2) + (py - ly as f64).powi(2);
                let fall = ((rc2 + reach2) / (r2 + reach2)) as f32;
                // Light scattered by the fog toward the viewer. Thin fog scatters in
                // proportion to how much of it there is, so no light without coverage.
                let scatter = shafts * vv * fall * (alpha * 0.9 + alpha.min(0.08));
                // Fog: its own color in the ambient light plus the scattered light.
                let (mut a_out, mut rgb) = (alpha, [0f32; 3]);
                if alpha > 0.0 {
                    let inv_a = 1.0 / alpha;
                    for k in 0..3 {
                        let lv = fog_col[k] * alpha + [light_col[0], light_col[1], light_col[2]][k] * scatter;
                        rgb[k] = shade::encode(lv * inv_a, lin) * alpha;
                    }
                }
                // Dust motes glinting in the light, each with the coverage of the speck.
                // Motes fade in with the light (no threshold, so none pops into view).
                let lit_dust = smoothstep(0.02, 0.08, vv);
                if dust > 0.0 && lit_dust > 0.0 {
                    let mote = dust_at(px as f32, py as f32, dust_cell, dust_r, dust, dseed, t) * lit_dust;
                    let am = (mote * vv).min(1.0) * 0.45;
                    if am > 0.0 {
                        let glow = mote * vv * vv * fall * 4.0 * shafts.max(0.3) / am;
                        for k in 0..3 {
                            rgb[k] = shade::encode(light_col[k] * glow, lin) * am + rgb[k] * (1.0 - am);
                        }
                        a_out = am + a_out * (1.0 - am);
                    }
                }
                if a_out <= 0.0 {
                    continue;
                }
                let o = x * 4;
                let k = 1.0 - a_out;
                dst[o] = rgb[0] + dst[o] * k;
                dst[o + 1] = rgb[1] + dst[o + 1] * k;
                dst[o + 2] = rgb[2] + dst[o + 2] * k;
                dst[o + 3] = a_out + dst[o + 3] * k;
            } else {
                if alpha <= 0.0 {
                    continue;
                }
                let o = x * 4;
                let k = 1.0 - alpha;
                dst[o] = enc_fog[0] * alpha + dst[o] * k;
                dst[o + 1] = enc_fog[1] * alpha + dst[o + 1] * k;
                dst[o + 2] = enc_fog[2] * alpha + dst[o + 2] * k;
                dst[o + 3] = alpha + dst[o + 3] * k;
            }
        }
    });
    Ok(Value::None)
}

/// Brightness of dust motes at a point: at most one mote per cell, drifting slowly.
fn dust_at(x: f32, y: f32, cell: f32, r: f32, amount: f32, seed: u64, t: f64) -> f32 {
    // Motes rise slowly (`DRIFT` cells per second): look for them in the cells they
    // started in. Phases are reduced in f64 so large times keep their precision.
    const DRIFT: f64 = 0.02;
    let rise = DRIFT * t;
    let lift = rise.rem_euclid(1.0) as f32;
    let (ci, cj) = ((x / cell).floor() as i64, ((y / cell) as f64 + rise).floor() as i64);
    let base = (rise.floor() as i64, ((t * 0.31).rem_euclid(std::f64::consts::TAU)) as f32);
    let ph23 = (t * 0.23).rem_euclid(std::f64::consts::TAU) as f32;
    let ph13 = (t * 1.3).rem_euclid(std::f64::consts::TAU) as f32;
    // Motes wander up to half a cell from their cell center and are drawn out to three
    // radii: visit every cell whose mote can reach this point.
    let n = ((3.0 * 1.7 * r / cell + 0.5).ceil() as i64).clamp(1, 8);
    let mut acc = 0.0;
    for dj in -n..=n {
        for di in -n..=n {
            let (i, j) = (ci + di, cj + dj);
            let hsh = hash3(seed, i, j, 0);
            if unit_f32(hsh) > amount * 0.4 {
                continue;
            }
            let ox = unit_f32(hash3(seed, i, j, 1));
            let oy = unit_f32(hash3(seed, i, j, 2));
            let ph = unit_f32(hash3(seed, i, j, 3)) * std::f32::consts::TAU;
            let size = 0.5 + unit_f32(hash3(seed, i, j, 4)) * 1.2;
            // Brownian-looking drift: two slow sinusoids per mote, bounded inside the cell.
            let mx = (i as f32 + 0.5 + 0.35 * (ox - 0.5) * 2.0 + 0.12 * (base.1 + ph).sin()) * cell;
            let my =
                ((j - base.0) as f32 + 0.5 + 0.35 * (oy - 0.5) * 2.0 + 0.12 * (ph23 + ph * 1.7).cos() - lift) * cell;
            let rr = r * size;
            let d2 = (x - mx).powi(2) + (y - my).powi(2);
            if d2 < 9.0 * rr * rr {
                let twinkle = 0.55 + 0.45 * (ph13 + ph * 3.0).sin();
                acc += (-d2 / (2.0 * rr * rr)).exp() * twinkle;
            }
        }
    }
    acc
}

// ---------------------------------------------------------------------------
// clouds

/// A sky of clouds.
pub const CLOUDS: OpSpec = OpSpec {
    name: "clouds",
    family: "smoke",
    kind: OpKind::Material,
    doc: "Paints clouds across a band of sky: puffy cumulus with flat bases and sunlit tops, flat stratus layers, \
          or thin streaky cirrus, shaded by the sun with self-shadowing. Transparent between clouds, so draw a sky \
          gradient first. t drifts them with the wind.\n\n\
          Examples:\n\
          p.background(\"#5b8fd0\"); p.clouds(t=t)  # fair-weather cumulus\n\
          p.clouds(kind=\"cirrus\", coverage=0.6)  # thin high streaks\n\
          p.clouds(light_angle=-0.15, light_color=\"#ffb070\", shade=\"#5a4a78\", coverage=0.5)  # sunset",
    params: &[
        ParamSpec::choice("kind", &["cumulus", "stratus", "cirrus"], "cumulus")
            .doc("cumulus (puffy heaps), stratus (flat gray layers), or cirrus (high thin streaks)."),
        ParamSpec::float("t", 0.0)
            .optional()
            .range(-1e6, 1e6)
            .sweep(0.0, 60.0)
            .doc("Time in seconds; clouds drift with the wind."),
        ParamSpec::float("coverage", 0.5)
            .range(0.0, 1.0)
            .sweep(0.1, 0.9)
            .doc("How much of the band is cloud: 0 clear, 1 overcast."),
        opt_len("scale").range(1e-3, 1e7).doc("Size of a typical cloud. Default a third of the canvas width."),
        opt_len("top").doc("Top of the cloud band (y). Default the top of the canvas."),
        opt_len("bottom").doc("Bottom of the cloud band (y), where cumulus have their flat bases. Default 60% down."),
        opt_len("wind").range(-1e7, 1e7).doc("Drift to the right in document units per second."),
        ParamSpec::angle("light_angle", -0.8)
            .doc("Direction the sunlight comes from, radians clockwise from the x axis (y down)."),
        ParamSpec::color("color", "#ffffff").doc("Color of the sunlit cloud."),
        ParamSpec::color("shade", "#8794aa").doc("Color of the shaded undersides (the sky light they get)."),
        ParamSpec::color("light_color", "#fff3e2").doc("Sunlight color: warm it for sunset."),
        ParamSpec::float("softness", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("0 crisp edges, 1 soft and diffuse."),
        ParamSpec::float("opacity", 1.0).range(0.0, 20.0).sweep(0.2, 3.0).doc("How dense the clouds are."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
        crate::LINEAR,
    ],
    run: clouds_op,
};

/// Cirrus density: wind-combed fibrous streaks with hooked mares' tail ends,
/// nearly transparent.
fn cirrus_density(
    w: usize,
    h: usize,
    org: (f64, f64),
    d: f64,
    scale: f64,
    top: f32,
    bottom: f32,
    drift: f64,
    z: f64,
    cover: f32,
    soft: f32,
    seed: u64,
) -> Vec<f32> {
    let band = (bottom - top).max(1e-3);
    // Combed wind direction: gentle upward-right sweep (~13 deg), varied slightly by seed.
    let ang = -0.22 + (unit_f32(hash3(seed, 1, 2, 3)) as f64 - 0.5) * 0.14;
    let (ca, sa) = (ang.cos(), ang.sin());
    let inv_s = 1.0 / scale;

    // Bounds in rotated sky coordinates for cached noise lattices.
    let x0 = org.0 - drift;
    let x1 = org.0 + w as f64 / d - drift;
    let y0 = org.1;
    let y1 = org.1 + h as f64 / d;
    let corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)];
    let (mut u_lo, mut u_hi, mut v_lo, mut v_hi) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for (cx, cy) in corners {
        let u = (cx * ca + cy * sa) * inv_s;
        let v = (-cx * sa + cy * ca) * inv_s;
        u_lo = u_lo.min(u);
        u_hi = u_hi.max(u);
        v_lo = v_lo.min(v);
        v_hi = v_hi.max(v);
    }

    // Coarse wind-shear warp field, evaluated on a 4x coarser grid.
    let warp_plane = Fbm3Plane::new(
        seed ^ 0xc10e,
        z,
        2.5,
        0.5,
        u_lo * 0.45 - 1.0,
        u_hi * 0.45 + 6.0,
        v_lo * 0.55 - 1.0,
        v_hi * 0.55 + 8.5,
    );
    let patch_plane = Fbm3Plane::new(
        seed ^ 0xc11f,
        z * 0.7,
        2.5,
        0.5,
        u_lo * 0.35 - 1.0,
        u_hi * 0.35 + 1.0,
        v_lo * 0.55 - 1.0,
        v_hi * 0.55 + 1.0,
    );
    // Silky fine fibers combed strongly along the wind (anisotropy ~12:1).
    // Fiber cells are `scale / 6.5` across the wind.
    let fiber_plane = Fbm3Plane::new_px(
        seed ^ 0xc10d,
        z * 1.3,
        4.5,
        scale * d / 6.5,
        0.54,
        u_lo * 0.65 - 2.5,
        u_hi * 0.65 + 2.5,
        v_lo * 6.5 - 3.0,
        v_hi * 6.5 + 3.0,
    );
    let sk_fine = seed_key(seed ^ 0xc12a);
    let tuft_seed = seed ^ 0xc17a;

    // Precompute coarse warp & patch fields at 1/4 resolution.
    let wf = 4usize;
    let (ww, wh) = (w.div_ceil(wf) + 1, h.div_ceil(wf) + 1);
    let mut warp_buf = vec![[0f32; 3]; ww * wh]; // [wx, wy, patch]
    par::rows_mut(&mut warp_buf, ww, |j, row| {
        let py = org.1 + (j * wf) as f64 / d;
        for (i, o) in row.iter_mut().enumerate() {
            let px = org.0 + (i * wf) as f64 / d - drift;
            let u = (px * ca + py * sa) * inv_s;
            let v = (-px * sa + py * ca) * inv_s;
            let wx = warp_plane.eval(u * 0.45, v * 0.55);
            let wy = warp_plane.eval(u * 0.45 + 4.3, v * 0.55 + 6.7);
            let pt = patch_plane.eval(u * 0.35 + 0.35 * wx as f64, v * 0.55 + 0.25 * wy as f64);
            *o = [wx, wy, pt];
        }
    });

    // Cell sizes for mares' tail hooked fallstreaks in rotated sky units (scale = 1).
    let cell_u = 1.05f32;
    let cell_v = 0.44f32;
    // Coverage 0 is a clear sky: tufts and veil both fade in from nothing.
    let tuft_prob = ((0.18 + 0.72 * cover) * smoothstep(0.0, 0.2, cover)).clamp(0.0, 0.92);
    let clear = smoothstep(0.0, 0.12, cover);
    let mut dens = vec![0f32; w * h];
    let inv_wf = 1.0 / wf as f32;

    par::rows_mut(&mut dens, w, |y, row| {
        let py = org.1 + (y as f64 + 0.5) / d;
        let yf = py as f32;
        let hb = ((bottom - yf) / band).clamp(-0.5, 1.5);
        let env = smoothstep(-0.08, 0.32, hb) * smoothstep(1.25, 0.85, hb);
        if env <= 1e-4 {
            return;
        }
        let fj = ((y as f32 + 0.5) * inv_wf).clamp(0.0, (wh - 1) as f32 - 1e-3);
        let j0 = fj as usize;
        let ty = fj - j0 as f32;
        let wr0 = &warp_buf[j0 * ww..];
        let wr1 = &warp_buf[(j0 + 1) * ww..];

        for (x, o) in row.iter_mut().enumerate() {
            let px = org.0 + (x as f64 + 0.5) / d - drift;
            let u = (px * ca + py * sa) * inv_s;
            let v = (-px * sa + py * ca) * inv_s;

            // Bilinear lookup of coarse warp + patch.
            let fi = ((x as f32 + 0.5) * inv_wf).clamp(0.0, (ww - 1) as f32 - 1e-3);
            let i0 = fi as usize;
            let tx = fi - i0 as f32;
            let sample3 = |k: usize| {
                let a = wr0[i0][k] + (wr0[i0 + 1][k] - wr0[i0][k]) * tx;
                let b = wr1[i0][k] + (wr1[i0 + 1][k] - wr1[i0][k]) * tx;
                a + (b - a) * ty
            };
            let wx = sample3(0);
            let wy = sample3(1);
            let patch = sample3(2);

            // Swept, wind-warped coordinates for mares' tails and fine fibers.
            let uw = u as f32 + 0.24 * wx;
            let vw = v as f32 + 0.14 * wy + 0.08 * (u as f32 * 0.9).sin();

            // 1. Distinct hooked mares' tails (cirrus uncinus): generating tuft heads
            // with curved J-hook fallstreaks sweeping backward and slightly down.
            let cu = (uw / cell_u).floor() as i64;
            let cv = (vw / cell_v).floor() as i64;
            let mut tails = 0.0f32;
            for dj in -2..=1 {
                for di in -1..=2 {
                    let (ci, cj) = (cu + di, cv + dj);
                    if unit_f32(hash3(tuft_seed, ci, cj, 0)) > tuft_prob {
                        continue;
                    }
                    let hx = (ci as f32 + 0.15 + 0.7 * unit_f32(hash3(tuft_seed, ci, cj, 1))) * cell_u;
                    let hy = (cj as f32 + 0.15 + 0.7 * unit_f32(hash3(tuft_seed, ci, cj, 2))) * cell_v;
                    let tail_len = (0.75 + 0.85 * unit_f32(hash3(tuft_seed, ci, cj, 3))) * cell_u;
                    let hook_sag = (0.24 + 0.30 * unit_f32(hash3(tuft_seed, ci, cj, 4))) * cell_v;
                    let hook_up = (0.13 + 0.18 * unit_f32(hash3(tuft_seed, ci, cj, 5))) * cell_v;
                    let half_w = (0.040 + 0.048 * unit_f32(hash3(tuft_seed, ci, cj, 6))) * (0.7 + 0.6 * soft);

                    // Parameter s along the mare's tail: 0 at the hooked leading head,
                    // 1 at the feathered trailing end.
                    let du_t = hx - uw; // positive behind the head
                    let s = du_t / tail_len;
                    if s < -0.22 || s > 1.15 {
                        continue;
                    }
                    let sc = s.clamp(0.0, 1.0);
                    // Characteristic comma / mare's-tail profile: curls sharply upward
                    // into a hooked tip near s = 0, then sweeps back and down in wind shear.
                    let tip_curl = if s < 0.0 {
                        // Leading hook curls back up ahead of hx.
                        -hook_up * (1.0 + (-s / 0.18).powi(2) * 1.4)
                    } else {
                        -hook_up * (-sc * 6.0).exp() * (1.0 - sc)
                    };
                    let hook_curve = tip_curl + hook_sag * sc.powf(1.65);
                    let dv_t = vw - (hy + hook_curve);
                    let w_here = half_w * (0.48 + 1.35 * sc);
                    if dv_t.abs() > 3.5 * w_here {
                        continue;
                    }
                    // Feather along the length: brightest at the hooked tuft head (s ~ 0..0.22),
                    // tapering smoothly into gossamer combed streaks toward s = 1.
                    let along = if s < 0.0 {
                        let k = s / 0.14;
                        (-k * k * 2.2).exp()
                    } else {
                        smoothstep(1.08, 0.06, s) * (0.50 + 0.50 * (-((s - 0.10) / 0.20).powi(2)).exp())
                    };
                    let across = (-0.5 * (dv_t / w_here).powi(2)).exp();
                    tails += along * across * (0.55 + 0.45 * unit_f32(hash3(tuft_seed, ci, cj, 7)));
                }
            }

            // 2. Combed fine silky ice fibers along the wind flow.
            let mask = smoothstep(-0.30, 0.32, patch + (cover - 0.5) * 1.05);
            let raw = tails + mask * 0.36;
            if raw <= 0.015 {
                continue;
            }
            // High-aspect combed fiber texture + finer hair-like striations.
            let f_u = u * 0.65 + 0.75 * wx as f64 - 0.18 * (1.0 - hb.clamp(0.0, 1.0)) as f64;
            let f_v = v * 6.5 + 1.45 * wy as f64;
            let fib_main = fiber_plane.eval(f_u, f_v);
            let fib_hair = grad2(sk_fine, f_u * 2.1 + 3.7, f_v * 3.1 - 1.9);
            // Soft wispy striations (never hard ridges): 0.15..1.0 modulation.
            let strands = smoothstep(-0.55, 0.55, fib_main * 0.75 + fib_hair * 0.35);
            let fine_wisps = smoothstep(-0.15, 0.70, fib_main + 0.4 * fib_hair);

            // Mares' tails are broken into silky parallel filaments; background veil is
            // even softer and thinner.
            let tail_part = tails.min(1.3) * (0.28 + 0.72 * strands);
            let veil_part = mask * fine_wisps * fine_wisps * 0.42;
            let total = (tail_part + veil_part) * env * clear;
            // Nearly transparent: keep optical depth low (typically 0.03..0.48).
            let edge = 0.06 + soft * 0.20;
            *o = smoothstep(0.01, edge, total) * (0.20 + total * 0.46);
        }
    });
    dens
}

fn clouds_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let c = crate::canvas_of(ctx)?;
    let long = c.w.max(c.h);
    let t = p.f_or("t", 0.0);
    let kind = p.s("kind").to_string();
    let scale = or(p, "scale", c.w / 3.0).max(1e-6);
    let top = or(p, "top", c.y) as f32;
    let bottom = or(p, "bottom", c.y + c.h * 0.6) as f32;
    let (top, bottom) = (top.min(bottom), top.max(bottom));
    let band = (bottom - top).max(1e-3);
    let wind = or(p, "wind", long * 0.01);
    let cover = p.f("coverage") as f32;
    let soft = p.f("softness") as f32;
    let seed = p.seed("seed");
    let opacity = p.f("opacity") as f32;
    let sun = p.angle("light_angle").rem_euclid(std::f64::consts::TAU);
    let sun_dir = [sun.cos() as f32, sun.sin() as f32];
    let lin = p.b("linear");
    let layer = ctx.layer()?;
    let (w, h, d) = (layer.width, layer.height, layer.density);
    let org = layer.origin;
    let drift = wind * t;
    let z = t * 0.004 * long / scale;

    if kind == "cirrus" {
        let dens = cirrus_density(w, h, org, d, scale, top, bottom, drift, z, cover, soft, seed);
        let albedo = shade::working(p.color("color"), lin);
        let key = shade::working(p.color("light_color"), lin);
        let shade_col = shade::working(p.color("shade"), lin);
        // High-altitude ice crystals scatter sunlight brightly with minimal dark underside.
        let ambient = [
            0.55 * key[0] + 0.35 * shade_col[0] + 0.10 * albedo[0],
            0.55 * key[1] + 0.35 * shade_col[1] + 0.10 * albedo[1],
            0.55 * key[2] + 0.35 * shade_col[2] + 0.10 * albedo[2],
        ];
        let lit = Lighting {
            albedo,
            opacity,
            light_dir: sun_dir,
            light_front: 0.75,
            key: key.map(|v| v * 0.32),
            ambient,
            shadow: 0.04,
            depth: (scale * 0.04) as f32,
            shadow_len: (scale * 0.12) as f32,
            back: None,
            linear: lin,
        };
        shade::shade_over(layer, &dens, &lit);
        return Ok(Value::None);
    }

    let is_stratus = kind == "stratus";
    let (sx, sy, warp_k, gain): (f64, f64, f64, f32) =
        if is_stratus { (1.0, 0.3, 0.5, 0.5) } else { (1.0, 1.0, 0.35, 0.52) };

    let inv_sx = 1.0 / (scale * sx);
    let inv_sy = 1.0 / (scale * sy);
    let u0 = (org.0 - drift) * inv_sx;
    let u1 = (org.0 + w as f64 / d - drift) * inv_sx;
    let v0 = org.1 * inv_sy;
    let v1 = (org.1 + h as f64 / d) * inv_sy;

    let warp_plane = Fbm3Plane::new(seed ^ 0xc10e, z, 3.0, 0.5, u0 * 0.5, u1 * 0.5 + 3.5, v0 * 0.5, v1 * 0.5 + 8.0);
    let noise_plane = Fbm3Plane::new_px(
        seed ^ 0xc10d,
        z,
        7.0,
        scale * d * sy.min(1.0),
        gain,
        u0 - warp_k * 1.3,
        u1 + warp_k * 1.3,
        v0 - warp_k * 0.7,
        v1 + warp_k * 0.7,
    );

    // Evaluate the low-frequency warp on a 4x coarser grid and bilinearly interpolate.
    let wf = 4usize;
    let (ww, wh) = (w.div_ceil(wf) + 1, h.div_ceil(wf) + 1);
    let mut warp_buf = vec![[0f32; 2]; ww * wh];
    par::rows_mut(&mut warp_buf, ww, |j, row| {
        let py = org.1 + (j * wf) as f64 / d;
        let yf = py as f32;
        let hb = (bottom - yf) / band;
        if (!is_stratus && hb < -0.15) || (is_stratus && hb < -0.25) {
            return;
        }
        let v = py * inv_sy * 0.5;
        for (i, o) in row.iter_mut().enumerate() {
            let px = org.0 + (i * wf) as f64 / d;
            let u = (px - drift) * inv_sx * 0.5;
            *o = [warp_plane.eval(u, v), warp_plane.eval(u + 3.1, v + 7.7)];
        }
    });

    let mut dens = vec![0f32; w * h];
    let inv_wf = 1.0 / wf as f32;
    let edge = 0.04 + soft * 0.35;
    par::rows_mut(&mut dens, w, |y, row| {
        let py = org.1 + (y as f64 + 0.5) / d;
        let yf = py as f32;
        // Height within the band, 0 at the base and 1 at the top.
        let hb = ((bottom - yf) / band).clamp(-0.5, 1.5);
        let (env, bias, mul) = if is_stratus {
            let e = smoothstep(-0.1, 0.25, hb) * smoothstep(1.1, 0.6, hb);
            (e, (cover - 0.5) * 1.4 + 0.1, 1.3f32)
        } else {
            let base = smoothstep(-0.02, 0.06 + soft * 0.08, hb) * smoothstep(1.4, 0.9, hb);
            (base, (cover - 0.5) * 1.1 + 0.15 - hb.max(0.0) * 0.55, 1.25f32)
        };
        if env <= 0.0 {
            return;
        }
        let fj = ((y as f32 + 0.5) * inv_wf).clamp(0.0, (wh - 1) as f32 - 1e-3);
        let j0 = fj as usize;
        let ty = fj - j0 as f32;
        let wr0 = &warp_buf[j0 * ww..];
        let wr1 = &warp_buf[(j0 + 1) * ww..];
        let v_base = py * inv_sy;

        for (x, o) in row.iter_mut().enumerate() {
            let px = org.0 + (x as f64 + 0.5) / d;
            let fi = ((x as f32 + 0.5) * inv_wf).clamp(0.0, (ww - 1) as f32 - 1e-3);
            let i0 = fi as usize;
            let tx = fi - i0 as f32;
            let wx = {
                let a = wr0[i0][0] + (wr0[i0 + 1][0] - wr0[i0][0]) * tx;
                let b = wr1[i0][0] + (wr1[i0 + 1][0] - wr1[i0][0]) * tx;
                (a + (b - a) * ty) as f64
            };
            let wy = {
                let a = wr0[i0][1] + (wr0[i0 + 1][1] - wr0[i0][1]) * tx;
                let b = wr1[i0][1] + (wr1[i0 + 1][1] - wr1[i0][1]) * tx;
                (a + (b - a) * ty) as f64
            };
            let nu = (px - drift) * inv_sx + warp_k * wx;
            let nv = v_base + warp_k * wy * 0.5;
            // Skip fine octaves in clear sky where even the maximum detail cannot cross 0.
            let (pre, rest) = noise_plane.eval_prefix(nu, nv, 3);
            if (pre + rest) * mul + bias <= 0.0 {
                continue;
            }
            let n = noise_plane.eval_suffix(nu, nv, 3, pre);
            let val = (n * mul + bias) * env;
            if val > 0.0 {
                *o = smoothstep(0.0, edge, val) * (0.6 + val * 1.2) * 1.4;
            }
        }
    });
    let lit = Lighting {
        albedo: shade::working(p.color("color"), lin),
        opacity,
        light_dir: sun_dir,
        light_front: 0.35,
        key: shade::working(p.color("light_color"), lin).map(|v| v * 0.9),
        ambient: shade::working(p.color("shade"), lin).map(|v| v * 0.75),
        shadow: 0.9,
        depth: (scale * 0.22) as f32,
        shadow_len: (scale * 0.45) as f32,
        back: None,
        linear: lin,
    };
    shade::shade_over(layer, &dens, &lit);
    Ok(Value::None)
}
