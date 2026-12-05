//! Sourceless vapor: fog, mist and haze (with light shafts and dust motes in the
//! light), and skies of clouds. Both drift with the wind and evolve slowly, evaluated
//! in closed form at time `t`.

use crate::shade::{self, Lighting, bilinear, over};
use doodla_core::noise::{Noise, NoiseKind, octaves_for};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{hash3, unit_f32};
use doodla_core::{Field, Layer, Rect, Result, color, par};

const fn opt_len(name: &'static str) -> ParamSpec {
    ParamSpec::new(name, ParamKind::Length, DefaultValue::None)
}

fn or(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.f(name) } else { default }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn canvas_of(ctx: &mut OpCtx) -> Result<Rect> {
    Ok(if ctx.extent.w > 0.0 && ctx.extent.h > 0.0 { ctx.extent } else { ctx.layer()?.extent() })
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
          motes glinting in the light. t drifts and evolves it.",
    params: &[
        ParamSpec::choice("kind", &["ground", "mist", "haze"], "ground")
            .doc("ground (pools low with a wavy top), mist (patchy, everywhere), or haze (even and soft)."),
        ParamSpec::float("t", 0.0)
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
        opt_len("light_x").doc("x of a light shining through the fog (it may be off canvas). No light, no shafts."),
        opt_len("light_y").doc("y of the light."),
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
    t: f64,
    noise: Noise,
    warp: Noise,
    octaves: f32,
}

impl FogShape {
    /// Fog optical depth at a document point.
    fn at(&self, x: f64, y: f64) -> f32 {
        let s = self.scale;
        // Stretched sideways: fog lies in layers.
        let (u, v) = ((x - self.drift) / s, y / (s * 0.32));
        let z = self.t * 0.03;
        let wx = self.warp.fbm3(NoiseKind::Gradient, u * 0.7, v * 0.7, z, 3.0, 0.5) as f64;
        let wy = self.warp.fbm3(NoiseKind::Gradient, u * 0.7 + 5.2, v * 0.7 + 1.3, z, 3.0, 0.5) as f64;
        let n = self.noise.fbm3(NoiseKind::Gradient, u + 0.9 * wx, v + 0.5 * wy, z, self.octaves, 0.55);
        let patches = (1.0 - self.patch) + self.patch * (0.5 + 0.9 * n).clamp(0.0, 1.6);
        let profile = match self.kind {
            0 => {
                // Ground fog: a soft, wavy top over a dense bed.
                let top = self.top + self.height * 0.6 * (wx as f32);
                smoothstep(top - self.height, top + self.height * 0.6, y as f32)
            }
            1 => 1.0,
            _ => 0.75 + 0.25 * smoothstep(self.top - self.height * 4.0, self.top + self.height * 4.0, y as f32),
        };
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
    let c = canvas_of(ctx)?;
    let long = c.w.max(c.h);
    let t = p.f("t");
    let scale = or(p, "scale", long / 3.0).max(1e-6);
    let wind = or(p, "wind", long * 0.012);
    let seed = p.seed("seed");
    let kind = match p.s("kind") {
        "ground" => 0,
        "mist" => 1,
        _ => 2,
    };
    let occluder = crate::field_arg(p, "occluder")?;
    let light = (p.is_set("light_x") || p.is_set("light_y"))
        .then(|| (or(p, "light_x", c.x + c.w * 0.5) as f32, or(p, "light_y", c.y - c.h * 0.1) as f32));
    let fog_col = shade::linear(p.color("color"));
    let light_col = shade::linear(p.color("light_color"));
    let shafts = p.f("shafts") as f32;
    let dust = p.f("dust") as f32;
    let layer = ctx.layer()?;
    let (w, h, d) = (layer.width, layer.height, layer.density);
    let shape = FogShape {
        kind,
        density: p.f("density") as f32,
        top: or(p, "top", c.y + c.h * 0.55) as f32,
        height: or(p, "height", c.h * 0.15).max(1e-6) as f32,
        scale,
        patch: if kind == 2 { p.f("patchiness") as f32 * 0.4 } else { p.f("patchiness") as f32 },
        drift: wind * t,
        t,
        noise: Noise::new(seed ^ 0xf06),
        warp: Noise::new(seed ^ 0xf07),
        octaves: octaves_for(scale * 0.32 * d, 6.0),
    };

    // Fog is soft: evaluate on a grid of a few pixels and interpolate.
    let f = ((d * long / 512.0).round() as usize).clamp(1, 4);
    let (gw, gh) = (w.div_ceil(f), h.div_ceil(f));
    let mut fog = vec![0f32; gw * gh];
    let org = layer.origin;
    par::rows_mut(&mut fog, gw, |j, row| {
        let y = org.1 + (j as f64 + 0.5) * f as f64 / d;
        for (i, o) in row.iter_mut().enumerate() {
            *o = shape.at(org.0 + (i as f64 + 0.5) * f as f64 / d, y);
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
        let occ =
            occ.on_grid_of(&Layer { width: gw, height: gh, density: d / f as f64, origin: org, data: Vec::new() });
        let (ow, oh) = (occ.width, occ.height);
        let open: Vec<f32> = occ.data.iter().map(|v| (1.0 - v).clamp(0.0, 1.0)).collect();
        let mut v = vec![0f32; gw * gh];
        let cell = f as f32 / d as f32;
        let max_len = 1.5 * long as f32;
        par::rows_mut(&mut v, gw, |j, row| {
            let py = org.1 as f32 + (j as f32 + 0.5) * cell;
            for (i, o) in row.iter_mut().enumerate() {
                let px = org.0 as f32 + (i as f32 + 0.5) * cell;
                let (dx, dy) = (lx - px, ly - py);
                let dist = (dx * dx + dy * dy).sqrt().max(1e-6);
                let len = dist.min(max_len);
                let steps = ((len / cell) as usize).clamp(4, 80);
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

    let reach = long as f32 * 0.5;
    let rc2 = light.map_or(0.0, |(lx, ly)| {
        let (cx, cy) = ((c.x + c.w * 0.5) as f32, (c.y + c.h * 0.5) as f32);
        (lx - cx).powi(2) + (ly - cy).powi(2)
    });
    let dust_cell = (long / 70.0) as f32;
    let dust_r = ((long / 900.0) as f32).max(0.7 / d as f32);
    let dseed = seed ^ 0xd057;
    let mut src = vec![0f32; w * h * 4];
    par::rows_mut(&mut src, w * 4, |y, row| {
        let gy = (y as f32 + 0.5) / f as f32;
        let py = org.1 as f32 + (y as f32 + 0.5) / d as f32;
        for x in 0..w {
            let gx = (x as f32 + 0.5) / f as f32;
            let px = org.0 as f32 + (x as f32 + 0.5) / d as f32;
            let od = bilinear(&fog, gw, gh, gx, gy).max(0.0);
            let alpha = 1.0 - (-od).exp();
            let mut rgb = [fog_col[0] * alpha, fog_col[1] * alpha, fog_col[2] * alpha];
            if let (Some((lx, ly)), Some(v)) = (light, &vis) {
                let vv = bilinear(v, gw, gh, gx, gy);
                let r = ((px - lx).powi(2) + (py - ly).powi(2)).sqrt();
                // Falls off from the light, normalized at the canvas center so a distant
                // sun is even and a lamp in the scene pools its light.
                let fall = (rc2 + reach * reach) / (r * r + reach * reach);
                // Light scattered toward the eye by the fog (plus a little by clear air).
                let scatter = shafts * vv * fall * (alpha * 0.9 + 0.08);
                for c in 0..3 {
                    rgb[c] += light_col[c] * scatter;
                }
                if dust > 0.0 && vv > 0.02 {
                    let glint = dust_at(px, py, dust_cell, dust_r, dust, dseed, shape.t as f32);
                    for c in 0..3 {
                        rgb[c] += light_col[c] * glint * vv * fall * 2.5 * shafts.max(0.3);
                    }
                }
            }
            row[x * 4..x * 4 + 3].copy_from_slice(&rgb);
            row[x * 4 + 3] = alpha;
        }
    });
    color::to_srgb_premul(&mut src);
    over(layer, &src);
    Ok(Value::None)
}

/// Brightness of dust motes at a point: at most one mote per cell, drifting slowly.
fn dust_at(x: f32, y: f32, cell: f32, r: f32, amount: f32, seed: u64, t: f32) -> f32 {
    let (ci, cj) = ((x / cell).floor() as i64, (y / cell).floor() as i64);
    let mut acc = 0.0;
    for dj in -1..=1 {
        for di in -1..=1 {
            let (i, j) = (ci + di, cj + dj);
            let hsh = hash3(seed, i, j, 0);
            if unit_f32(hsh) > amount * 0.6 {
                continue;
            }
            let ox = unit_f32(hash3(seed, i, j, 1));
            let oy = unit_f32(hash3(seed, i, j, 2));
            let ph = unit_f32(hash3(seed, i, j, 3)) * std::f32::consts::TAU;
            let size = 0.5 + unit_f32(hash3(seed, i, j, 4)) * 1.2;
            // Brownian-looking drift: two slow sinusoids per mote, bounded inside the cell.
            let mx = (i as f32 + 0.5 + 0.35 * (ox - 0.5) * 2.0 + 0.12 * (t * 0.31 + ph).sin()) * cell;
            let my = (j as f32 + 0.5 + 0.35 * (oy - 0.5) * 2.0 + 0.12 * (t * 0.23 + ph * 1.7).cos() - 0.02 * t) * cell;
            let rr = r * size;
            let d2 = (x - mx).powi(2) + (y - my).powi(2);
            if d2 < 9.0 * rr * rr {
                let twinkle = 0.55 + 0.45 * (t * 1.3 + ph * 3.0).sin();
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
          gradient first. t drifts them with the wind.",
    params: &[
        ParamSpec::choice("kind", &["cumulus", "stratus", "cirrus"], "cumulus")
            .doc("cumulus (puffy heaps), stratus (flat gray layers), or cirrus (high thin streaks)."),
        ParamSpec::float("t", 0.0)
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
        ParamSpec::angle("sun", -0.8)
            .doc("Direction the sunlight comes from, radians clockwise from the x axis (y down)."),
        ParamSpec::color("color", "#ffffff").doc("Color of the sunlit cloud."),
        ParamSpec::color("shade", "#8794aa").doc("Color of the shaded undersides (the sky light they get)."),
        ParamSpec::color("light_color", "#fff3e2").doc("Sunlight color: warm it for sunset."),
        ParamSpec::float("softness", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("0 crisp edges, 1 soft and diffuse."),
        ParamSpec::float("opacity", 1.0).range(0.0, 20.0).sweep(0.2, 3.0).doc("How dense the clouds are."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: clouds_op,
};

fn clouds_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let c = canvas_of(ctx)?;
    let long = c.w.max(c.h);
    let t = p.f("t");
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
    let sun = p.angle("sun") as f32;
    let layer = ctx.layer()?;
    let (w, h, d) = (layer.width, layer.height, layer.density);
    let org = layer.origin;
    let noise = Noise::new(seed ^ 0xc10d);
    let warp = Noise::new(seed ^ 0xc10e);
    let (sx, sy, warp_k, gain): (f64, f64, f64, f32) = match kind.as_str() {
        "stratus" => (1.0, 0.3, 0.5, 0.5),
        "cirrus" => (1.0, 0.22, 1.1, 0.55),
        _ => (1.0, 1.0, 0.35, 0.52),
    };
    let octs = octaves_for(scale * d * sy.min(1.0), 7.0);
    let drift = wind * t;
    let z = t * 0.004 * long / scale;
    let mut dens = vec![0f32; w * h];
    par::rows_mut(&mut dens, w, |y, row| {
        let py = org.1 + (y as f64 + 0.5) / d;
        let yf = py as f32;
        // Height within the band, 0 at the base and 1 at the top.
        let hb = ((bottom - yf) / band).clamp(-0.5, 1.5);
        for (x, o) in row.iter_mut().enumerate() {
            let px = org.0 + (x as f64 + 0.5) / d;
            let u = (px - drift) / (scale * sx);
            let v = py / (scale * sy);
            let wx = warp.fbm3(NoiseKind::Gradient, u * 0.5, v * 0.5, z, 3.0, 0.5) as f64;
            let wy = warp.fbm3(NoiseKind::Gradient, u * 0.5 + 3.1, v * 0.5 + 7.7, z, 3.0, 0.5) as f64;
            let n = noise.fbm3(NoiseKind::Gradient, u + warp_k * wx, v + warp_k * wy * 0.5, z, octs, gain);
            let val = match kind.as_str() {
                "stratus" => {
                    // Layers broken into rolls and patches.
                    let env = smoothstep(-0.1, 0.25, hb) * smoothstep(1.1, 0.6, hb);
                    (n * 1.3 + (cover - 0.5) * 1.4 + 0.1) * env
                }
                "cirrus" => {
                    // Thin curving strands, gathered into patches.
                    let env = smoothstep(0.0, 0.4, hb) * smoothstep(1.3, 0.8, hb);
                    let strand = (1.0 - n.abs() * 1.8).max(0.0);
                    let patch = warp.fbm3(NoiseKind::Gradient, u * 0.22 + 9.0, v * 0.1, z, 2.0, 0.5);
                    let mask = smoothstep(-0.05, 0.45, patch + (cover - 0.5) * 0.9);
                    (strand * strand * 1.3 - 0.2) * mask * env
                }
                _ => {
                    // Cumulus: billowing heaps whose tops thin with height and whose
                    // bases are cut flat at the condensation level.
                    let heap = n * 1.25 + (cover - 0.5) * 1.1 + 0.15 - hb.max(0.0) * 0.55;
                    let base = smoothstep(-0.02, 0.06 + soft * 0.08, hb);
                    heap * base * smoothstep(1.4, 0.9, hb)
                }
            };
            let edge = 0.04 + soft * 0.35;
            *o = smoothstep(0.0, edge, val) * (0.6 + val.max(0.0) * 1.2) * 1.4;
        }
    });
    let lit = Lighting {
        albedo: shade::linear(p.color("color")),
        opacity,
        light_dir: [sun.cos(), sun.sin()],
        light_front: 0.35,
        key: shade::linear(p.color("light_color")).map(|v| v * 0.9),
        ambient: shade::linear(p.color("shade")).map(|v| v * 0.75),
        shadow: if kind == "cirrus" { 0.2 } else { 0.9 },
        depth: (scale * 0.22) as f32,
        shadow_len: (scale * 0.45) as f32,
        back: None,
    };
    shade::shade_over(layer, &dens, &lit);
    Ok(Value::None)
}
