//! Laser beams made visible by haze.
//!
//! A laser beam is invisible in clean air; what shows is light scattered by haze,
//! so each beam's brightness follows the haze density along it, drifting with time.
//! Beams fan out from a projector aperture, may be swept into a sheet of light, and
//! leave a bright spot where they land.

use crate::beam::{GLOW, LINEAR, MAX_PRIMS, SEED, WHITEN, clip, color3, finish, finish_args, flicker_gain, spot_sigma};
use crate::geom::{P2, dist};
use crate::input;
use crate::light::{Finish, LightBuf, Prim, scale3, splat};
use doodla_core::Result;
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value, check_count};

/// Laser beams through haze.
pub const LASER_BEAMS: OpSpec = OpSpec {
    name: "laser_beams",
    family: "glow",
    kind: OpKind::Material,
    doc: "Laser beams fanning from a projector through haze: each beam shows only where haze scatters it, \
          so it is uneven and drifts with t. sheet= sweeps the fan into planes of light; targets= aims beams \
          at points, where they leave bright spots.",
    params: &[
        ParamSpec::length("x", 0.0)
            .optional()
            .range(-1e9, 1e9)
            .geo(doodla_core::op::Geo::X)
            .doc("Projector x; default the document's center."),
        ParamSpec::length("y", 0.0)
            .optional()
            .range(-1e9, 1e9)
            .geo(doodla_core::op::Geo::Y)
            .doc("Projector y; default the bottom edge."),
        ParamSpec::new("targets", ParamKind::Points, doodla_core::op::DefaultValue::None)
            .placed()
            .doc("Points to aim at, one beam each; overrides the fan."),
        ParamSpec::int("count", 9).range(1.0, 2000.0).sweep(1.0, 30.0).doc("Beams in the fan."),
        ParamSpec::angle("angle", -std::f64::consts::FRAC_PI_2)
            .range(-100.0, 100.0)
            .doc("Direction of the fan's middle (radians; -pi/2 is up)."),
        ParamSpec::angle("spread", 1.0).range(0.0, 6.3).sweep(0.0, 2.5).doc("Angle the fan covers."),
        ParamSpec::length("length", 0.0)
            .optional()
            .range(0.0, 1e9)
            .doc("Beam length; default far enough to leave the layer."),
        ParamSpec::color("color", "#28ff4a").doc("Color of the light (532 nm green is the classic)."),
        ParamSpec::length("width", 1.5).range(0.0, 1e5).sweep(0.5, 6.0).doc("Width of a beam at the projector."),
        ParamSpec::float("divergence", 0.004).range(0.0, 0.2).doc("How much wider beams get per unit traveled."),
        ParamSpec::float("intensity", 1.0).range(0.0, 100.0).sweep(0.2, 4.0).doc("Brightness."),
        ParamSpec::float("haze", 0.6)
            .range(0.0, 10.0)
            .sweep(0.0, 1.5)
            .doc("How much haze is in the air to show the beams."),
        ParamSpec::length("haze_scale", 150.0).range(1e-3, 1e9).sweep(30.0, 400.0).doc("Size of the haze billows."),
        ParamSpec::float("sheet", 0.0)
            .range(0.0, 10.0)
            .sweep(0.0, 1.0)
            .doc("Planes of light swept between neighboring beams."),
        ParamSpec::float("hit", 1.0)
            .range(0.0, 50.0)
            .sweep(0.0, 3.0)
            .doc("Brightness of the spots where aimed beams land."),
        ParamSpec::float("flicker", 0.0).range(0.0, 1.0).sweep(0.0, 1.0).doc("Beams blinking as the projector scans."),
        ParamSpec::float("t", 0.0)
            .optional()
            .range(-1e9, 1e9)
            .sweep(0.0, 1.0)
            .doc("Time in seconds; the haze drifts and the beams flicker with it."),
        GLOW,
        ParamSpec::length("glow_radius", 25.0).range(0.0, 1e6).sweep(4.0, 100.0).doc("Reach of the halo."),
        WHITEN,
        SEED,
        LINEAR,
    ],
    run: laser_beams,
};

/// Most beams (aimed, fanned, and swept into sheets) one call may draw.
const MAX_BEAMS: usize = 200_000;

fn laser_beams(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let fin = finish_args(ctx, p, p.f("haze") as f32 * 0.25)?;
    let seed = p.seed("seed");
    let t = p.f_or("t", 0.0);
    // Defaults belong to the document, so a region of it shows the same beams.
    let canvas = ctx.canvas;
    let d = ctx.density;
    let sx = if p.is_set("x") { p.f("x") } else { canvas.x + canvas.w * 0.5 };
    let sy = if p.is_set("y") { p.f("y") } else { canvas.y + canvas.h };
    let far = ((canvas.w * canvas.w + canvas.h * canvas.h).sqrt() * d * 1.1) as f32;
    let targets = match p.get("targets") {
        Value::Points(pts) => Some(pts.clone()),
        _ => None,
    };
    if let Some(t) = &targets {
        ctx.check_count("targets", t.len(), MAX_BEAMS)?;
    }
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let org = [(layer.origin.0 * d) as f32, (layer.origin.1 * d) as f32];
    let src: P2 = [((sx - layer.origin.0) * d) as f32, ((sy - layer.origin.1) * d) as f32];
    let len = if p.is_set("length") { p.len("length") as f32 } else { far };
    // Beam ends: aimed at targets, or spread across the fan.
    let aimed = targets.is_some();
    let ends: Vec<P2> = match &targets {
        Some(pts) => input::Line { pts: pts.clone(), level: None }.to_px(layer),
        None => {
            let n = p.i("count").max(1) as usize;
            let (a0, sp) = (p.angle("angle") as f32, p.angle("spread") as f32);
            (0..n)
                .map(|i| {
                    let u = if n == 1 { 0.0 } else { i as f32 / (n - 1) as f32 - 0.5 };
                    let a = a0 + sp * u;
                    [src[0] + a.cos() * len, src[1] + a.sin() * len]
                })
                .collect()
        }
    };
    let color = color3(p.color("color"), fin.linear);
    let intensity = p.f("intensity") as f32;
    let haze = p.f("haze") as f32;
    let hs = p.len("haze_scale").max(1e-3);
    let noise = Noise { seed: seed ^ 0x4A2E, period: [0; 3] };
    let drift = t * 0.12;
    // Haze density at a pixel: billows that drift slowly, never quite clear. Sampled in
    // document pixels, so the billows stay put whatever part of the document is drawn.
    let density = |x: f32, y: f32| -> f32 {
        let (x, y) = ((x + org[0]) as f64, (y + org[1]) as f64);
        let n = noise.fbm3(NoiseKind::Gradient, x / hs, y / hs, drift, 4.0, 0.55);
        let n2 = noise.fbm3(NoiseKind::Gradient, x / (hs * 0.3) + 31.0, y / (hs * 0.3), drift * 2.0, 3.0, 0.5);
        let v = 0.5 + 0.9 * n + 0.25 * n2;
        0.1 + haze * v.clamp(0.0, 2.0)
    };
    let w0 = p.len("width") as f32;
    let div = p.f("divergence") as f32;
    let flick = p.f("flicker") as f32;
    let k_scale = (2.0 * std::f32::consts::PI).sqrt();
    let step = (far / 250.0).max(2.0) as f64;
    // Every beam (primary, and the fill of scanned sheets): end, gain, width multiplier.
    let mut specs: Vec<(P2, f32, f32)> = Vec::with_capacity(ends.len());
    for (i, &e) in ends.iter().enumerate() {
        let g = flicker_gain(seed, i as i64, t, flick);
        specs.push((e, g, 1.0));
    }
    let sheet = p.f("sheet") as f32;
    if sheet > 0.0 && ends.len() > 1 {
        for i in 0..ends.len() - 1 {
            // Enough sweeps to close the gap between neighbors, never more than needed.
            let gap = dist(ends[i], ends[i + 1]);
            let fill = ((gap / (w0 * 3.0).max(1.5)).ceil() as usize).clamp(1, 24);
            for k in 1..fill {
                let u = k as f32 / fill as f32;
                let e =
                    [ends[i][0] + (ends[i + 1][0] - ends[i][0]) * u, ends[i][1] + (ends[i + 1][1] - ends[i][1]) * u];
                specs.push((e, sheet * 0.12 * 24.0 / fill as f32, 3.0));
            }
            check_count("laser_beams", "beams", specs.len(), MAX_BEAMS)?;
        }
    }
    // Each beam is cut into pieces at fixed distances from the projector; only pieces
    // that can light the layer are built.
    let specs_ref = &specs;
    let beam_prims: Vec<Vec<Prim>> = doodla_core::par::map(specs_ref.len(), |idx| {
        let (end, gain, wmul) = specs_ref[idx];
        let l = dist(src, end);
        let n = ((l as f64 / step).ceil()).max(1.0);
        let sig_max = spot_sigma((w0 + div * l) * wmul).max(0.5);
        let m = 4.0 * sig_max + 1.0;
        let Some((v0, v1)) = clip(src, end, [-m, -m, w as f32 + m, h as f32 + m]) else { return Vec::new() };
        let k0 = (v0 * n).floor().max(0.0);
        let k1 = (v1 * n).ceil().min(n);
        let k_nom = k_scale * spot_sigma(w0 * wmul).max(0.05);
        let at = |k: f64| -> P2 {
            let u = (k / n) as f32;
            [src[0] + (end[0] - src[0]) * u, src[1] + (end[1] - src[1]) * u]
        };
        let mut out = Vec::new();
        // Haze at piece ends, reusing the shared end of consecutive pieces.
        let mut last: Option<(f64, f32)> = None;
        let mut haze_at = |k: f64| -> f32 {
            if let Some((lk, v)) = last {
                if lk == k {
                    return v;
                }
            }
            let q = at(k);
            let v = density(q[0], q[1]) * intensity * gain;
            last = Some((k, v));
            v
        };
        let mut k = k0;
        while k < k1 {
            let (a, b) = (at(k), at(k + 1.0));
            // Wider with distance; the same power over a wider beam.
            let mid = ((k + 0.5) / n) as f32;
            let wpx = (w0 + div * l * mid) * wmul;
            let sig = spot_sigma(wpx).max(0.5);
            let r = 4.0 * sig;
            let off = a[0].max(b[0]) + r < 0.0
                || a[1].max(b[1]) + r < 0.0
                || a[0].min(b[0]) - r > w as f32
                || a[1].min(b[1]) - r > h as f32;
            if !off {
                let ea = haze_at(k);
                let eb = haze_at(k + 1.0);
                out.push(Prim::Seg { a, b, ca: scale3(color, ea * k_nom), cb: scale3(color, eb * k_nom), sigma: sig });
            }
            k += 1.0;
        }
        out
    });
    let total_prims: usize = beam_prims.iter().map(Vec::len).sum();
    check_count("laser_beams", "light pieces", total_prims + ends.len() + 1, MAX_PRIMS)?;
    let mut prims = Vec::with_capacity(total_prims + ends.len() + 1);
    for v in beam_prims {
        prims.extend(v);
    }
    // The aperture, and spots where aimed beams land.
    let ksrc = k_scale * spot_sigma(w0).max(0.05);
    prims.push(Prim::Dot {
        c: src,
        e: scale3(color, intensity * ksrc * w0 * 6.0 * (ends.len() as f32).sqrt()),
        sigma: spot_sigma(w0 * 2.5).max(0.7),
    });
    if aimed {
        let hit = p.f("hit") as f32;
        for &e in &ends {
            prims.push(Prim::Dot {
                c: e,
                e: scale3(color, hit * intensity * ksrc * w0 * 8.0),
                sigma: spot_sigma(w0 * 2.0).max(0.7),
            });
        }
    }
    let mut buf = LightBuf::try_like(layer, "laser_beams")?;
    splat(&mut buf, &prims);
    // The haze itself glows faintly around the beams.
    finish(layer, buf, &fin);
    Ok(Value::None)
}

fn laser_reach(p: &Params) -> f64 {
    Finish::reach(p.f("glow") as f32, p.len("glow_radius") as f32, p.f("haze") as f32 * 0.25)
}

/// Declares how far `laser_beams` reads around a pixel.
pub(crate) fn set_reach(reg: &mut doodla_core::op::Registry) {
    reg.set_reach("laser_beams", doodla_core::op::Reach::Fn(laser_reach));
}

#[cfg(test)]
mod tests {
    use crate::register;
    use doodla_core::op::{Env, Registry, Target, Value};
    use doodla_core::{Color, Layer};

    #[test]
    fn beams_rise_from_the_projector() {
        let mut l = Layer::filled(200, 200, 1.0, Color::BLACK);
        let mut reg = Registry::new();
        register(&mut reg);
        let args = vec![
            ("count".to_string(), Value::Int(1)),
            ("glow".to_string(), Value::Float(0.0)),
            ("haze".to_string(), Value::Float(1.0)),
        ];
        reg.call("laser_beams", Target::Layer(&mut l), args, Env::default()).unwrap();
        // Straight up from the bottom center.
        assert!(l.pixel(100, 100)[1] > 0.3, "{:?}", l.pixel(100, 100));
        assert!(l.pixel(40, 100)[1] < 0.1);
    }

    #[test]
    fn aimed_beams_land_on_their_targets() {
        let mut l = Layer::filled(200, 200, 1.0, Color::BLACK);
        let mut reg = Registry::new();
        register(&mut reg);
        let args = vec![
            ("x".to_string(), Value::Float(10.0)),
            ("y".to_string(), Value::Float(100.0)),
            ("targets".to_string(), Value::Points(vec![[180.0, 40.0]])),
            ("glow".to_string(), Value::Float(0.0)),
        ];
        reg.call("laser_beams", Target::Layer(&mut l), args, Env::default()).unwrap();
        assert!(l.pixel(180, 40)[1] > 0.5);
        assert!(l.pixel(185, 30)[1] < l.pixel(180, 40)[1]);
    }
}
