//! From input points to a [`Track`]: smoothed, evenly resampled samples in pixels with
//! pressure, tilt, speed and tip radius at each one.

use crate::input::StrokeIn;
use doodla_core::noise::Noise;
use doodla_core::op::check_count_f64;

/// How pressure varies along a stroke when the points carry none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    /// Quick touch-down, a slight swell, a little tremor, a longer lift-off.
    Natural,
    /// The same pressure everywhere.
    Even,
    /// Thin at both ends.
    Taper,
    /// Thin at the start.
    TaperIn,
    /// Thin at the end.
    TaperOut,
    /// Heavy on downstrokes, hairline on upstrokes (direction-aware calligraphy).
    Script,
}

impl Profile {
    /// Names used by ops.
    pub const NAMES: [&'static str; 7] = ["natural", "even", "taper", "taper_in", "taper_out", "script", "direction"];

    /// Looks up a profile by name.
    pub fn from_name(s: &str) -> Profile {
        match s {
            "even" => Profile::Even,
            "taper" => Profile::Taper,
            "taper_in" => Profile::TaperIn,
            "taper_out" => Profile::TaperOut,
            "script" | "direction" => Profile::Script,
            _ => Profile::Natural,
        }
    }
}

/// One evenly spaced point along a stroke, in layer pixels.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    /// Position.
    pub x: f32,
    /// Position.
    pub y: f32,
    /// Unit tangent.
    pub tx: f32,
    /// Unit tangent.
    pub ty: f32,
    /// Arc length from the start, pixels.
    pub s: f32,
    /// Pressure 0..1.
    pub p: f32,
    /// Tilt 0..1.
    pub tilt: f32,
    /// Speed 0..1.
    pub speed: f32,
    /// Tip radius in pixels (half the mark width, or half the nib length).
    pub r: f32,
    /// Ink fraction kept for marks thinner than a pixel (1 otherwise).
    pub fade: f32,
}

/// A stroke ready to rasterize.
///
/// When only part of a long stroke can reach the layer, the samples cover just that
/// part. Sample arc lengths count from the first sample; the stroke's own arc length
/// there is `s0`, so tapers and ink supply are unchanged by the clipping.
#[derive(Clone, Debug, Default)]
pub struct Track {
    /// Samples `ds` pixels apart (the last one may be closer).
    pub pts: Vec<Sample>,
    /// Spacing in pixels.
    pub ds: f32,
    /// Length of the whole stroke in pixels.
    pub len: f32,
    /// The stroke's arc length at the first sample.
    pub s0: f32,
}

impl Track {
    /// Arc length of the last sample (from the first).
    pub fn s_end(&self) -> f32 {
        self.pts.last().map(|q| q.s).unwrap_or(0.0)
    }

    /// Pressure, speed, tilt, radius and fade interpolated at arc length `s` from the
    /// first sample.
    #[inline]
    pub fn attrs(&self, s: f32) -> Sample {
        let n = self.pts.len();
        let f = (s / self.ds).clamp(0.0, (n - 1) as f32);
        let i = (f as usize).min(n.saturating_sub(2));
        let a = &self.pts[i];
        let b = &self.pts[(i + 1).min(n - 1)];
        // Exact position within the segment: the last one can be shorter than `ds`.
        let span = b.s - a.s;
        let t = if span > 1e-6 { ((s - a.s) / span).clamp(0.0, 1.0) } else { 0.0 };
        let tx = a.tx + (b.tx - a.tx) * t;
        let ty = a.ty + (b.ty - a.ty) * t;
        let tl = (tx * tx + ty * ty).sqrt();
        let (tx, ty) = if tl > 1e-6 { (tx / tl, ty / tl) } else { (a.tx, a.ty) };
        Sample {
            x: a.x + (b.x - a.x) * t,
            y: a.y + (b.y - a.y) * t,
            tx,
            ty,
            s,
            p: a.p + (b.p - a.p) * t,
            tilt: a.tilt + (b.tilt - a.tilt) * t,
            speed: a.speed + (b.speed - a.speed) * t,
            r: a.r + (b.r - a.r) * t,
            fade: a.fade + (b.fade - a.fade) * t,
        }
    }

    /// Bounding box of the samples padded by each radius plus `pad`.
    pub fn bounds(&self, pad: f32) -> (f32, f32, f32, f32) {
        let mut b = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for p in &self.pts {
            let r = p.r + pad;
            b = (b.0.min(p.x - r), b.1.min(p.y - r), b.2.max(p.x + r), b.3.max(p.y + r));
        }
        b
    }
}

/// How to turn input points into a track.
#[derive(Clone, Copy, Debug)]
pub struct TrackOpts {
    /// Layer origin in document units.
    pub origin: (f64, f64),
    /// Pixels per document unit.
    pub density: f64,
    /// Pixels per inch.
    pub px_per_inch: f32,
    /// Nominal tip size (mark width at full pressure), pixels.
    pub size_px: f32,
    /// 0..1 corner rounding and jitter removal.
    pub smooth: f32,
    /// 0..1 sideways tremor.
    pub wobble: f32,
    /// Pressure profile when points carry none.
    pub profile: Profile,
    /// Pressure level (scales the profile).
    pub pressure: f32,
    /// Speed level when points carry none.
    pub speed: f32,
    /// Tilt level when points carry none.
    pub tilt: f32,
    /// Seed for tremor and pressure jitter.
    pub seed: u64,
    /// The region (layer pixels: x0, y0, x1, y1) a mark can affect, already widened by
    /// the tip, padding, smoothing and tremor. Parts of the path farther out are not
    /// sampled.
    pub clip: Option<[f64; 4]>,
}

/// Most pixels of path one stroke may run near the layer (sampled about once a pixel).
pub const MAX_PATH_PX: usize = 20_000_000;

/// The part `t0..t1` of segment `a -> b` inside `r` (Liang-Barsky), if any.
fn clip_segment(a: [f64; 2], b: [f64; 2], r: &[f64; 4]) -> Option<(f64, f64)> {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (p, q) in [(-dx, a[0] - r[0]), (dx, r[2] - a[0]), (-dy, a[1] - r[1]), (dy, r[3] - a[1])] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

/// Cuts a polyline (with its input-index parameter) to the arc-length window `sa..sb`.
fn trim(pts: &[[f64; 2]], us: &[f32], cum: &[f64], sa: f64, sb: f64) -> (Vec<[f64; 2]>, Vec<f32>) {
    let at = |s: f64| -> ([f64; 2], f32) {
        let i = cum.partition_point(|&c| c <= s).clamp(1, pts.len() - 1);
        let seg = cum[i] - cum[i - 1];
        let t = if seg > 0.0 { ((s - cum[i - 1]) / seg).clamp(0.0, 1.0) } else { 0.0 };
        let (a, b) = (pts[i - 1], pts[i]);
        ([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], us[i - 1] + (us[i] - us[i - 1]) * t as f32)
    };
    let (p0, u0) = at(sa);
    let (p1, u1) = at(sb);
    let mut out = vec![p0];
    let mut out_u = vec![u0];
    for i in 0..pts.len() {
        if cum[i] > sa && cum[i] < sb {
            out.push(pts[i]);
            out_u.push(us[i]);
        }
    }
    out.push(p1);
    out_u.push(u1);
    (out, out_u)
}

#[inline]
fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    1.0 - (1.0 - x) * (1.0 - x)
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Linear interpolation of a per-point column at fractional input index `u`.
fn col_at(col: &[f32], u: f32) -> f32 {
    let n = col.len();
    if n == 1 {
        return col[0];
    }
    let f = u.clamp(0.0, (n - 1) as f32);
    let i = (f as usize).min(n - 2);
    let t = f - i as f32;
    col[i] + (col[i + 1] - col[i]) * t
}

/// Centripetal Catmull-Rom point between `p1` and `p2`.
fn catmull(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], t: f64) -> [f64; 2] {
    let d = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt().sqrt().max(1e-6);
    let (t0, t1) = (0.0, d(p0, p1));
    let t2 = t1 + d(p1, p2);
    let t3 = t2 + d(p2, p3);
    let tt = t1 + (t2 - t1) * t;
    let lerp = |a: [f64; 2], b: [f64; 2], ta: f64, tb: f64| {
        let w = if (tb - ta).abs() < 1e-12 { 0.0 } else { (tt - ta) / (tb - ta) };
        [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w]
    };
    let a1 = lerp(p0, p1, t0, t1);
    let a2 = lerp(p1, p2, t1, t2);
    let a3 = lerp(p2, p3, t2, t3);
    let b1 = lerp(a1, a2, t0, t2);
    let b2 = lerp(a2, a3, t1, t3);
    lerp(b1, b2, t1, t2)
}

/// Resamples a polyline (with an input-index parameter per point) every `step` pixels.
fn resample(pts: &[[f64; 2]], us: &[f32], step: f64) -> (Vec<[f64; 2]>, Vec<f32>) {
    let mut out = vec![pts[0]];
    let mut out_u = vec![us[0]];
    let mut carry = 0.0;
    for i in 1..pts.len() {
        let (a, b) = (pts[i - 1], pts[i]);
        let seg = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        if seg <= 0.0 {
            continue;
        }
        let mut d = step - carry;
        while d <= seg {
            let t = d / seg;
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            out_u.push(us[i - 1] + (us[i] - us[i - 1]) * t as f32);
            d += step;
        }
        carry = seg - (d - step);
    }
    let last = *pts.last().unwrap();
    let tail = out.last().unwrap();
    let rem = ((last[0] - tail[0]).powi(2) + (last[1] - tail[1]).powi(2)).sqrt();
    if rem > step * 0.05 {
        out.push(last);
        out_u.push(*us.last().unwrap());
    }
    (out, out_u)
}

/// Builds a track. `radius` maps a sample (with pressure, speed and tilt set) to a tip
/// radius in pixels. Returns `Ok(None)` for an empty input or one that cannot reach the
/// clip region, and an error when the part near the layer is absurdly long.
pub fn build(
    input: &StrokeIn,
    pressure_in: Option<&[f32]>,
    o: &TrackOpts,
    radius: impl Fn(&Sample) -> f32,
) -> doodla_core::Result<Option<Track>> {
    if input.pts.is_empty() {
        return Ok(None);
    }
    let d = o.density;
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(input.pts.len());
    let mut us: Vec<f32> = Vec::with_capacity(input.pts.len());
    for (i, p) in input.pts.iter().enumerate() {
        let q = [(p[0] - o.origin.0) * d, (p[1] - o.origin.1) * d];
        if let Some(l) = pts.last() {
            if (q[0] - l[0]).abs() + (q[1] - l[1]).abs() < 1e-4 {
                continue;
            }
        }
        pts.push(q);
        us.push(i as f32);
    }
    // A single point is a dot: a tiny segment so the tip has a direction.
    if pts.len() == 1 {
        let q = pts[0];
        pts.push([q[0] + 0.02, q[1]]);
        us.push(us[0]);
    }
    // Curve through the points when smoothing.
    if o.smooth > 0.0 && pts.len() > 2 {
        let n = pts.len();
        let mut dense = Vec::with_capacity(n * 4);
        let mut du = Vec::with_capacity(n * 4);
        for i in 0..n - 1 {
            let p0 = if i == 0 { [2.0 * pts[0][0] - pts[1][0], 2.0 * pts[0][1] - pts[1][1]] } else { pts[i - 1] };
            let p3 = if i + 2 >= n {
                [2.0 * pts[n - 1][0] - pts[n - 2][0], 2.0 * pts[n - 1][1] - pts[n - 2][1]]
            } else {
                pts[i + 2]
            };
            let seg = ((pts[i + 1][0] - pts[i][0]).powi(2) + (pts[i + 1][1] - pts[i][1]).powi(2)).sqrt();
            let k = (seg / 1.5).ceil().clamp(1.0, 256.0) as usize;
            for j in 0..k {
                let t = j as f64 / k as f64;
                dense.push(catmull(p0, pts[i], pts[i + 1], p3, t));
                du.push(us[i] + (us[i + 1] - us[i]) * t as f32);
            }
        }
        dense.push(pts[n - 1]);
        du.push(us[n - 1]);
        pts = dense;
        us = du;
    }
    // Keep only the stretch of path that can reach the layer.
    let mut cum = Vec::with_capacity(pts.len());
    let mut acc = 0.0f64;
    for i in 0..pts.len() {
        if i > 0 {
            acc += ((pts[i][0] - pts[i - 1][0]).powi(2) + (pts[i][1] - pts[i - 1][1]).powi(2)).sqrt();
        }
        cum.push(acc);
    }
    let total = acc;
    let (mut s_off, mut s_tail) = (0.0f64, 0.0f64);
    if let Some(r) = &o.clip {
        let (mut sa, mut sb) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 1..pts.len() {
            if let Some((t0, t1)) = clip_segment(pts[i - 1], pts[i], r) {
                let seg = cum[i] - cum[i - 1];
                sa = sa.min(cum[i - 1] + t0 * seg);
                sb = sb.max(cum[i - 1] + t1 * seg);
            }
        }
        if sa > sb {
            return Ok(None);
        }
        check_count_f64(
            "points",
            "pixels of one stroke's path near the canvas (check for runaway coordinates)",
            sb - sa,
            MAX_PATH_PX,
        )?;
        if sa > 1e-9 || sb < total - 1e-9 {
            let (p, u) = trim(&pts, &us, &cum, sa, sb);
            pts = p;
            us = u;
            s_off = sa;
            s_tail = total - sb;
        }
    } else {
        check_count_f64("points", "pixels of one stroke's path", total, MAX_PATH_PX)?;
    }
    // Even 1 px spacing for smoothing and tremor.
    let (mut fine, fine_u) = resample(&pts, &us, 1.0);
    let n = fine.len();
    if o.smooth > 0.0 && n > 4 {
        let sigma = (o.smooth as f64 * (o.size_px as f64 * 1.5 + 0.03 * o.px_per_inch as f64)).max(0.5);
        let k = (sigma * 2.5).ceil() as usize;
        let w: Vec<f64> = (0..=k).map(|j| (-(j as f64).powi(2) / (2.0 * sigma * sigma)).exp()).collect();
        let src = fine.clone();
        for i in 1..n - 1 {
            let kk = k.min(i).min(n - 1 - i);
            let mut acc = [src[i][0] * w[0], src[i][1] * w[0]];
            let mut tot = w[0];
            for j in 1..=kk {
                acc[0] += (src[i - j][0] + src[i + j][0]) * w[j];
                acc[1] += (src[i - j][1] + src[i + j][1]) * w[j];
                tot += 2.0 * w[j];
            }
            fine[i] = [acc[0] / tot, acc[1] / tot];
        }
    }
    if o.wobble > 0.0 && n > 2 {
        let noise = Noise::new(o.seed ^ 0x77_0b);
        let amp = o.wobble as f64 * (o.size_px as f64 * 0.6 + 0.012 * o.px_per_inch as f64);
        let lam = 0.35 * o.px_per_inch as f64;
        let src = fine.clone();
        for i in 0..n {
            let (a, b) = (src[i.saturating_sub(1)], src[(i + 1).min(n - 1)]);
            let (tx, ty) = (b[0] - a[0], b[1] - a[1]);
            let l = (tx * tx + ty * ty).sqrt().max(1e-9);
            let s = i as f64 + s_off;
            let off = amp
                * (noise.gradient2(s / lam, 0.5) as f64 * 0.8 + noise.gradient2(s / (lam * 0.3), 7.5) as f64 * 0.25);
            fine[i] = [src[i][0] - ty / l * off, src[i][1] + tx / l * off];
        }
    }
    // Final spacing follows the tip size so wide tips stay cheap.
    let ds = (o.size_px / 6.0).clamp(0.4, 3.0) as f64;
    let (pos, pos_u) = resample(&fine, &fine_u, ds);
    let pos_u = if pos_u.len() == pos.len() { pos_u } else { vec![0.0; pos.len()] };
    let _ = fine_u;
    let m = pos.len();
    let mut out: Vec<Sample> = Vec::with_capacity(m.max(2));
    let mut s = 0.0f64;
    for i in 0..m {
        if i > 0 {
            s += ((pos[i][0] - pos[i - 1][0]).powi(2) + (pos[i][1] - pos[i - 1][1]).powi(2)).sqrt();
        }
        let (a, b) = (pos[i.saturating_sub(1)], pos[(i + 1).min(m - 1)]);
        let (tx, ty) = (b[0] - a[0], b[1] - a[1]);
        let l = (tx * tx + ty * ty).sqrt();
        let (tx, ty) = if l > 1e-9 { (tx / l, ty / l) } else { (1.0, 0.0) };
        out.push(Sample {
            x: pos[i][0] as f32,
            y: pos[i][1] as f32,
            tx: tx as f32,
            ty: ty as f32,
            s: s as f32,
            ..Default::default()
        });
    }
    if out.len() == 1 {
        let mut b = out[0];
        b.x += 0.02;
        b.s += 0.02;
        out.push(b);
    }
    let len = (out.last().unwrap().s as f64 + s_off + s_tail).max(1e-3) as f32;
    // Turning rate, for slowing down in tight curves.
    let curv: Vec<f32> = {
        let k = ((o.size_px * 1.5 / ds as f32).ceil() as usize).max(1);
        (0..out.len())
            .map(|i| {
                let a = &out[i.saturating_sub(k)];
                let b = &out[(i + k).min(out.len() - 1)];
                let dot = (a.tx * b.tx + a.ty * b.ty).clamp(-1.0, 1.0);
                let arc = (b.s - a.s).max(1e-3);
                dot.acos() / arc
            })
            .collect()
    };
    let noise = Noise::new(o.seed ^ 0x9e55);
    let inch = o.px_per_inch.max(1.0);
    let a_in = (0.03 * inch + o.size_px * 0.8).min(len * 0.2);
    let a_out = (0.07 * inch + o.size_px * 2.0).min(len * 0.35);
    // Downstroke weight for direction-aware calligraphy (`script` / `direction`):
    // Gaussian-smoothed vertical direction so upstrokes drop cleanly to pure hairlines
    // and downstrokes swell with confident thick-and-thin contrast.
    let down: Vec<f32> = if o.profile == Profile::Script {
        let k = ((o.size_px * 1.5 / ds as f32).ceil() as usize).max(1);
        let sigma = (k as f32 * 0.55).max(1.0);
        let inv2s2 = 0.5 / (sigma * sigma);
        (0..out.len())
            .map(|i| {
                let lo = i.saturating_sub(k);
                let hi = (i + k).min(out.len() - 1);
                let mut sum = 0.0f32;
                let mut wtot = 0.0f32;
                for j in lo..=hi {
                    let d = j as f32 - i as f32;
                    let w = (-d * d * inv2s2).exp();
                    sum += out[j].ty * w;
                    wtot += w;
                }
                let avg = sum / wtot.max(1e-6);
                // Upstrokes (ty <= 0) stay hairline (~0); downstrokes ramp smoothly to full swell.
                smoothstep(-0.04, 0.80, avg).powf(1.15)
            })
            .collect()
    } else {
        Vec::new()
    };
    let s_in = (0.015 * inch + o.size_px * 0.5).min(len * 0.12);
    let s_out = (0.03 * inch + o.size_px * 1.0).min(len * 0.18);
    let last_u = (input.pts.len() - 1) as f32;
    for (i, q) in out.iter_mut().enumerate() {
        let u = pos_u.get(i).copied().unwrap_or(0.0).min(last_u);
        // Profiles follow the whole stroke's arc length.
        let sg = (q.s as f64 + s_off) as f32;
        let t = sg / len;
        let natural_env = (0.3 + 0.7 * ease(sg / a_in.max(1e-3))) * (0.12 + 0.88 * ease((len - sg) / a_out.max(1e-3)));
        q.p = if let Some(col) = input.pressure.as_deref() {
            col_at(col, u)
        } else if let Some(col) = pressure_in {
            col_at(col, u)
        } else {
            let sd = sg as f64 / inch as f64;
            let tremor = 1.0 + 0.07 * noise.gradient2(sd / 0.12, 1.5) + 0.035 * noise.gradient2(sd / 0.035, 9.5);
            let env = match o.profile {
                Profile::Natural => natural_env * (1.0 + 0.08 * (std::f32::consts::PI * t).sin()) * tremor,
                Profile::Even => 1.0,
                Profile::Taper => ease(t / 0.3) * ease((1.0 - t) / 0.3),
                Profile::TaperIn => ease(t / 0.5),
                Profile::TaperOut => ease((1.0 - t) / 0.5),
                Profile::Script => {
                    let script_ends =
                        (0.2 + 0.8 * ease(sg / s_in.max(1e-3))) * (0.1 + 0.9 * ease((len - sg) / s_out.max(1e-3)));
                    let mild_tremor = 1.0 + 0.03 * noise.gradient2(sd / 0.14, 1.5);
                    script_ends * down[i] * mild_tremor
                }
            };
            (o.pressure * env).clamp(0.0, 1.0)
        };
        q.tilt = input.tilt.as_deref().map(|c| col_at(c, u)).unwrap_or(o.tilt);
        q.speed = match input.speed.as_deref() {
            Some(c) => col_at(c, u),
            None if o.profile == Profile::Even => o.speed,
            None => {
                let ends = (0.55 + 0.45 * ease(sg / (a_in * 1.5).max(1e-3)))
                    * (0.6 + 0.4 * ease((len - sg) / a_out.max(1e-3)));
                let turn = 1.0 / (1.0 + curv[i] * o.size_px.max(2.0) * 1.2);
                (o.speed * ends * (0.4 + 0.6 * turn)).clamp(0.0, 1.0)
            }
        };
    }
    for q in out.iter_mut() {
        let r = radius(q);
        q.fade = 1.0;
        q.r = r;
    }
    Ok(Some(Track { pts: out, ds: ds as f32, len, s0: s_off as f32 }))
}

/// Keeps marks thinner than a pixel at half a pixel radius and fades their ink to match,
/// so hairlines keep their weight at any density.
pub fn hairline(track: &mut Track, min_r: f32) {
    for q in track.pts.iter_mut() {
        if q.r < min_r {
            q.fade = (q.r / min_r).max(0.0);
            q.r = min_r;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> TrackOpts {
        TrackOpts {
            origin: (0.0, 0.0),
            density: 2.0,
            px_per_inch: 192.0,
            size_px: 6.0,
            smooth: 0.0,
            wobble: 0.0,
            profile: Profile::Natural,
            pressure: 1.0,
            speed: 0.5,
            tilt: 0.0,
            seed: 1,
            clip: None,
        }
    }

    #[test]
    fn straight_track_has_even_spacing_and_tapers() {
        let s = StrokeIn { pts: vec![[0.0, 0.0], [100.0, 0.0]], ..Default::default() };
        let t = build(&s, None, &opts(), |q| 3.0 * q.p).unwrap().unwrap();
        assert!((t.len - 200.0).abs() < 0.5);
        for w in t.pts.windows(2) {
            assert!((w[1].s - w[0].s - t.ds).abs() < 1e-3 || w[1].s >= t.len - t.ds);
        }
        let mid = t.attrs(t.len * 0.5).p;
        assert!(t.pts[0].p < mid && t.pts.last().unwrap().p < mid);
    }

    #[test]
    fn pressure_column_wins() {
        let s = StrokeIn { pts: vec![[0.0, 0.0], [50.0, 0.0]], pressure: Some(vec![0.2, 0.2]), ..Default::default() };
        let t = build(&s, None, &opts(), |q| q.p).unwrap().unwrap();
        assert!(t.pts.iter().all(|q| (q.p - 0.2).abs() < 1e-6));
    }

    #[test]
    fn smoothing_keeps_endpoints() {
        let s = StrokeIn { pts: vec![[0.0, 0.0], [20.0, 20.0], [40.0, 0.0]], ..Default::default() };
        let mut o = opts();
        o.smooth = 1.0;
        let t = build(&s, None, &o, |_| 1.0).unwrap().unwrap();
        let (a, b) = (t.pts[0], *t.pts.last().unwrap());
        assert!(a.x.abs() < 0.01 && a.y.abs() < 0.01);
        assert!((b.x - 80.0).abs() < 0.01 && b.y.abs() < 0.01);
    }

    #[test]
    fn clipping_samples_only_what_can_show_and_keeps_the_profile() {
        let s = StrokeIn { pts: vec![[0.0, 50.0], [1000.0, 50.0]], ..Default::default() };
        let mut o = opts();
        o.density = 1.0;
        o.profile = Profile::Taper;
        let full = build(&s, None, &o, |q| 3.0 * q.p).unwrap().unwrap();
        o.clip = Some([300.0, 0.0, 400.0, 100.0]);
        let part = build(&s, None, &o, |q| 3.0 * q.p).unwrap().unwrap();
        assert!((part.len - full.len).abs() < 0.5, "{} {}", part.len, full.len);
        assert!((part.s0 - 300.0).abs() < 0.5 && part.pts.len() < full.pts.len() / 5);
        // The same point of the stroke has the same pressure either way.
        let a = full.attrs(350.0);
        let b = part.attrs(350.0 - part.s0);
        assert!((a.x - b.x).abs() < 0.01 && (a.p - b.p).abs() < 1e-3, "{a:?} {b:?}");
        // Wholly outside: nothing to draw.
        o.clip = Some([0.0, 200.0, 100.0, 300.0]);
        assert!(build(&s, None, &o, |q| q.p).unwrap().is_none());
        // Absurdly long near the canvas: an error, not an allocation.
        let zig = StrokeIn { pts: vec![[-1e10, 50.0], [1e10, 50.0], [-1e10, 51.0]], ..Default::default() };
        o.clip = Some([0.0, 0.0, 100.0, 100.0]);
        assert!(build(&zig, None, &o, |q| q.p).is_err());
    }

    #[test]
    fn attrs_on_a_short_last_segment_reach_the_end() {
        let s = StrokeIn { pts: vec![[0.0, 0.0], [1.0, 0.0]], pressure: Some(vec![0.2, 1.0]), ..Default::default() };
        let mut o = opts();
        o.density = 1.0;
        o.size_px = 18.0;
        let t = build(&s, None, &o, |q| q.p).unwrap().unwrap();
        assert!((t.attrs(t.s_end()).p - 1.0).abs() < 1e-4);
    }
}
