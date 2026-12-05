//! Volumetric 3D toroidal vortex rings for `smoke_ring(..., roll > 0)`.
//!
//! A rolling smoke ring is a 3D torus seen in perspective: it propels itself forward
//! while decelerating, expands as it entrains air, rolls smoke poloidally around its
//! tube into helical filaments, develops gentle Widnall azimuthal wobble, and sheds a
//! gossamer wispy wake behind it. Integrating optical density along each pixel's
//! viewing ray through the tilted 3D torus gives true limb brightening and volumetric
//! overlap while remaining pure, deterministic and smooth in `t`.

use crate::fast_noise::{grad2, seed_key};
use crate::flow::{Air, Heat};
use crate::plume::Motion;
use crate::source::Source;
use doodla_core::rng::hash2;
use doodla_core::{Field, par};

/// One active 3D toroidal ring instance at a specific age.
#[derive(Clone, Copy)]
struct RingInstance {
    cx: f32,
    cy: f32,
    dir: [f32; 2],
    tx: f32,
    ty: f32,
    r_maj: f32,
    a_tube: f32,
    tilt_sin: f32,
    tilt_cos: f32,
    age: f32,
    roll: f32,
    s_total: f32,
    wob_amp: f32,
    wake_len: f32,
    /// Peak density multiplier (source amount * birth * decay).
    gain: f32,
    /// Azimuthal Widnall wobble phases.
    p2: f32,
    p3: f32,
    p4: f32,
    p5: f32,
    /// Noise keys for this ring instance.
    sk1: u64,
    sk2: u64,
    sk3: u64,
    sk_wake: u64,
    /// Band-limiting factor for fine tube striations (0..1).
    fine_fade: f32,
    /// Normalized pixel-filter variance `(0.85 px / a_tube)^2` for smooth anti-aliasing on small rings.
    aa_var: f32,
}

#[inline(always)]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let d = e1 - e0;
    let t = if d.abs() < 1e-6 { if x >= e1 { 1.0 } else { 0.0 } } else { ((x - e0) / d).clamp(0.0, 1.0) };
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
fn unit_phase(h: u64) -> f32 {
    ((h >> 40) as f32 / ((1u32 << 24) as f32)) * std::f32::consts::TAU
}

/// Returns true if a source should be rendered as a 3D volumetric toroidal smoke ring.
#[inline]
pub fn is_toroidal_ring(s: &Source) -> bool {
    s.roll > 0.0 && s.ring_radii.is_some()
}

/// Adds column density from all 3D toroidal smoke rings (`smoke_ring(..., roll > 0)`)
/// onto `dens` (`width x height` at `origin` with `dens_px` pixels per document unit).
#[allow(clippy::too_many_arguments)]
pub fn add_toroidal_rings(
    sources: &[Source],
    air: &Air,
    heat: &[Heat],
    motion: &Motion,
    obstacle: Option<&Field>,
    t: f64,
    age_horizon: f64,
    ring_period: f64,
    width: usize,
    _height: usize,
    origin: (f64, f64),
    dens_px: f64,
    dens: &mut [f32],
) {
    let mut instances: Vec<RingInstance> = Vec::new();
    let life = motion.life.max(1e-6) as f32;
    let fade_end = age_horizon as f32;
    let inv_fade_len = 1.0 / (0.3 * fade_end).max(1e-6);

    for (src_id, s) in sources.iter().enumerate() {
        let Some([rx0_d, ry0_d]) = s.ring_radii else {
            continue;
        };
        if s.roll <= 0.0 || s.amount <= 0.0 {
            continue;
        }
        let (x0, y0) = match &s.shape {
            crate::source::Shape::Polyline { pts, .. } if !pts.is_empty() => {
                let n = pts.len() as f64;
                (pts.iter().map(|p| p[0]).sum::<f64>() / n, pts.iter().map(|p| p[1]).sum::<f64>() / n)
            }
            _ => continue,
        };
        let (mvx, mvy) = air.mean_at(heat, x0, y0);
        let vm = (mvx * mvx + mvy * mvy).sqrt();
        let (dir, v_mean) = if vm > 1e-4 {
            ([(mvx / vm) as f32, (mvy / vm) as f32], vm as f32)
        } else {
            ([0.0, -1.0], air.rise.abs().max(air.scale * 0.15) as f32)
        };
        let tx = -dir[1];
        let ty = dir[0];
        let roll = s.roll as f32;
        let rx0 = rx0_d.abs().max(2.0) as f32;
        let ry0 = ry0_d.abs().max(1e-3) as f32;
        // Keep a natural 3/4 perspective tilt so the ring's hollow center stays clearly visible.
        let base_tilt_sin = (ry0 / rx0).clamp(0.42, 0.88);
        let sigma0 = (s.size.unwrap_or(motion.size).max(1e-3) * 0.5) as f32;
        let v_boost = 0.36 * v_mean * roll.sqrt().min(1.8);
        let tau_dec = 1.6f32;
        let expand_rate = 0.125 * roll.min(2.5);

        let mut push_ring = |age: f32, dur: f32, idx: i64| {
            if age <= 1e-4 || age >= fade_end {
                return;
            }
            let h_u = ((fade_end - age) * inv_fade_len).clamp(0.0, 1.0);
            let h_fade = h_u * h_u * (3.0 - 2.0 * h_u);
            let birth = smoothstep(0.0, (dur * 0.85).max(0.08), age);
            let decay = (-age / life).exp() * h_fade;
            let gain = s.amount as f32 * birth * decay;
            if gain <= 1e-5 {
                return;
            }

            let dec = 1.0 + age / tau_dec;
            let s_total = v_mean * age + v_boost * tau_dec * dec.ln();
            let r_maj = rx0 + expand_rate * s_total;

            // Deterministic per-ring seed so periodic rings each have distinct organic character.
            let rseed = hash2(air.seed ^ 0x7020_51a9, src_id as i64, idx);
            let sk1 = seed_key(rseed ^ 0x1111_2222);
            let sk2 = seed_key(rseed ^ 0x3333_4444);
            let sk3 = seed_key(rseed ^ 0x5555_6666);
            let sk_wake = seed_key(air.seed ^ 0x9988_7766 ^ (src_id as u64).wrapping_mul(0x9e37_79b9));

            // Gentle ambient sway & tilt perturbation driven by turbulence.
            let turb = air.turbulence as f32;
            let sway_env = turb * smoothstep(0.0, 2.2, age);
            let sway_lat = if sway_env > 1e-5 {
                let s_n = grad2(sk3, age as f64 * 0.35 + 1.7, idx as f64 * 3.1);
                s_n * (air.scale as f32 * 0.16).min(r_maj * 0.65) * sway_env
            } else {
                0.0
            };
            let tilt_jitter = if sway_env > 1e-5 {
                grad2(sk3, age as f64 * 0.28 + 9.3, idx as f64 * 5.7) * 0.06 * sway_env
            } else {
                0.0
            };
            let tilt_sin = (base_tilt_sin + tilt_jitter).clamp(0.40, 0.90);
            let tilt_cos = (1.0 - tilt_sin * tilt_sin).max(0.0).sqrt();

            // Soft toroidal core radius: keeps an unmistakable dark hollow center while
            // broadening gently as the ring entrains ambient air.
            let max_tube = (0.24 * r_maj).min(0.40 * r_maj * tilt_sin);
            let a_tube = (sigma0 * 0.68 + 0.095 * r_maj + motion.spread as f32 * v_mean * age * 0.30)
                .clamp((sigma0 * 0.48).min(max_tube), max_tube);

            let cx = x0 as f32 + dir[0] * s_total + tx * sway_lat;
            let cy = y0 as f32 + dir[1] * s_total + ty * sway_lat;

            let wob_amp = ((0.032 + 0.095 * turb) * smoothstep(0.0, 1.8, age) * (1.0 + 0.16 * age)).min(0.15);
            let wake_len = (1.65 * r_maj + 2.2 * a_tube) * smoothstep(0.0, 0.70, age);
            let a_px = (a_tube * dens_px as f32).max(1e-3);
            let fine_fade = smoothstep(2.0, 5.5, a_px);
            let aa_var = (0.85 / a_px).powi(2).min(1.5);

            instances.push(RingInstance {
                cx,
                cy,
                dir,
                tx,
                ty,
                r_maj,
                a_tube,
                tilt_sin,
                tilt_cos,
                age,
                roll,
                s_total,
                wob_amp,
                wake_len,
                gain,
                p2: unit_phase(hash2(rseed, 2, 0)),
                p3: unit_phase(hash2(rseed, 3, 1)),
                p4: unit_phase(hash2(rseed, 4, 2)),
                p5: unit_phase(hash2(rseed, 5, 3)),
                sk1,
                sk2,
                sk3,
                sk_wake,
                fine_fade,
                aa_var,
            });
        };

        if let Some(st) = s.start {
            let sp = s.stop.unwrap_or(st + 0.28);
            let dur = (sp - st).abs().max(0.08) as f32;
            let age = (t - st) as f32;
            push_ring(age, dur, 0);
        } else if let Some(sp) = s.stop {
            let age = (t - (sp - 0.26)) as f32;
            push_ring(age, 0.26, 0);
        } else {
            let period = ring_period.max(0.8);
            let n_latest = ((t - 0.13) / period).floor() as i64;
            for k in 0..32i64 {
                let idx = n_latest - k;
                let te = 0.13 + idx as f64 * period;
                let age = (t - te) as f32;
                if age > fade_end {
                    break;
                }
                if age > 0.0 {
                    push_ring(age, 0.26, idx);
                }
            }
        }
    }

    if instances.is_empty() {
        return;
    }

    let inv_dens = 1.0 / dens_px;
    let inv_scale = (1.0 / motion.air.scale.max(1e-6)) as f32;

    // Precompute screen-space bounding boxes (wide enough for the diffuse outer halo).
    let bboxes: Vec<[f32; 4]> = instances
        .iter()
        .map(|r| {
            let r_ext = r.r_maj * (1.0 + r.wob_amp) + 3.9 * r.a_tube;
            let v_fwd = r_ext * r.tilt_sin + 3.9 * r.a_tube;
            let v_bwd = v_fwd + r.wake_len;
            let corners = [
                (r.cx - r.tx * r_ext + r.dir[0] * v_fwd, r.cy - r.ty * r_ext + r.dir[1] * v_fwd),
                (r.cx + r.tx * r_ext + r.dir[0] * v_fwd, r.cy + r.ty * r_ext + r.dir[1] * v_fwd),
                (r.cx - r.tx * r_ext - r.dir[0] * v_bwd, r.cy - r.ty * r_ext - r.dir[1] * v_bwd),
                (r.cx + r.tx * r_ext - r.dir[0] * v_bwd, r.cy + r.ty * r_ext - r.dir[1] * v_bwd),
            ];
            let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for (px, py) in corners {
                x0 = x0.min(px);
                y0 = y0.min(py);
                x1 = x1.max(px);
                y1 = y1.max(py);
            }
            [x0, y0, x1, y1]
        })
        .collect();

    par::rows_mut(dens, width, |y, row| {
        let py = (origin.1 + (y as f64 + 0.5) * inv_dens) as f32;
        let mut any_row = false;
        for b in &bboxes {
            if py >= b[1] && py <= b[3] {
                any_row = true;
                break;
            }
        }
        if !any_row {
            return;
        }
        for (x, o) in row.iter_mut().enumerate() {
            let px = (origin.0 + (x as f64 + 0.5) * inv_dens) as f32;
            let mut sum = 0.0f32;
            for (r, b) in instances.iter().zip(&bboxes) {
                if px < b[0] || px > b[2] || py < b[1] || py > b[3] {
                    continue;
                }
                sum += eval_ring(r, px, py, inv_scale);
            }
            if sum > 0.0 {
                if let Some(ob) = obstacle {
                    let sol = ob.sample(px as f64, py as f64).clamp(0.0, 1.0);
                    sum *= (1.0 - sol).max(0.0);
                }
                *o += sum;
            }
        }
    });
}

#[inline]
fn eval_ring(r: &RingInstance, px: f32, py: f32, inv_scale: f32) -> f32 {
    let rx = px - r.cx;
    let ry = py - r.cy;
    let u = rx * r.tx + ry * r.ty;
    let v = rx * r.dir[0] + ry * r.dir[1];

    let r_outer = r.r_maj * (1.0 + r.wob_amp) + 3.8 * r.a_tube;
    if u.abs() > r_outer {
        return 0.0;
    }
    let v_torus = r_outer * r.tilt_sin + 3.8 * r.a_tube;
    if v > v_torus || v < -(v_torus + r.wake_len) {
        return 0.0;
    }

    let mut total = 0.0f32;

    // 1. Volumetric 3D torus ray integration with soft diffuse entrainment halo.
    if v >= -v_torus {
        let slab_z = 3.8 * r.a_tube;
        let z_mid = v * r.tilt_cos / r.tilt_sin;
        let dz_slab = slab_z / r.tilt_sin;
        let mut z0 = z_mid - dz_slab;
        let mut z1 = z_mid + dz_slab;
        if r.tilt_cos > 1e-4 {
            let y_lim = (r_outer * r_outer - u * u).max(0.0).sqrt();
            let zy0 = (-y_lim - v * r.tilt_sin) / r.tilt_cos;
            let zy1 = (y_lim - v * r.tilt_sin) / r.tilt_cos;
            z0 = z0.max(zy0);
            z1 = z1.min(zy1);
        }
        if z1 > z0 {
            const STEPS: usize = 32;
            let dz = (z1 - z0) / STEPS as f32;
            let inv_a = 1.0 / r.a_tube.max(1e-4);
            let max_rho2 = (3.75 * r.a_tube) * (3.75 * r.a_tube);
            let roll_rate = 1.6 * r.roll * r.age;
            let age_turb = smoothstep(0.15, 2.2, r.age);
            let inv_r_maj = 1.0 / r.r_maj.max(1e-4);
            let mut acc = 0.0f32;
            let mut rim_acc = 0.0f32;

            for s in 0..STEPS {
                let z = z0 + (s as f32 + 0.5) * dz;
                let tx3 = u;
                let ty3 = v * r.tilt_sin + z * r.tilt_cos;
                let tz3 = v * r.tilt_cos - z * r.tilt_sin;
                let r_xy = (tx3 * tx3 + ty3 * ty3).sqrt();
                if r_xy < 1e-4 {
                    continue;
                }
                let inv_r = 1.0 / r_xy;
                let ct = tx3 * inv_r;
                let st = ty3 * inv_r;

                // Widnall azimuthal wobble (harmonics 2..5 from Chebyshev recurrences).
                let (dr_wob, dz_wob) = if r.wob_amp > 1e-4 {
                    let c2 = 2.0 * ct * ct - 1.0;
                    let s2 = 2.0 * st * ct;
                    let c3 = 2.0 * ct * c2 - ct;
                    let s3 = 2.0 * st * c2 + st;
                    let c4 = 2.0 * c2 * c2 - 1.0;
                    let s4 = 2.0 * s2 * c2;
                    let c5 = 2.0 * ct * c4 - c3;
                    let s5 = 2.0 * st * c4 + s3;
                    let sin_p = |c: f32, s: f32, p: f32| {
                        let (sp, cp) = p.sin_cos();
                        s * cp + c * sp
                    };
                    let w_r = 0.48 * sin_p(c3, s3, r.p3) + 0.34 * sin_p(c4, s4, r.p4) + 0.18 * sin_p(c5, s5, r.p5);
                    let w_z = 0.60 * sin_p(c2, s2, r.p2) + 0.40 * sin_p(c3, s3, r.p3 + 1.2);
                    (r.r_maj * r.wob_amp * w_r, r.a_tube * 0.52 * r.wob_amp * w_z)
                } else {
                    (0.0, 0.0)
                };

                let d_rad = r_xy - (r.r_maj + dr_wob);
                let d_ax = tz3 - dz_wob;
                let rho2 = d_rad * d_rad + d_ax * d_ax;
                if rho2 > max_rho2 {
                    continue;
                }
                let rho = rho2.sqrt();
                let nr = rho * inv_a;

                // Poloidal roll-up angle with differential vortex shear.
                let alpha = d_ax.atan2(d_rad);
                let roll_ang = alpha - roll_rate / (0.75 + 0.85 * nr * nr);
                let (sa, ca) = roll_ang.sin_cos();

                // Broad, soft 3D turbulent smoke eddies wrapping organically around the torus.
                let n1 = grad2(
                    r.sk1,
                    (ct * 1.65 + 0.48 * ca) as f64,
                    (st * 1.65 + 0.48 * sa + nr * 0.48 - r.age * 0.08) as f64,
                );
                let n2 = if r.fine_fade > 1e-3 {
                    grad2(
                        r.sk2,
                        (ct * 3.4 + 0.78 * ca - nr * 0.72) as f64,
                        (st * 3.4 + 0.78 * sa + nr * 0.85 + r.age * 0.12) as f64,
                    ) * r.fine_fade
                } else {
                    0.0
                };
                let az_n = grad2(r.sk3, (ct * 1.6) as f64, (st * 1.6) as f64 + r.age as f64 * 0.10);

                // Feathery, billowy radial displacement so the ring dissolves softly into air.
                let puff_displace = (0.34 + 0.30 * age_turb) * r.fine_fade * (0.68 * n1 + 0.32 * n2 + 0.30 * az_n);
                let nr_eff = (nr - puff_displace * smoothstep(0.15, 1.15, nr)).max(0.0);

                // Two-component diffuse vortex profile: soft rolling core + broad outer
                // entrainment halo that feathers smoothly into dark air while preserving
                // a dark hollow center.
                let core_var = 0.86 + 0.30 * age_turb + r.aa_var;
                let core = (-0.5 * nr_eff * nr_eff / core_var).exp() * (0.72 / core_var).sqrt();
                let shell = 0.84 + 0.20 * r.fine_fade * (-0.5 * ((nr_eff - 0.55) / 0.54).powi(2)).exp();
                let halo_var = 3.05 + 1.15 * age_turb + r.aa_var;
                let hole_guard = smoothstep(0.36, 0.80, r_xy * inv_r_maj);
                let halo = 0.22 * hole_guard * (-0.5 * nr_eff * nr_eff / halo_var).exp();
                let outer_cut = smoothstep(3.75, 1.80, nr);
                let base_prof = (core * shell + halo) * outer_cut;

                // Soft cloudy poloidal roll-up + gentle azimuthal variation (no fibrous streaks).
                let roll_puff =
                    0.91 + 0.13 * r.fine_fade * (roll_ang + 1.4 * n1).sin() * smoothstep(0.15, 0.85, nr_eff);
                let wisp_mod = (0.86 + 0.26 * n1 + 0.12 * n2).clamp(0.42, 1.38);
                let az_mod = (0.88 + 0.20 * az_n).clamp(0.55, 1.30);
                // Perspective depth richness (`st < 0` is nearer side on y-down rising ring).
                let depth_cue = 1.0 - 0.15 * st;

                let local = base_prof * roll_puff * wisp_mod * az_mod * depth_cue;
                acc += local * dz;
                // Soft velvety outer mist of the vortex tube.
                let skin = smoothstep(0.35, 1.15, nr_eff) * smoothstep(2.45, 1.15, nr_eff) * outer_cut;
                rim_acc += skin * (0.62 + 0.38 * (n1 + 0.35 * n2).max(-0.5)) * az_mod * depth_cue * dz;
            }
            // Normalize chord integral by tube diameter so limbs naturally glow brighter.
            let norm = 1.0 / (2.90 * r.a_tube).max(1e-4);
            let rim_k = 0.11 * (0.45 + 0.55 * r.fine_fade);
            total += (acc * 0.85 + rim_acc * rim_k) * norm;
        }
    }

    // 2. Soft misty wake peeling continuously off the trailing edges of the ring.
    let wake_start = 0.06 * r.r_maj * r.tilt_sin;
    let b = wake_start - v;
    if r.wake_len > 1e-3 && b > 0.0 && b < r.wake_len {
        let sb = b / r.wake_len;
        let along = smoothstep(0.0, 0.22, sb) * (1.0 - sb).powf(1.85);
        if along > 1e-4 {
            // Soft entrainment curtains shed from left/right outer rims and merging inward.
            let r_wake = r.r_maj * (0.94 - 0.40 * sb);
            let w_band = (r.a_tube * (1.28 + 2.15 * sb)).max(3.5);
            let du_rim = (u.abs() - r_wake).abs();
            let rim_env = (-0.5 * (du_rim / w_band).powi(2)).exp();
            // Soft central downwash veil.
            let core_env = 0.58 * (-0.5 * (u / (w_band * 1.25)).powi(2)).exp() * smoothstep(0.06, 0.40, sb);
            let env = (rim_env + core_env) * along;
            if env > 1e-4 {
                // Anchor wake mist in the air (`s_total - b`) so it drifts smoothly behind the ring.
                let air_s = r.s_total - b;
                let fu = (u * inv_scale * 2.6) as f64;
                let fs = (air_s * inv_scale * 1.0) as f64;
                let warp = grad2(r.sk_wake, fu * 0.60 + 3.1, fs * 0.60 - 1.4);
                let f1 = grad2(r.sk_wake, fu * 1.35 + 0.75 * warp as f64, fs * 0.85 + 7.2);
                let f2 = if r.fine_fade > 1e-3 {
                    grad2(r.sk_wake, fu * 2.6 - 0.80 * warp as f64 + 13.0, fs * 1.5 - 4.5) * r.fine_fade
                } else {
                    0.0
                };
                let mist = smoothstep(-0.35, 0.65, f1 * 0.75 + f2 * 0.35);
                let curl_ridge = (1.0 - (f1 + 0.30 * f2).abs().min(1.0)).powi(2);
                let wake_gain = 0.14 + 0.16 * r.fine_fade;
                total += wake_gain * env * (0.64 * mist + 0.36 * curl_ridge * smoothstep(-0.40, 0.45, f1));
            }
        }
    }

    total * r.gain
}
