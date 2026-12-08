//! Shadows under a picture: drop, contact, long and lifted-corner.

use crate::util::{
    Bounds, alpha_bounds_dual, alpha_of, blur_mask, cast, ensure_margin_with_bounds, put_under, put_under_shifted, rgb,
    sample_mask, smoothstep,
};
use doodla_core::op::{Env, OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Target, Value};
use doodla_core::{Color, Layer, Result, par};

/// Shadow style names, in the order the op lists them.
pub const STYLES: [&str; 4] = ["drop", "contact", "long", "lifted"];

/// The kind of shadow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// Offset and blurred.
    Drop,
    /// Tight and dark where the object meets the surface, fading outward.
    Contact,
    /// The silhouette extruded along a direction, fading with distance.
    Long,
    /// A flat print whose corners curl up off the surface.
    Lifted,
}

impl Style {
    /// Looks a style up by name.
    pub fn from_name(s: &str) -> Option<Style> {
        Some(match s {
            "drop" => Style::Drop,
            "contact" => Style::Contact,
            "long" => Style::Long,
            "lifted" => Style::Lifted,
            _ => return None,
        })
    }
}

/// A resolved shadow, in pixels.
#[derive(Clone, Copy, Debug)]
pub struct Shadow {
    /// Style.
    pub style: Style,
    /// Direction the shadow falls, radians clockwise from +x.
    pub angle: f32,
    /// Offset (for long shadows, the length), pixels.
    pub distance: f32,
    /// Softness (Gaussian deviation), pixels.
    pub blur: f32,
    /// Darkness 0..1.
    pub opacity: f32,
}

#[inline]
fn corner_near(px: f32, py: f32, cx: f32, cy: f32, r: f32, r2: f32) -> f32 {
    let dx = px - cx;
    let dy = py - cy;
    let d2 = dx * dx + dy * dy;
    if d2 >= r2 { 0.0 } else { smoothstep(r, 0.0, d2.sqrt()) }
}

/// Inline corner lift weights `(bottom corners, top corners)` at `(px, py)`.
#[inline]
fn lift_at(x0: f32, y0: f32, x1: f32, y1: f32, r: f32, r2: f32, px: f32, py: f32) -> (f32, f32) {
    let bot = corner_near(px, py, x0, y1, r, r2).max(corner_near(px, py, x1, y1, r, r2));
    let top = 0.45 * corner_near(px, py, x0, y0, r, r2).max(corner_near(px, py, x1, y0, r, r2));
    (bot, top)
}

impl Shadow {
    /// The style's defaults for an object whose shorter side is `size` pixels.
    pub fn defaults(style: Style, size: f32) -> Shadow {
        let (angle, d, b, o) = match style {
            Style::Drop => (1.2, 0.03, 0.035, 0.5),
            Style::Contact => (1.3, 0.016, 0.04, 0.85),
            Style::Long => (std::f32::consts::FRAC_PI_4, 0.6, 0.002, 0.3),
            Style::Lifted => (1.3, 0.025, 0.035, 0.6),
        };
        Shadow { style, angle, distance: d * size, blur: b * size + 0.5, opacity: o }
    }

    /// Reads the shared shadow parameters (`shadow_angle`, `distance`, `blur`, `opacity`),
    /// falling back to the style's defaults.
    pub fn from_params(style: Style, p: &Params, size: f32) -> Shadow {
        let mut s = Shadow::defaults(style, size);
        if p.is_set("shadow_angle") {
            s.angle = p.angle("shadow_angle") as f32;
        }
        if p.is_set("distance") {
            s.distance = p.len("distance") as f32;
        }
        if p.is_set("blur") {
            s.blur = p.len("blur") as f32;
        }
        if p.is_set("opacity") {
            s.opacity = p.f("opacity") as f32;
        }
        s
    }

    /// The offset as `(dx, dy)` pixels.
    pub fn offset(&self) -> (f32, f32) {
        (self.distance * self.angle.cos(), self.distance * self.angle.sin())
    }

    /// Room the shadow needs beyond the object on each side: left, top, right, bottom.
    pub fn margins(&self) -> [f32; 4] {
        let (dx, dy) = self.offset();
        let (k, sig) = match self.style {
            Style::Drop => (1.0, self.blur),
            Style::Contact => (1.0, self.blur * 1.4),
            Style::Long => (1.0, self.blur),
            Style::Lifted => (2.0, self.blur * 1.6),
        };
        // A lifted shadow is also cast from a slightly bigger outline.
        let grow = if self.style == Style::Lifted { 0.5 * self.distance } else { 0.0 };
        let r = 3.0 * sig + 2.0 + grow;
        [r + (-dx * k).max(0.0), r + (-dy * k).max(0.0), r + (dx * k).max(0.0), r + (dy * k).max(0.0)]
    }

    /// The shadow's coverage for an object with coverage `alpha` (`w x h`) whose
    /// content bounds are `b`.
    pub fn mask(&self, alpha: &[f32], w: usize, h: usize, b: Bounds) -> Vec<f32> {
        let (dx, dy) = self.offset();
        let (sig, op) = (self.blur, self.opacity);
        match self.style {
            Style::Drop | Style::Long => cast(alpha, w, h, dx, dy, sig, op),
            Style::Contact => {
                let mut m0 = alpha.to_vec();
                let mut m1 = alpha.to_vec();
                let mut m2 = alpha.to_vec();
                blur_mask(&mut m0, w, h, 0.1 * sig + 0.6);
                blur_mask(&mut m1, w, h, 0.45 * sig);
                blur_mask(&mut m2, w, h, 1.3 * sig);
                let mut out = vec![0.0f32; w * h];
                par::rows_mut(&mut out, w, |y, row| {
                    let py = y as f32 + 0.5;
                    for (x, o) in row.iter_mut().enumerate() {
                        let px = x as f32 + 0.5;
                        let a0 = (sample_mask(&m0, w, h, px - 0.3 * dx, py - 0.3 * dy) * op).clamp(0.0, 1.0);
                        let a1 = (sample_mask(&m1, w, h, px - 0.6 * dx, py - 0.6 * dy) * (0.55 * op)).clamp(0.0, 1.0);
                        let a2 = (sample_mask(&m2, w, h, px - dx, py - dy) * (0.28 * op)).clamp(0.0, 1.0);
                        *o = 1.0 - (1.0 - a0) * (1.0 - a1) * (1.0 - a2);
                    }
                });
                out
            }
            Style::Lifted => {
                let mut tight = alpha.to_vec();
                blur_mask(&mut tight, w, h, 0.25 * sig + 0.4);
                let (cx, cy) = (0.5 * (b.x0 + b.x1) as f32, 0.5 * (b.y0 + b.y1) as f32);
                let k = 1.0 + 0.9 * self.distance / b.min_side().max(1.0);
                let mut lifted = scaled_shifted(alpha, w, h, cx, cy, k, 2.0 * dx, 2.0 * dy);
                blur_mask(&mut lifted, w, h, 1.6 * sig);
                let r = 0.55 * b.min_side();
                let r2 = r * r;
                let (lx0, ly0, lx1, ly1) =
                    (b.x0 as f32 + 2.0 * dx, b.y0 as f32 + 2.0 * dy, b.x1 as f32 + 2.0 * dx, b.y1 as f32 + 2.0 * dy);
                let mut out = vec![0.0f32; w * h];
                par::rows_mut(&mut out, w, |y, row| {
                    let py = y as f32 + 0.5;
                    let lrow = &lifted[y * w..(y + 1) * w];
                    for (x, o) in row.iter_mut().enumerate() {
                        let px = x as f32 + 0.5;
                        let t = (sample_mask(&tight, w, h, px - 0.2 * dx, py - 0.2 * dy) * (0.8 * op)).clamp(0.0, 1.0);
                        let (bot, top) = lift_at(lx0, ly0, lx1, ly1, r, r2, px, py);
                        let w_lift = bot.max(top);
                        if w_lift > 0.0 {
                            let l = (lrow[x] * (0.85 * op)).clamp(0.0, 1.0);
                            let ls = 1.0 - (1.0 - l) * (1.0 - t);
                            *o = t + (ls - t) * w_lift;
                        } else {
                            *o = t;
                        }
                    }
                });
                out
            }
        }
    }

    /// Directly composites this shadow underneath `layer` using an already-extracted `alpha`
    /// buffer (consumed in place to minimize allocations). `shade_corners` applies the subtle
    /// corner-curl shading on `layer` itself for [`Style::Lifted`].
    pub fn apply_with_alpha(
        &self,
        layer: &mut Layer,
        mut alpha: Vec<f32>,
        b: Bounds,
        color: Color,
        shade_corners: bool,
    ) {
        let (w, h) = (layer.width, layer.height);
        let (dx, dy) = self.offset();
        let (sig, op) = (self.blur, self.opacity);
        let sc = rgb(color);
        let ca = color.a;
        match self.style {
            Style::Drop | Style::Long => {
                blur_mask(&mut alpha, w, h, sig);
                put_under_shifted(layer, &alpha, dx, dy, op, color);
            }
            Style::Contact => {
                let mut m1 = alpha.clone();
                let mut m2 = alpha.clone();
                blur_mask(&mut alpha, w, h, 0.1 * sig + 0.6);
                blur_mask(&mut m1, w, h, 0.45 * sig);
                blur_mask(&mut m2, w, h, 1.3 * sig);
                par::rows_mut(&mut layer.data, w * 4, |y, row| {
                    let py = y as f32 + 0.5;
                    for x in 0..w {
                        let px_buf = &mut row[x * 4..x * 4 + 4];
                        let k = 1.0 - px_buf[3];
                        if k <= 0.0 {
                            continue;
                        }
                        let px = x as f32 + 0.5;
                        let a0 = (sample_mask(&alpha, w, h, px - 0.3 * dx, py - 0.3 * dy) * op).clamp(0.0, 1.0);
                        let a1 = (sample_mask(&m1, w, h, px - 0.6 * dx, py - 0.6 * dy) * (0.55 * op)).clamp(0.0, 1.0);
                        let a2 = (sample_mask(&m2, w, h, px - dx, py - dy) * (0.28 * op)).clamp(0.0, 1.0);
                        let m = (1.0 - (1.0 - a0) * (1.0 - a1) * (1.0 - a2)) * ca;
                        if m > 0.0 {
                            let mk = m * k;
                            px_buf[0] += sc[0] * mk;
                            px_buf[1] += sc[1] * mk;
                            px_buf[2] += sc[2] * mk;
                            px_buf[3] += mk;
                        }
                    }
                });
            }
            Style::Lifted => {
                let (cx, cy) = (0.5 * (b.x0 + b.x1) as f32, 0.5 * (b.y0 + b.y1) as f32);
                let scale = 1.0 + 0.9 * self.distance / b.min_side().max(1.0);
                let mut lifted = scaled_shifted(&alpha, w, h, cx, cy, scale, 2.0 * dx, 2.0 * dy);
                blur_mask(&mut alpha, w, h, 0.25 * sig + 0.4);
                blur_mask(&mut lifted, w, h, 1.6 * sig);
                let r = 0.55 * b.min_side();
                let r2 = r * r;
                let (bx0, by0, bx1, by1) = (b.x0 as f32, b.y0 as f32, b.x1 as f32, b.y1 as f32);
                let (lx0, ly0, lx1, ly1) = (bx0 + 2.0 * dx, by0 + 2.0 * dy, bx1 + 2.0 * dx, by1 + 2.0 * dy);
                par::rows_mut(&mut layer.data, w * 4, |y, row| {
                    let py = y as f32 + 0.5;
                    let lrow = &lifted[y * w..(y + 1) * w];
                    for x in 0..w {
                        let px = x as f32 + 0.5;
                        let px_buf = &mut row[x * 4..x * 4 + 4];
                        if shade_corners && px_buf[3] > 0.0 {
                            let (bot, top) = lift_at(bx0, by0, bx1, by1, r, r2, px, py);
                            if bot > 0.0 || top > 0.0 {
                                let ck = 1.0 + 0.05 * top - 0.07 * bot;
                                px_buf[0] *= ck;
                                px_buf[1] *= ck;
                                px_buf[2] *= ck;
                            }
                        }
                        let k = 1.0 - px_buf[3];
                        if k <= 0.0 {
                            continue;
                        }
                        let t = (sample_mask(&alpha, w, h, px - 0.2 * dx, py - 0.2 * dy) * (0.8 * op)).clamp(0.0, 1.0);
                        let (bot, top) = lift_at(lx0, ly0, lx1, ly1, r, r2, px, py);
                        let w_lift = bot.max(top);
                        let sh = if w_lift > 0.0 {
                            let l = (lrow[x] * (0.85 * op)).clamp(0.0, 1.0);
                            let ls = 1.0 - (1.0 - l) * (1.0 - t);
                            t + (ls - t) * w_lift
                        } else {
                            t
                        };
                        let m = sh * ca;
                        if m > 0.0 {
                            let mk = m * k;
                            px_buf[0] += sc[0] * mk;
                            px_buf[1] += sc[1] * mk;
                            px_buf[2] += sc[2] * mk;
                            px_buf[3] += mk;
                        }
                    }
                });
            }
        }
    }
}

/// Scales `m` by `k` about `(cx, cy)` and shifts by `(dx, dy)` in a single pass.
fn scaled_shifted(m: &[f32], w: usize, h: usize, cx: f32, cy: f32, k: f32, dx: f32, dy: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    let inv_k = 1.0 / k;
    par::rows_mut(&mut out, w, |y, row| {
        let sy = cy + (y as f32 + 0.5 - dy - cy) * inv_k;
        if sy <= -0.5 || sy >= h as f32 + 0.5 {
            return;
        }
        for (x, o) in row.iter_mut().enumerate() {
            *o = sample_mask(m, w, h, cx + (x as f32 + 0.5 - dx - cx) * inv_k, sy);
        }
    });
    out
}

/// How much each pixel is near a lifted corner of `b` (offset by `(dx, dy)` so the
/// weights line up with the shadow): `(bottom corners, top corners)`, each 0..1.
pub fn lift_weights(b: Bounds, w: usize, h: usize, dx: f32, dy: f32) -> Vec<(f32, f32)> {
    let r = 0.55 * b.min_side();
    let r2 = r * r;
    let (x0, y0, x1, y1) = (b.x0 as f32 + dx, b.y0 as f32 + dy, b.x1 as f32 + dx, b.y1 as f32 + dy);
    let mut out = vec![(0.0f32, 0.0f32); w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let py = y as f32 + 0.5;
        for (x, o) in row.iter_mut().enumerate() {
            *o = lift_at(x0, y0, x1, y1, r, r2, x as f32 + 0.5, py);
        }
    });
    out
}

/// Draws `layer`'s shadow underneath it, growing the layer when the shadow needs room.
pub fn apply(layer: &mut Layer, s: &Shadow, color: Color) -> Result<()> {
    let (Some(b0), have_opt) = alpha_bounds_dual(layer, 0.02) else { return Ok(()) };
    let have = have_opt.unwrap_or(b0);
    let need = s.margins();
    // Margins are measured from the visible content.
    let extra = [b0.x0 - have.x0, b0.y0 - have.y0, have.x1 - b0.x1, have.y1 - b0.y1];
    let need: [f32; 4] = std::array::from_fn(|i| (need[i] - extra[i] as f32).max(0.0));
    let (al, at) = ensure_margin_with_bounds("shadow", layer, have, need)?;
    let b = Bounds { x0: b0.x0 + al, y0: b0.y0 + at, x1: b0.x1 + al, y1: b0.y1 + at };
    if s.style == Style::Long {
        // Extrude the silhouette alone (white, so its alpha is the coverage), soften it
        // by `blur`, then put it under the picture.
        let mut ext = layer.clone();
        let args = vec![
            ("shadow_angle".to_string(), Value::Float(s.angle as f64)),
            px_arg("length", s.distance),
            ("color".to_string(), Value::Color(Color::WHITE)),
            ("fade".to_string(), Value::Float(0.85)),
            ("effect_only".to_string(), Value::Bool(true)),
        ];
        effects("long_shadow", &mut ext, args)?;
        let (w, h) = (layer.width, layer.height);
        let mut m = alpha_of(&ext);
        drop(ext);
        blur_mask(&mut m, w, h, s.blur);
        put_under(layer, &m, color.with_alpha(color.a * s.opacity.clamp(0.0, 1.0)));
        return Ok(());
    }
    let alpha = alpha_of(layer);
    s.apply_with_alpha(layer, alpha, b, color, true);
    Ok(())
}

/// A length argument given in pixels.
fn px_arg(name: &str, v: f32) -> (String, Value) {
    (name.to_string(), Value::Str(format!("{v}px")))
}

/// Runs one of the effects family's layer styles on `layer`.
fn effects(op: &str, layer: &mut Layer, args: Vec<(String, Value)>) -> Result<()> {
    let mut reg = Registry::new();
    doodla_effects::styles::register(&mut reg);
    let env = Env { density: layer.density, ..Env::default() };
    reg.call(op, Target::Layer(layer), args, env).map(|_| ())
}

/// Shadows of every style.
pub const SHADOW: OpSpec = OpSpec {
    name: "shadow",
    family: "imagekit",
    kind: OpKind::Filter,
    doc: "Puts a shadow under the picture: drop, contact (tight and dark where it meets the surface), long \
          (flat-design extrusion) or lifted (a print whose corners curl up off a desk). The layer grows if the \
          shadow needs room. To lay a photo on a desk, tilted with a lifted shadow, in one call, use \
          `p.place_photo(photo)`.",
    params: &[
        ParamSpec::choice("style", &STYLES, "drop").doc("drop, contact, long or lifted."),
        ParamSpec::angle("shadow_angle", 0.0)
            .optional()
            .doc("Direction the shadow falls, clockwise from +x with y down. Default '70deg' (down, a little right); '45deg' for long."),
        ParamSpec::length("distance", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .sweep(0.0, 80.0)
            .doc("Offset in document units (for long: the length). Default scales with the picture."),
        ParamSpec::length("blur", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .sweep(0.0, 60.0)
            .doc("Softness in document units. Default scales with the picture."),
        ParamSpec::float("opacity", 0.0)
            .optional()
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Darkness 0..1. Default depends on the style."),
        ParamSpec::color("color", "black").doc("Shadow color."),
    ],
    run: shadow_op,
};

fn shadow_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let layer = ctx.layer()?;
    let (Some(b), _) = alpha_bounds_dual(layer, 0.02) else { return Ok(Value::None) };
    let style = Style::from_name(p.s("style")).unwrap_or(Style::Drop);
    let s = Shadow::from_params(style, p, b.min_side());
    apply(layer, &s, p.color("color"))?;
    Ok(Value::None)
}
