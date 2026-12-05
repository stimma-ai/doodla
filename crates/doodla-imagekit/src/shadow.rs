//! Shadows under a picture: drop, contact, long and lifted-corner.

use crate::util::{Bounds, alpha_bounds, alpha_of, cast, ensure_margin, put_under, screen_into, smoothstep};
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

    /// Reads the shared shadow parameters (`angle`, `distance`, `blur`, `opacity`),
    /// falling back to the style's defaults.
    pub fn from_params(style: Style, p: &Params, size: f32) -> Shadow {
        let mut s = Shadow::defaults(style, size);
        if p.is_set("angle") {
            s.angle = p.angle("angle") as f32;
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
            Style::Drop => cast(alpha, w, h, dx, dy, sig, op),
            Style::Contact => {
                let mut m = cast(alpha, w, h, 0.3 * dx, 0.3 * dy, 0.1 * sig + 0.6, op);
                screen_into(&mut m, &cast(alpha, w, h, 0.6 * dx, 0.6 * dy, 0.45 * sig, 0.55 * op));
                screen_into(&mut m, &cast(alpha, w, h, dx, dy, 1.3 * sig, 0.28 * op));
                m
            }
            // Drawn by the effects family's `long_shadow` in `apply`; as a mask, the
            // silhouette cast like a drop shadow.
            Style::Long => cast(alpha, w, h, dx, dy, sig, op),
            Style::Lifted => {
                // Flat along the middle of each edge; at the corners the print curls up,
                // so its shadow there is cast from higher: farther out, wider and softer.
                let tight = cast(alpha, w, h, 0.2 * dx, 0.2 * dy, 0.25 * sig + 0.4, 0.8 * op);
                let (cx, cy) = (0.5 * (b.x0 + b.x1) as f32, 0.5 * (b.y0 + b.y1) as f32);
                let grown = scaled_about(alpha, w, h, cx, cy, 1.0 + 0.9 * self.distance / b.min_side().max(1.0));
                let mut lifted = cast(&grown, w, h, 2.0 * dx, 2.0 * dy, 1.6 * sig, 0.85 * op);
                screen_into(&mut lifted, &tight);
                let lift = lift_weights(b, w, h, 2.0 * dx, 2.0 * dy);
                tight.iter().zip(&lifted).zip(&lift).map(|((&t, &l), &(bot, top))| t + (l - t) * bot.max(top)).collect()
            }
        }
    }
}

/// The mask scaled by `k` about `(cx, cy)` (pixels), bilinear.
fn scaled_about(m: &[f32], w: usize, h: usize, cx: f32, cy: f32, k: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let sy = cy + (y as f32 + 0.5 - cy) / k;
        for (x, o) in row.iter_mut().enumerate() {
            *o = crate::util::sample_mask(m, w, h, cx + (x as f32 + 0.5 - cx) / k, sy);
        }
    });
    out
}

/// How much each pixel is near a lifted corner of `b` (offset by `(dx, dy)` so the
/// weights line up with the shadow): `(bottom corners, top corners)`, each 0..1.
pub fn lift_weights(b: Bounds, w: usize, h: usize, dx: f32, dy: f32) -> Vec<(f32, f32)> {
    let r = 0.55 * b.min_side();
    let (x0, y0, x1, y1) = (b.x0 as f32 + dx, b.y0 as f32 + dy, b.x1 as f32 + dx, b.y1 as f32 + dy);
    let mut out = vec![(0.0f32, 0.0f32); w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let py = y as f32 + 0.5;
        for (x, o) in row.iter_mut().enumerate() {
            let px = x as f32 + 0.5;
            let near = |cx: f32, cy: f32| smoothstep(r, 0.0, (px - cx).hypot(py - cy));
            let bot = near(x0, y1).max(near(x1, y1));
            let top = 0.45 * near(x0, y0).max(near(x1, y0));
            *o = (bot, top);
        }
    });
    out
}

/// Draws `layer`'s shadow underneath it, growing the layer when the shadow needs room.
/// Drop and long shadows are the effects family's `drop_shadow` and `long_shadow`;
/// this adds sizes that follow the picture and the room the shadow needs.
pub fn apply(layer: &mut Layer, s: &Shadow, color: Color) -> Result<()> {
    let Some(b0) = alpha_bounds(layer, 0.02) else { return Ok(()) };
    let have = alpha_bounds(layer, 0.0).unwrap_or(b0);
    let need = s.margins();
    // Margins are measured from the visible content.
    let extra = [b0.x0 - have.x0, b0.y0 - have.y0, have.x1 - b0.x1, have.y1 - b0.y1];
    let need: [f32; 4] = std::array::from_fn(|i| (need[i] - extra[i] as f32).max(0.0));
    let (al, at) = ensure_margin(layer, need);
    let b = Bounds { x0: b0.x0 + al, y0: b0.y0 + at, x1: b0.x1 + al, y1: b0.y1 + at };
    let (w, h) = (layer.width, layer.height);
    let alpha = alpha_of(layer);
    match s.style {
        Style::Drop => {
            let (dx, dy) = s.offset();
            let args = vec![
                px_arg("dx", dx),
                px_arg("dy", dy),
                px_arg("blur", s.blur),
                ("opacity".to_string(), Value::Float(s.opacity.clamp(0.0, 1.0) as f64)),
                ("color".to_string(), Value::Color(color)),
            ];
            return effects("drop_shadow", layer, args);
        }
        Style::Long => {
            let args = vec![
                ("angle".to_string(), Value::Float(s.angle as f64)),
                px_arg("length", s.distance),
                ("color".to_string(), Value::Color(color.with_alpha(color.a * s.opacity.clamp(0.0, 1.0)))),
                ("fade".to_string(), Value::Float(0.85)),
            ];
            return effects("long_shadow", layer, args);
        }
        _ => {}
    }
    let m = s.mask(&alpha, w, h, b);
    if s.style == Style::Lifted {
        // Curled corners catch the light at the top and fall into shade at the bottom.
        let lift = lift_weights(b, w, h, 0.0, 0.0);
        par::rows_mut(&mut layer.data, w * 4, |y, row| {
            for x in 0..w {
                let (bot, top) = lift[y * w + x];
                let k = 1.0 + 0.05 * top - 0.07 * bot;
                for c in &mut row[x * 4..x * 4 + 3] {
                    *c *= k;
                }
            }
        });
    }
    put_under(layer, &m, color);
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
          shadow needs room.",
    params: &[
        ParamSpec::choice("style", &STYLES, "drop").doc("drop, contact, long or lifted."),
        ParamSpec::angle("angle", 0.0)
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
    let Some(b) = alpha_bounds(layer, 0.02) else { return Ok(Value::None) };
    let style = Style::from_name(p.s("style")).unwrap_or(Style::Drop);
    let s = Shadow::from_params(style, p, b.min_side());
    apply(layer, &s, p.color("color"))?;
    Ok(Value::None)
}
