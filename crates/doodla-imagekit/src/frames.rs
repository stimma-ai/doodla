//! Frames around a picture: instant film, white-border print, film strip, slide mount,
//! postage stamp and a mat with a molding.

use crate::util::{Bounds, LIGHT, alpha_bounds, cover, fbm, over, premul, rgb, rounded_rect_sd, smoothstep};
use doodla_core::noise::{Noise, octaves_for};
use doodla_core::op::{Env, OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Target, Value};
use doodla_core::{Color, Layer, Result, par, rng};

/// Frame style names.
pub const STYLES: [&str; 6] = ["instant", "print", "film", "slide", "stamp", "mat"];

/// The frame op.
pub const FRAME: OpSpec = OpSpec {
    name: "frame",
    family: "imagekit",
    kind: OpKind::Filter,
    doc: "Frames the picture: instant (instant-film border, wide at the bottom), print (white-border photo \
          print, slightly aged), film (35mm strip with sprocket holes), slide (35mm slide mount), stamp (postage \
          stamp perforations) or mat (a mat board and molding with an inner shadow). The layer grows to the \
          framed size. caption= writes on the bottom border by hand, in pen. Example: \
          `photo.frame(style='instant', caption=\"summer '24\")`.",
    params: &[
        ParamSpec::choice("style", &STYLES, "instant").doc("instant, print, film, slide, stamp or mat."),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .sweep(4.0, 80.0)
            .doc("Main border width in document units (film: the strip above the picture; mat: the mat board). Default scales with the picture."),
        ParamSpec::color("color", "white")
            .optional()
            .doc("Main frame color: border, film base, mount or molding. Default depends on the style."),
        ParamSpec::float("age", 0.0)
            .optional()
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Yellowing, foxing and fading, 0..1. Default 0.35 for print, 0 otherwise."),
        ParamSpec::str("caption", "").doc("Words handwritten in pen on the bottom border (instant film has the most room)."),
        ParamSpec::color("caption_color", "#2b3d8f").doc("Ink color of the caption: ballpoint blue by default."),
        ParamSpec::new("caption_font", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::Str("script"))
            .doc("Font of the caption: a script face by default; any family name or Font works."),
        ParamSpec::seed("seed"),
    ],
    run: frame_op,
};

/// Everything a style renderer needs.
struct Ctx {
    /// Picture window in output pixels: x0, y0, x1, y1.
    win: [usize; 4],
    /// Source crop top-left in `src` layer pixels.
    src_off: (usize, usize),
    /// Reference size: the picture's shorter side in pixels.
    u: f32,
    color: Option<Color>,
    age: f32,
    seed: u64,
    size: Option<f32>,
}

impl Ctx {
    fn winf(&self) -> [f32; 4] {
        [self.win[0] as f32, self.win[1] as f32, self.win[2] as f32, self.win[3] as f32]
    }
    fn col(&self, default: &str) -> [f32; 3] {
        rgb(self.color.unwrap_or_else(|| Color::parse(default).unwrap_or(Color::WHITE)))
    }
}

fn frame_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let layer = ctx.layer()?;
    let b = alpha_bounds(layer, 0.02).unwrap_or(Bounds::of(layer));
    let style = p.s("style").to_string();
    let (pw, ph) = (b.w() as f32, b.h() as f32);
    let u = pw.min(ph);
    let size = p.is_set("size").then(|| p.len("size") as f32);
    let age = if p.is_set("age") {
        p.f("age") as f32
    } else if style == "print" {
        0.35
    } else {
        0.0
    };
    let color = p.is_set("color").then(|| p.color("color"));
    let seed = p.seed("seed");
    // Borders: left, top, right, bottom.
    let bd: [f32; 4] = match style.as_str() {
        "instant" => {
            let s = size.unwrap_or(0.06 * pw);
            [s, 1.15 * s, s, 4.2 * s]
        }
        "print" => [size.unwrap_or(0.055 * u); 4],
        "film" => {
            let s = size.unwrap_or(0.23 * ph);
            [0.55 * s, s, 0.55 * s, s]
        }
        "slide" => {
            // Round the square mount once, then split each axis's margin, so the mount
            // stays square at every density.
            let side = (pw.max(ph) + 2.0 * size.unwrap_or(0.24 * pw.max(ph))).round();
            let (l, t) = (((side - pw) / 2.0).round(), ((side - ph) / 2.0).round());
            [l, t, side - pw - l, side - ph - t]
        }
        "stamp" => [size.unwrap_or(0.085 * u); 4],
        _ => {
            let m = size.unwrap_or(0.14 * u);
            let mold = 0.45 * m;
            [mold + m, mold + m, mold + m, mold + 1.15 * m]
        }
    };
    let bd: [usize; 4] = bd.map(|v| v.clamp(1.0, 1.0e12).round() as usize);
    let (ow, oh) =
        (b.w().saturating_add(bd[0]).saturating_add(bd[2]), b.h().saturating_add(bd[1]).saturating_add(bd[3]));
    crate::util::check_raster("frame", "framed layer", ow, oh)?;
    let d = layer.density;
    let mut out = Layer::new(ow, oh, d);
    out.origin = (layer.origin.0 + (b.x0 as f64 - bd[0] as f64) / d, layer.origin.1 + (b.y0 as f64 - bd[1] as f64) / d);
    let win = [bd[0], bd[1], bd[0] + b.w(), bd[1] + b.h()];
    let c = Ctx { win, src_off: (b.x0, b.y0), u, color, age, seed, size };
    match style.as_str() {
        "instant" => instant(&mut out, layer, &c),
        "print" => print(&mut out, layer, &c),
        "film" => film(&mut out, layer, &c),
        "slide" => slide(&mut out, layer, &c),
        "stamp" => stamp(&mut out, layer, &c),
        _ => mat(&mut out, layer, &c),
    }
    let caption = p.s("caption").trim().to_string();
    if !caption.is_empty() {
        let band = [bd[0] as f32, (bd[1] + b.h()) as f32, (bd[0] + b.w()) as f32, oh as f32];
        let env = Env { density: d, inch, seed, ..Env::default() };
        write_caption(&mut out, band, &caption, p.color("caption_color"), p.get("caption_font").clone(), env)?;
    }
    *layer = out;
    Ok(Value::None)
}

/// Handwrites `text` centered in `band` (x0, y0, x1, y1 in `out` pixels): the letters
/// filled in slightly translucent ink, then traced with a fine pen so their edges pick
/// up the pen's ink pooling, written a little uphill like a quick note.
fn write_caption(out: &mut Layer, band: [f32; 4], text: &str, ink: Color, font: Value, env: Env) -> Result<()> {
    let mut reg = Registry::new();
    doodla_text::register(&mut reg);
    doodla_strokes::register(&mut reg);
    let d = out.density;
    let (ox, oy) = out.origin;
    let (bw, bh) = ((band[2] - band[0]) as f64 / d, (band[3] - band[1]) as f64 / d);
    if bw <= 0.0 || bh <= 0.0 {
        return Ok(());
    }
    let cx = ox + 0.5 * (band[0] + band[2]) as f64 / d;
    let cy = oy + (band[1] as f64 + 0.47 * (band[3] - band[1]) as f64) / d;
    let font = if matches!(font, Value::None) { Value::Str("script".into()) } else { font };
    let shape = |size: f64| -> Vec<(String, Value)> {
        vec![
            ("text".into(), Value::Str(text.into())),
            ("x".into(), Value::Str(format!("{}px", cx * d))),
            ("y".into(), Value::Str(format!("{}px", cy * d))),
            ("font".into(), font.clone()),
            ("font_size".into(), Value::Str(format!("{}px", size * d))),
            ("align".into(), Value::Str("center".into())),
            ("valign".into(), Value::Str("center".into())),
        ]
    };
    // As big as the band allows, shrunk to fit its width.
    let mut size = 0.5 * bh;
    let measured = reg.call("text_paths", Target::None, shape(size), env)?;
    let width = dict_get(&measured, "bounds").and_then(|b| list_f64(b, 2)).unwrap_or(0.0);
    if width > 0.86 * bw {
        size *= 0.86 * bw / width;
    }
    let mut r = rng::rng(env.seed, 0xca_97);
    let ang = (-0.045 - 0.03 * r.f64()) as f32;
    let (c, s) = (ang.cos() as f64, ang.sin() as f64);
    let t = [c, s, -s, c, cx - c * cx + s * cy, cy - s * cx - c * cy];
    let mut args = shape(size);
    args.push(("fill".into(), Value::Color(ink.with_alpha(ink.a * 0.82))));
    args.push(("transform".into(), Value::List(t.iter().map(|&v| Value::Float(v)).collect())));
    reg.call("text", Target::Layer(out), args, env)?;
    let mut paths = reg.call("text_paths", Target::None, shape(size), env)?;
    transform_contours(&mut paths, t);
    let pen = vec![
        ("points".into(), paths),
        ("nib".into(), Value::Str("fine".into())),
        ("tip_width".into(), Value::Str(format!("{}px", 0.02 * size * d))),
        ("color".into(), Value::Color(ink)),
        ("load".into(), Value::Float(0.8)),
        ("seed".into(), Value::Int(env.seed as i64)),
    ];
    reg.call("pen", Target::Layer(out), pen, env)?;
    Ok(())
}

fn dict_get<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    match v {
        Value::Dict(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn list_f64(v: &Value, i: usize) -> Option<f64> {
    match v {
        Value::List(items) => items.get(i).and_then(|x| x.as_f64()),
        _ => None,
    }
}

/// Applies the affine `t` (`x' = a x + c y + e`, `y' = b x + d y + f`) to every contour
/// in a `text_paths` result.
fn transform_contours(paths: &mut Value, t: [f64; 6]) {
    let Value::Dict(items) = paths else { return };
    for (k, v) in items.iter_mut() {
        if k != "glyphs" {
            continue;
        }
        let Value::List(glyphs) = v else { continue };
        for g in glyphs {
            let Value::Dict(gi) = g else { continue };
            for (gk, gv) in gi.iter_mut() {
                if gk != "contours" {
                    continue;
                }
                let Value::List(cs) = gv else { continue };
                for c in cs {
                    if let Value::Array(a) = c {
                        for q in a.data.chunks_exact_mut(2) {
                            let (x, y) = (q[0] as f64, q[1] as f64);
                            q[0] = (t[0] * x + t[2] * y + t[4]) as f32;
                            q[1] = (t[1] * x + t[3] * y + t[5]) as f32;
                        }
                    }
                }
            }
        }
    }
}

/// Old prints fade: blacks lift, color drains, and everything warms.
#[inline]
fn fade_pixel(px: [f32; 4], age: f32) -> [f32; 4] {
    let a = px[3];
    if a <= 0.0 || age <= 0.0 {
        return px;
    }
    let inv = 1.0 / a;
    let c = [px[0] * inv, px[1] * inv, px[2] * inv];
    let l = 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
    let warm = [1.0, 0.9, 0.74];
    let mut out = [0.0; 4];
    let desat = 0.35 * age;
    let flat = 1.0 - 0.18 * age;
    let tint = 0.16 * age;
    let keep = 1.0 - tint;
    for k in 0..3 {
        let mut v = c[k] + (l - c[k]) * desat;
        v = 0.5 + (v - 0.5) * flat;
        v = v * keep + warm[k] * tint;
        out[k] = v * a;
    }
    out[3] = a;
    out
}

/// Paper texture: fine grain and a soft mottle, about `1 +- amp`.
struct Grain {
    fine: Noise,
    mottle: Noise,
    inv_cf: f64,
    inv_cm: f64,
    of: f32,
    om: f32,
}

impl Grain {
    fn new(seed: u64, u: f32) -> Self {
        let cf = (0.0035 * u).max(0.6) as f64;
        let cm = (0.05 * u).max(2.0) as f64;
        Self {
            fine: Noise::new(rng::hash1(seed, 11)),
            mottle: Noise::new(rng::hash1(seed, 12)),
            inv_cf: 1.0 / cf,
            inv_cm: 1.0 / cm,
            of: octaves_for(cf, 2.0),
            om: octaves_for(cm, 3.0),
        }
    }
    #[inline]
    fn at(&self, x: f32, y: f32, amp: f32) -> f32 {
        let f = fbm(&self.fine, x as f64 * self.inv_cf, y as f64 * self.inv_cf, self.of);
        let m = fbm(&self.mottle, x as f64 * self.inv_cm, y as f64 * self.inv_cm, self.om);
        1.0 + amp * (0.6 * f + 0.4 * m)
    }
}

/// Aged paper: yellower toward the edges and in blotches, with foxing spots.
struct Aging {
    age: f32,
    age_sqrt: f32,
    blotch: Noise,
    inv_cb: f64,
    ob: f32,
    u: f32,
    w: f32,
    h: f32,
    seed: u64,
}

impl Aging {
    fn new(age: f32, seed: u64, u: f32, w: f32, h: f32) -> Self {
        let cb = (0.12 * u).max(1.0) as f64;
        Self {
            age,
            age_sqrt: age.max(0.0).sqrt(),
            blotch: Noise::new(rng::hash1(seed, 21)),
            inv_cb: 1.0 / cb,
            ob: octaves_for(cb, 4.0),
            u,
            w,
            h,
            seed,
        }
    }

    #[inline]
    fn apply(&self, c: [f32; 3], x: f32, y: f32) -> [f32; 3] {
        if self.age <= 0.0 {
            return c;
        }
        let edge = x.min(y).min(self.w - x).min(self.h - y);
        let near = 1.0 - (edge / (0.25 * self.u)).clamp(0.0, 1.0);
        let bl = 0.5 + 0.5 * fbm(&self.blotch, x as f64 * self.inv_cb, y as f64 * self.inv_cb, self.ob);
        let t = (self.age * (0.25 + 0.45 * near * near + 0.3 * bl)).clamp(0.0, 1.0);
        let yellow = [0.88, 0.8, 0.6];
        let mut out = [0.0; 3];
        for k in 0..3 {
            out[k] = c[k] + (c[k] * yellow[k] - c[k]) * t;
        }
        // Foxing: sparse brown specks, one chance per grid cell.
        let cell = 0.06 * self.u;
        let (gi, gj) = ((x / cell).floor() as i64, (y / cell).floor() as i64);
        let mut spot = 0.0f32;
        let thr = 0.22 * self.age;
        for dj in -1..=1 {
            for di in -1..=1 {
                let hsh = rng::hash2(self.seed ^ 0xf0c5, gi + di, gj + dj);
                if rng::unit_f32(hsh) > thr {
                    continue;
                }
                let mut r = rng::rng(hsh, 1);
                let sx = (gi + di) as f32 * cell + r.f32() * cell;
                let sy = (gj + dj) as f32 * cell + r.f32() * cell;
                let rad = self.u * (0.003 + 0.01 * r.f32());
                let dx = x - sx;
                let dy = y - sy;
                let d2 = dx * dx + dy * dy;
                if d2 < rad * rad {
                    spot = spot.max(smoothstep(rad, 0.3 * rad, d2.sqrt()) * (0.25 + 0.3 * r.f32()));
                }
            }
        }
        if spot > 0.0 {
            let fox = [0.62, 0.45, 0.28];
            let s = spot * self.age_sqrt;
            for k in 0..3 {
                out[k] += (fox[k] - out[k]) * s;
            }
        }
        out
    }
}

/// Fused single-pass renderer: skips frame texture/noise completely on opaque interior
/// picture pixels (typically 65-80% of the layer), reads directly from `src` without
/// copying, and applies aging fade, window cut, inner shadow, and optional highlight sheen.
fn render_frame(
    out: &mut Layer,
    src: &Layer,
    c: &Ctx,
    bg: impl Fn(f32, f32) -> [f32; 4] + Sync + Send,
    cut: impl Fn(f32, f32) -> f32 + Sync + Send,
    shade: impl Fn(f32, f32) -> f32 + Sync + Send,
    pic_gloss: impl Fn(f32, f32) -> f32 + Sync + Send,
) {
    let w = out.width;
    let sw = src.width;
    let win = c.win;
    let (ox, oy) = c.src_off;
    let age = c.age;
    let src_data = &src.data;
    // A translucent frame color makes the whole frame material translucent.
    let fa = c.color.map_or(1.0, |c| c.a.clamp(0.0, 1.0));
    let bg = move |x: f32, y: f32| {
        let v = bg(x, y);
        if fa < 1.0 { [v[0] * fa, v[1] * fa, v[2] * fa, v[3] * fa] } else { v }
    };

    par::rows_mut(&mut out.data, w * 4, |y, row| {
        let py = y as f32 + 0.5;
        let in_y = y >= win[1] && y < win[3];
        if !in_y {
            for x in 0..w {
                let col = bg(x as f32 + 0.5, py);
                row[x * 4..x * 4 + 4].copy_from_slice(&col);
            }
            return;
        }
        let sy = oy + (y - win[1]);
        let srow = &src_data[sy * sw * 4..(sy + 1) * sw * 4];
        for x in 0..win[0] {
            let col = bg(x as f32 + 0.5, py);
            row[x * 4..x * 4 + 4].copy_from_slice(&col);
        }
        for x in win[0]..win[2] {
            let px = x as f32 + 0.5;
            let k = cut(px, py);
            let sx = ox + (x - win[0]);
            let sp = &srow[sx * 4..sx * 4 + 4];
            if k <= 0.0 {
                let col = bg(px, py);
                row[x * 4..x * 4 + 4].copy_from_slice(&col);
                continue;
            }
            let s =
                if age > 0.0 { fade_pixel([sp[0], sp[1], sp[2], sp[3]], age) } else { [sp[0], sp[1], sp[2], sp[3]] };
            let sh = shade(px, py);
            let gl = pic_gloss(px, py);
            if k >= 1.0 && s[3] >= 1.0 {
                let mut r0 = s[0] * sh;
                let mut g0 = s[1] * sh;
                let mut b0 = s[2] * sh;
                if gl > 0.0 {
                    r0 += (1.0 - r0) * gl;
                    g0 += (1.0 - g0) * gl;
                    b0 += (1.0 - b0) * gl;
                }
                row[x * 4..x * 4 + 4].copy_from_slice(&[r0, g0, b0, 1.0]);
            } else {
                let mut dst = bg(px, py);
                let mut src_px = [s[0] * k * sh, s[1] * k * sh, s[2] * k * sh, s[3] * k];
                if gl > 0.0 && src_px[3] > 0.0 {
                    let a = src_px[3];
                    src_px[0] += (a - src_px[0]) * gl;
                    src_px[1] += (a - src_px[1]) * gl;
                    src_px[2] += (a - src_px[2]) * gl;
                }
                over(&mut dst, src_px);
                if sh < 1.0 && s[3] * k < 1.0 {
                    let kk = 1.0 - (1.0 - sh) * (1.0 - s[3] * k);
                    dst[0] *= kk;
                    dst[1] *= kk;
                    dst[2] *= kk;
                }
                row[x * 4..x * 4 + 4].copy_from_slice(&dst);
            }
        }
        for x in win[2]..w {
            let col = bg(x as f32 + 0.5, py);
            row[x * 4..x * 4 + 4].copy_from_slice(&col);
        }
    });
}

/// Distances from a point inside the window to its four edges: left, top, right, bottom.
#[inline]
fn win_dist(w: [f32; 4], x: f32, y: f32) -> [f32; 4] {
    [x - w[0], y - w[1], w[2] - x, w[3] - y]
}

/// Inner shadow strength from window edges, with per-side weights and a falloff width.
#[inline]
fn inner_shadow(w: [f32; 4], x: f32, y: f32, width: f32, k: [f32; 4]) -> f32 {
    let d = win_dist(w, x, y);
    let inv = 1.0 / width;
    let mut s = 0.0f32;
    for i in 0..4 {
        let di = d[i].max(0.0);
        if di < width * 5.0 {
            s = 1.0 - (1.0 - s) * (1.0 - k[i] * (-di * inv).exp());
        }
    }
    1.0 - s
}

fn instant(out: &mut Layer, src: &Layer, c: &Ctx) {
    let base = c.col("#f3f0e7");
    let g = Grain::new(c.seed, c.u);
    let (ow, oh) = (out.width as f32, out.height as f32);
    let ag = Aging::new(c.age, c.seed, c.u, ow, oh);
    let wf = c.winf();
    let width = 0.01 * c.u + 0.5;
    render_frame(
        out,
        src,
        c,
        |x, y| {
            let light = 1.0 + 0.025 * (0.5 - (x / ow * 0.4 + y / oh * 0.6));
            let mut col = ag.apply(base, x, y);
            let k = g.at(x, y, 0.014) * light;
            // A faint ridge where the frame lips over the picture.
            let d = win_dist(wf, x, y);
            let outside = d.iter().fold(f32::MAX, |a, &v| a.min(-v));
            let lip = if outside >= 0.0 { 0.04 * (-outside / (0.004 * c.u + 0.6)).exp() } else { 0.0 };
            let kk = k + lip * if d[3] < 0.0 || d[2] < 0.0 { 1.0 } else { -0.6 };
            col = [col[0] * kk, col[1] * kk, col[2] * kk];
            premul(col, 1.0)
        },
        |_, _| 1.0,
        |x, y| {
            inner_shadow(wf, x, y, width, [0.3, 0.38, 0.1, 0.08]) * inner_shadow(wf, x, y, 0.8, [0.2, 0.2, 0.2, 0.2])
        },
        |_, _| 0.0,
    );
}

fn print(out: &mut Layer, src: &Layer, c: &Ctx) {
    let base = c.col("#f7f4eb");
    let g = Grain::new(c.seed, c.u);
    let (ow, oh) = (out.width as f32, out.height as f32);
    let ag = Aging::new(c.age, c.seed, c.u, ow, oh);
    let r = 0.012 * c.u + 0.5;
    render_frame(
        out,
        src,
        c,
        |x, y| {
            let sd = rounded_rect_sd(x - ow / 2.0, y - oh / 2.0, ow / 2.0, oh / 2.0, r);
            let a = cover(sd);
            if a <= 0.0 {
                return [0.0; 4];
            }
            let mut col = ag.apply(base, x, y);
            // The paper's cut edge reads as a slightly darker hairline.
            let k = g.at(x, y, 0.012) * (1.0 - 0.07 * smoothstep(1.4, 0.0, sd));
            col = [col[0] * k, col[1] * k, col[2] * k];
            premul(col, a)
        },
        |_, _| 1.0,
        |_, _| 1.0,
        |_, _| 0.0,
    );
}

/// Compact 3x5 bitmap glyph rows for 35mm film edge numbers and markings.
fn glyph_bits(ch: u8) -> [u8; 5] {
    match ch {
        b'0' | b'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
        b'1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        b'2' => [0b111, 0b001, 0b111, 0b100, 0b111],
        b'3' => [0b111, 0b001, 0b111, 0b001, 0b111],
        b'4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        b'5' => [0b111, 0b100, 0b111, 0b001, 0b111],
        b'6' => [0b111, 0b100, 0b111, 0b101, 0b111],
        b'7' => [0b111, 0b001, 0b010, 0b010, 0b010],
        b'8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        b'9' => [0b111, 0b101, 0b111, 0b001, 0b111],
        b'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
        b'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
        b'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
        b'M' => [0b101, 0b111, 0b111, 0b101, 0b101],
        b'S' => [0b111, 0b100, 0b111, 0b001, 0b111],
        b'X' => [0b101, 0b101, 0b010, 0b101, 0b101],
        b'>' => [0b100, 0b110, 0b111, 0b110, 0b100],
        _ => [0; 5],
    }
}

/// Smoothly sampled coverage (0..1) of an ASCII label rendered at `(x0, y0)` with glyph height `gh`.
#[inline]
fn film_label(text: &[u8], x: f32, y: f32, x0: f32, y0: f32, gh: f32) -> f32 {
    let cell = gh / 5.0;
    let adv = 4.2 * cell;
    let total_w = text.len() as f32 * adv;
    let lx = x - x0;
    let ly = y - y0;
    if lx < -cell * 0.5 || lx > total_w + cell * 0.5 || ly < -cell * 0.5 || ly > gh + cell * 0.5 {
        return 0.0;
    }
    let idx = (lx / adv).floor() as isize;
    if idx < 0 || (idx as usize) >= text.len() {
        return 0.0;
    }
    let ch = text[idx as usize];
    if ch == b' ' {
        return 0.0;
    }
    let gx = (lx - idx as f32 * adv) / cell;
    let gy = ly / cell;
    if gx < -0.35 || gx > 3.35 || gy < -0.35 || gy > 5.35 {
        return 0.0;
    }
    let rows = glyph_bits(ch);
    // Distance to nearest lit glyph cell center for smooth, resolution-independent rounding.
    let mut best_d2 = f32::MAX;
    let r0 = (gy.floor() as isize - 1).clamp(0, 4) as usize;
    let r1 = (gy.floor() as isize + 1).clamp(0, 4) as usize;
    let c0 = (gx.floor() as isize - 1).clamp(0, 2) as usize;
    let c1 = (gx.floor() as isize + 1).clamp(0, 2) as usize;
    for r in r0..=r1 {
        let bits = rows[r];
        for col in c0..=c1 {
            if (bits >> (2 - col)) & 1 != 0 {
                let dx = (gx - (col as f32 + 0.5)).abs() - 0.38;
                let dy = (gy - (r as f32 + 0.5)).abs() - 0.38;
                let d2 = dx.max(0.0).powi(2) + dy.max(0.0).powi(2);
                best_d2 = best_d2.min(d2);
            }
        }
    }
    if best_d2 == f32::MAX {
        return 0.0;
    }
    let d_px = best_d2.sqrt() * cell;
    smoothstep(0.65 + 0.12 * cell, 0.0, d_px)
}

fn film(out: &mut Layer, src: &Layer, c: &Ctx) {
    // Warm dark brown-amber acetate base with slight translucency so the surface shows through.
    let base = c.col("#201711");
    let (ow, oh) = (out.width as f32, out.height as f32);
    let wf = c.winf();
    let hb = wf[1];
    let pitch = 0.86 * hb;
    let (hx, hy, hr) = (0.255 * hb, 0.18 * hb, 0.09 * hb);
    let hole_cy = [0.54 * hb, oh - 0.54 * hb];
    let center = (wf[0] + wf[2]) / 2.0;
    let g = Grain::new(c.seed, c.u);
    let mark = rgb(Color::parse("#ecb959").unwrap_or(Color::WHITE));
    let mut r = rng::rng(c.seed, 0xf11);
    let fnum = 10 + (r.below(24) as u8);
    let d0 = b'0' + (fnum / 10);
    let d1 = b'0' + (fnum % 10);
    let top_left = [b'>', b' ', d0, d1];
    let top_mid = [d0, d1, b'A'];
    let top_right = *b"ISO 400";
    let bot_left = *b"35MM";
    let bot_mid = [d0, d1, b'A'];
    let bars: Vec<(f32, f32)> = (0..6).map(|_| (r.f32(), 0.6 + r.f32())).collect();
    let gh = (0.135 * hb).max(4.5);
    let top_label_y = hb - 0.215 * hb;
    let bot_label_y = oh - hb + 0.075 * hb;
    let fw = wf[2] - wf[0];
    let r_win = 0.012 * c.u + 0.5;
    let (cx, cy, hwx, hwy) =
        ((wf[0] + wf[2]) / 2.0, (wf[1] + wf[3]) / 2.0, (wf[2] - wf[0]) / 2.0, (wf[3] - wf[1]) / 2.0);
    render_frame(
        out,
        src,
        c,
        |x, y| {
            // Sprocket holes go right through, with a crisp subtle cut rim.
            let k = ((x - center) / pitch - 0.5).round();
            let hcx = center + (k + 0.5) * pitch;
            let mut hole_sd = f32::MIN;
            let mut hole_ny = 0.0f32;
            let mut hole_nx = 0.0f32;
            for &hcy in &hole_cy {
                let sd = rounded_rect_sd(x - hcx, y - hcy, hx, hy, hr);
                if sd > hole_sd {
                    hole_sd = sd;
                    hole_nx = x - hcx;
                    hole_ny = y - hcy;
                }
            }
            let hole = cover(hole_sd);
            // Slightly translucent acetate base (~0.87 in open rebate, ~0.92 near frame edges).
            let near_frame =
                smoothstep(0.45 * hb, 0.0, (y - wf[1]).min(wf[3] - y).abs().min((x - wf[0]).min(wf[2] - x).abs()));
            let base_alpha = 0.87 + 0.045 * near_frame;
            let a = base_alpha * (1.0 - hole);
            if a <= 0.0 {
                return [0.0; 4];
            }
            // Subtle glossy acetate reflection across the strip.
            let u_s = (x / ow) * 0.65 + (y / oh) * 0.35;
            let sheen = 0.085 * (-((u_s - 0.32) / 0.09).powi(2)).exp() + 0.03 * (-((u_s - 0.58) / 0.035).powi(2)).exp();
            let gr = g.at(x, y, 0.045);
            let mut col = [base[0] * gr + sheen * 0.95, base[1] * gr + sheen * 0.90, base[2] * gr + sheen * 0.82];
            // Subtle specular edge around punched sprocket holes.
            if hole_sd > -2.5 && hole_sd <= 0.5 {
                let hl = hole_nx.hypot(hole_ny).max(1e-3);
                let facing = -(hole_nx * LIGHT[0] + hole_ny * LIGHT[1]) / hl;
                let rim = smoothstep(-2.5, 0.0, hole_sd) * (0.04 + 0.08 * facing.max(0.0));
                col = [col[0] + rim, col[1] + rim * 0.92, col[2] + rim * 0.82];
            }
            // Edge frame numbers and DX marks printed into the emulsion along top & bottom rebates.
            let mut m = 0.0f32;
            if y >= top_label_y - 2.0 && y <= top_label_y + gh + 2.0 {
                m = m
                    .max(film_label(&top_left, x, y, wf[0] + 0.04 * fw, top_label_y, gh))
                    .max(film_label(&top_mid, x, y, wf[0] + 0.43 * fw, top_label_y, gh))
                    .max(film_label(&top_right, x, y, wf[2] - 0.30 * fw, top_label_y, gh));
            }
            if y >= bot_label_y - 2.0 && y <= bot_label_y + gh + 2.0 {
                m = m.max(film_label(&bot_left, x, y, wf[0] + 0.04 * fw, bot_label_y, gh)).max(film_label(
                    &bot_mid,
                    x,
                    y,
                    wf[0] + 0.43 * fw,
                    bot_label_y,
                    gh,
                ));
                // Compact DX barcode bars on the lower right.
                let fx = (x - wf[0]) / fw;
                if fx > 0.64 && fx < 0.95 {
                    for (i, &(pos, wd)) in bars.iter().enumerate() {
                        let bx = 0.67 + 0.045 * i as f32 + 0.012 * pos;
                        let half_b = 0.018 * hb * wd;
                        let d = (fx - bx).abs() * fw - half_b;
                        m = m.max(smoothstep(0.8, 0.0, d) * 0.85);
                    }
                }
            }
            if m > 0.0 {
                let mk = m * 0.88;
                col = [
                    col[0] + (mark[0] - col[0]) * mk,
                    col[1] + (mark[1] - col[1]) * mk,
                    col[2] + (mark[2] - col[2]) * mk,
                ];
            }
            premul(col, a)
        },
        |x, y| cover(rounded_rect_sd(x - cx, y - cy, hwx, hwy, r_win)),
        |x, y| inner_shadow(wf, x, y, 0.02 * c.u + 0.5, [0.28, 0.28, 0.28, 0.28]),
        |x, y| {
            let u_s = (x / ow) * 0.65 + (y / oh) * 0.35;
            0.035 * (-((u_s - 0.32) / 0.09).powi(2)).exp()
        },
    );
}

fn slide(out: &mut Layer, src: &Layer, c: &Ctx) {
    let base = c.col("#eeece4");
    let (ow, oh) = (out.width as f32, out.height as f32);
    let m = ow.max(oh);
    let wf = c.winf();
    let g = Grain::new(c.seed, c.u);
    let ag = Aging::new(c.age, c.seed, c.u, ow, oh);
    let (cx, cy, hwx, hwy) =
        ((wf[0] + wf[2]) / 2.0, (wf[1] + wf[3]) / 2.0, (wf[2] - wf[0]) / 2.0, (wf[3] - wf[1]) / 2.0);
    let wr = 0.03 * c.u + 0.5;
    let rim = 0.034 * m;
    let groove = 0.072 * m;
    let groove_w = (0.011 * m).max(1.8);
    let outer_bev = (0.015 * m).max(2.0);
    // Registration thumb dimple at top-left corner of the plastic mount.
    let dot_x = 0.10 * ow;
    let dot_y = 0.10 * oh;
    let dot_r = (0.022 * m).max(2.5);
    render_frame(
        out,
        src,
        c,
        |x, y| {
            let sd = rounded_rect_sd(x - ow / 2.0, y - oh / 2.0, ow / 2.0, oh / 2.0, 0.052 * m);
            let a = cover(sd);
            if a <= 0.0 {
                return [0.0; 4];
            }
            let mut col = ag.apply(base, x, y);
            // Subtle molded plastic surface light gradient + fine matte styrene texture.
            let surf_grad = 1.0 + 0.026 * (0.5 - (x / ow * 0.45 + y / oh * 0.55));
            let mut k = g.at(x, y, 0.0085) * surf_grad;

            // Molded outer edge bevel (bright top-left catchlight, darker bottom-right lip).
            if sd < outer_bev {
                let ox = x - ow * 0.5;
                let oy = y - oh * 0.5;
                let (hx, hy) = (ow * 0.5 - 0.052 * m, oh * 0.5 - 0.052 * m);
                let ex = (ox.abs() - hx).max(0.0).copysign(ox);
                let ey = (oy.abs() - hy).max(0.0).copysign(oy);
                let (nx, ny) = if ex != 0.0 || ey != 0.0 {
                    let l = ex.hypot(ey).max(1e-4);
                    (ex / l, ey / l)
                } else if (ow * 0.5 - ox.abs()) < (oh * 0.5 - oy.abs()) {
                    (ox.signum(), 0.0)
                } else {
                    (0.0, oy.signum())
                };
                let facing = nx * LIGHT[0] + ny * LIGHT[1];
                let t = smoothstep(outer_bev, 0.0, sd);
                k *= 1.0 + t * (0.09 * facing - 0.025);
            }

            // Direction outward from the aperture window (used for both bevel and embossed step).
            let dw = -rounded_rect_sd(x - cx, y - cy, hwx, hwy, wr);
            if dw > -1.0 && dw < groove + groove_w * 2.2 {
                let dx = (x - cx) - (x - cx).clamp(-(hwx - wr), hwx - wr);
                let dy = (y - cy) - (y - cy).clamp(-(hwy - wr), hwy - wr);
                let (nx, ny) = if dx != 0.0 || dy != 0.0 {
                    let l = dx.hypot(dy).max(1e-4);
                    (dx / l, dy / l)
                } else if (hwx - (x - cx).abs()) < (hwy - (y - cy).abs()) {
                    ((x - cx).signum(), 0.0)
                } else {
                    (0.0, (y - cy).signum())
                };
                // Sloped recessed plastic aperture bevel: faces inward (-nx, -ny).
                if dw < rim {
                    let facing_in = -(nx * LIGHT[0] + ny * LIGHT[1]);
                    let slope = smoothstep(rim, 0.0, dw);
                    // Slight specular catch on the bottom-right rim, crisp shadow on top-left.
                    k *= 1.0 + 0.19 * facing_in * slope - 0.03 * slope;
                    // Subtle sharp crease at the outer edge of the aperture bevel.
                    let lip = (-((dw - rim * 0.92) / (0.004 * m + 0.6)).powi(2)).exp();
                    k *= 1.0 - 0.045 * lip * (0.5 - 0.5 * facing_in);
                }
                // Embossed molded plastic frame step/channel around the window.
                let dg = dw - groove;
                if dg.abs() < groove_w * 1.8 {
                    let u = dg / groove_w;
                    // Derivative of a raised-lip/recessed-channel plastic molding profile.
                    let slope_out = -u * (-u * u * 1.6).exp() * 2.2;
                    let facing_out = nx * LIGHT[0] + ny * LIGHT[1];
                    let depth_ao = (-u * u * 2.4).exp();
                    k *= 1.0 + 0.14 * slope_out * facing_out - 0.045 * depth_ao;
                }
            }

            // Embossed corner registration dimple (classic molded plastic mount cue).
            let dd_x = x - dot_x;
            let dd_y = y - dot_y;
            let dd2 = dd_x * dd_x + dd_y * dd_y;
            if dd2 < (dot_r * 1.4) * (dot_r * 1.4) {
                let dd = dd2.sqrt();
                let u = dd / dot_r;
                if u < 1.35 {
                    let l = dd.max(1e-4);
                    // Concave dimple: normal points inward toward center.
                    let facing = -(dd_x * LIGHT[0] + dd_y * LIGHT[1]) / l;
                    let ring = (-((u - 0.85) / 0.25).powi(2)).exp();
                    let bowl = smoothstep(1.0, 0.2, u);
                    k *= 1.0 + 0.11 * facing * ring - 0.025 * bowl;
                }
            }

            // Subtle embossed molded grip lines along top & bottom flat borders.
            let line_x = (x - ow * 0.5).abs();
            if line_x < 0.28 * ow {
                let end_fade = smoothstep(0.28 * ow, 0.23 * ow, line_x);
                for &ly in &[0.068 * oh, oh - 0.068 * oh] {
                    let dy = (y - ly) / (0.0045 * m + 0.7);
                    if dy.abs() < 2.5 {
                        let ridge = -dy * (-dy * dy).exp() * 1.9;
                        // Normal along y; LIGHT[1] = -0.8 -> top side bright, bottom side shaded.
                        k *= 1.0 + 0.065 * ridge * (-LIGHT[1]) * end_fade;
                    }
                }
            }

            // Crisp dark outer hairline so the white mount separates cleanly from white paper.
            k *= 1.0 - 0.08 * smoothstep(1.5, 0.0, sd);
            col = [col[0] * k, col[1] * k, col[2] * k];
            premul(col, a)
        },
        |x, y| cover(rounded_rect_sd(x - cx, y - cy, hwx, hwy, wr)),
        |x, y| {
            inner_shadow(wf, x, y, 0.018 * c.u + 0.7, [0.46, 0.52, 0.12, 0.09])
                * inner_shadow(wf, x, y, 1.0, [0.28, 0.28, 0.18, 0.18])
        },
        |x, y| {
            // Very subtle glossy film sheen across the mounted transparency.
            let u = ((x - wf[0]) / (wf[2] - wf[0]).max(1.0)) * 0.6 + ((y - wf[1]) / (wf[3] - wf[1]).max(1.0)) * 0.4;
            0.032 * (-((u - 0.28) / 0.08).powi(2)).exp()
        },
    );
}

fn stamp(out: &mut Layer, src: &Layer, c: &Ctx) {
    let base = c.col("#fbfaf5");
    let (ow, oh) = (out.width as f32, out.height as f32);
    let g = Grain::new(c.seed, c.u);
    let ag = Aging::new(c.age, c.seed, c.u, ow, oh);
    let margin = c.size.unwrap_or(0.085 * c.u);
    let q = 0.95 * margin;
    let nx = (ow / q).round().max(2.0);
    let ny = (oh / q).round().max(2.0);
    let (px_, py_) = (ow / nx, oh / ny);
    let rh = 0.3 * px_.min(py_);
    let rough = Noise::new(rng::hash1(c.seed, 31));
    let inv_cr = 1.0 / (0.06 * rh).max(0.5) as f64;
    render_frame(
        out,
        src,
        c,
        |x, y| {
            let mut sd = x.min(y).min(ow - x).min(oh - y);
            // Nearest holes along each edge.
            let ix = (x / px_).round() * px_;
            let iy = (y / py_).round() * py_;
            for &(hx, hy) in &[(ix, 0.0), (ix, oh), (0.0, iy), (ow, iy)] {
                let hsh = rng::hash2(c.seed ^ 0x57a, (hx * 7.0) as i64, (hy * 13.0) as i64);
                let rr = rh * (0.94 + 0.12 * rng::unit_f32(hsh));
                sd = sd.min((x - hx).hypot(y - hy) - rr);
            }
            // Torn paper fibers along the perforations (only evaluate noise near the edge!).
            if sd < 0.3 * rh + 2.0 && sd > -0.3 * rh - 2.0 {
                sd += 0.12 * rh * fbm(&rough, x as f64 * inv_cr, y as f64 * inv_cr, 2.0);
            }
            let a = cover(sd);
            if a <= 0.0 {
                return [0.0; 4];
            }
            let mut col = ag.apply(base, x, y);
            let k = g.at(x, y, 0.014) * (1.0 - 0.05 * smoothstep(1.2, 0.0, sd));
            col = [col[0] * k, col[1] * k, col[2] * k];
            premul(col, a)
        },
        |_, _| 1.0,
        |_, _| 1.0,
        |_, _| 0.0,
    );
}

fn mat(out: &mut Layer, src: &Layer, c: &Ctx) {
    let mold_rgb = c.col("#3b2a1e");
    // Slightly warmer museum mat board so the crisp white acid-free 45-degree bevel core pops.
    let mat_rgb = rgb(Color::parse("#eae4d7").unwrap_or(Color::WHITE));
    let core_rgb = rgb(Color::parse("#fdfcf8").unwrap_or(Color::WHITE));
    let (ow, oh) = (out.width as f32, out.height as f32);
    let wf = c.winf();
    let matw = c.size.unwrap_or(0.14 * c.u);
    let mold = 0.45 * matw;
    let bev = (0.115 * matw).max(2.6);
    let g = Grain::new(c.seed, c.u);
    let ag = Aging::new(c.age, c.seed, c.u, ow, oh);
    let grain = Noise::new(rng::hash1(c.seed, 41));
    let inv_grain = 1.0 / (1.2 * mold as f64);
    let inner = [mold, mold, ow - mold, oh - mold];
    render_frame(
        out,
        src,
        c,
        |x, y| {
            let d_out = [x, y, ow - x, oh - y];
            let dm = d_out.iter().copied().fold(f32::MAX, f32::min);
            if dm < mold {
                // Molding: a rounded profile, lit per side, with wood grain and mitred corners.
                let side = (0..4).min_by(|&a, &b| d_out[a].total_cmp(&d_out[b])).unwrap_or(0);
                let normals = [[-1.0f32, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]];
                let sf = normals[side][0] * LIGHT[0] + normals[side][1] * LIGHT[1];
                let r = dm / mold;
                let mut k = 1.0 + 0.36 * sf * (std::f32::consts::PI * r).cos() * (1.0 - 0.2 * r);
                k += 0.16 * (-((r - 0.22) / 0.08).powi(2)).exp() * (0.6 + 0.4 * sf);
                k -= 0.20 * (-((r - 0.72) / 0.05).powi(2)).exp();
                let along = if side % 2 == 1 { x } else { y } as f64;
                let gn = fbm(&grain, along * inv_grain, r as f64 * 7.0 + side as f64 * 13.0, 4.0);
                k *= 1.0 + 0.11 * gn;
                let mut sorted = d_out;
                sorted.sort_by(f32::total_cmp);
                if sorted[1] - sorted[0] < 0.75 {
                    k *= 0.65;
                }
                let k = k.max(0.18);
                return premul([mold_rgb[0] * k, mold_rgb[1] * k, mold_rgb[2] * k], 1.0);
            }
            let dw = win_dist(wf, x, y);
            // Distance outside the rectangular window aperture along the mitered bevel axes.
            let out_axes = [-dw[0], -dw[1], -dw[2], -dw[3]];
            let outside_win = out_axes[0].max(out_axes[1]).max(out_axes[2]).max(out_axes[3]);
            let mut col = ag.apply(mat_rgb, x, y);
            let mut k = g.at(x, y, 0.013) * (1.0 + 0.018 * (0.5 - (x / ow * 0.45 + y / oh * 0.55)));
            if outside_win >= 0.0 && outside_win < bev {
                // 45-degree bevel cut exposing bright white acid-free core, lit per mitered side.
                let mut side = 0usize;
                let mut best = out_axes[0];
                let mut second = f32::MIN;
                for s_idx in 1..4 {
                    let v = out_axes[s_idx];
                    if v > best {
                        second = best;
                        best = v;
                        side = s_idx;
                    } else if v > second {
                        second = v;
                    }
                }
                // Left/top bevel slopes face away from top-left light; bottom/right catch it brightly.
                let lit = [0.83, 0.76, 0.99, 1.02][side];
                let t = outside_win / bev; // 0 at inner picture edge, 1 at mat surface lip
                col = core_rgb;
                // Subtle gradient down the bevel + crisp dark shadow line at the inner cut bottom
                // + delicate outer fold crease where mat face meets bevel.
                let inner_line = 1.0 - 0.34 * smoothstep(1.3, 0.0, outside_win);
                let outer_lip = 1.0 - 0.14 * smoothstep(0.85, 1.0, t) * if side <= 1 { 1.0 } else { 0.45 };
                let miter = if best - second < 0.7 { 0.91 } else { 1.0 };
                k = lit * (0.94 + 0.06 * t) * inner_line * outer_lip * miter;
            } else {
                // Crisp hairline step right outside the bevel lip on the mat face.
                if outside_win >= bev && outside_win < bev + 2.2 {
                    let side = (0..4).max_by(|&a, &b| out_axes[a].total_cmp(&out_axes[b])).unwrap_or(0);
                    let lip_w = smoothstep(bev + 2.0, bev, outside_win);
                    k *= 1.0 + lip_w * if side >= 2 { 0.04 } else { -0.05 };
                }
                // Shadow cast by the wooden molding onto the mat.
                let di = [x - inner[0], y - inner[1], inner[2] - x, inner[3] - y];
                let s = 1.0
                    - (1.0 - 0.36 * (-di[1] / (0.08 * matw)).exp())
                        * (1.0 - 0.28 * (-di[0] / (0.08 * matw)).exp())
                        * (1.0 - 0.07 * (-di[2] / (0.05 * matw)).exp())
                        * (1.0 - 0.06 * (-di[3] / (0.05 * matw)).exp());
                k *= 1.0 - s;
            }
            premul([(col[0] * k).min(1.0), (col[1] * k).min(1.0), (col[2] * k).min(1.0)], 1.0)
        },
        |_, _| 1.0,
        |x, y| {
            // Crisp thin shadow line right inside the bevel cut + soft cast shadow from mat thickness.
            inner_shadow(wf, x, y, 0.015 * matw + 1.0, [0.52, 0.62, 0.24, 0.20])
                * inner_shadow(wf, x, y, 0.075 * matw + 1.0, [0.26, 0.34, 0.06, 0.04])
        },
        |_, _| 0.0,
    );
}
