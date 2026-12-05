//! Frames around a picture: instant film, white-border print, film strip, slide mount,
//! postage stamp and a mat with a molding.

use crate::util::{Bounds, LIGHT, alpha_bounds, cover, fbm, over, premul, rgb, rounded_rect_sd, smoothstep};
use doodla_core::noise::{Noise, octaves_for};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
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
          framed size.",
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
        ParamSpec::seed("seed"),
    ],
    run: frame_op,
};

/// Everything a style renderer needs.
struct Ctx {
    /// Picture window in output pixels: x0, y0, x1, y1.
    win: [usize; 4],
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
            let side = pw.max(ph) + 2.0 * size.unwrap_or(0.24 * pw.max(ph));
            [(side - pw) / 2.0, (side - ph) / 2.0, (side - pw) / 2.0, (side - ph) / 2.0]
        }
        "stamp" => [size.unwrap_or(0.085 * u); 4],
        _ => {
            let m = size.unwrap_or(0.14 * u);
            let mold = 0.45 * m;
            [mold + m, mold + m, mold + m, mold + 1.15 * m]
        }
    };
    let bd: [usize; 4] = bd.map(|v| v.max(1.0).round() as usize);
    let (ow, oh) = (b.w() + bd[0] + bd[2], b.h() + bd[1] + bd[3]);
    let d = layer.density;
    let mut out = Layer::new(ow, oh, d);
    out.origin = (layer.origin.0 + (b.x0 as f64 - bd[0] as f64) / d, layer.origin.1 + (b.y0 as f64 - bd[1] as f64) / d);
    let win = [bd[0], bd[1], bd[0] + b.w(), bd[1] + b.h()];
    // The picture, cropped to its bounds and aged.
    let mut pic = Layer::new(b.w(), b.h(), d);
    for y in 0..b.h() {
        let s = &layer.row(b.y0 + y)[b.x0 * 4..b.x1 * 4];
        pic.data[y * b.w() * 4..(y + 1) * b.w() * 4].copy_from_slice(s);
    }
    if age > 0.0 {
        fade(&mut pic, age);
    }
    let c = Ctx { win, u, color, age, seed, size };
    match style.as_str() {
        "instant" => instant(&mut out, &pic, &c),
        "print" => print(&mut out, &pic, &c),
        "film" => film(&mut out, &pic, &c),
        "slide" => slide(&mut out, &pic, &c),
        "stamp" => stamp(&mut out, &pic, &c),
        _ => mat(&mut out, &pic, &c),
    }
    *layer = out;
    Ok(Value::None)
}

/// Old prints fade: blacks lift, color drains, and everything warms.
fn fade(pic: &mut Layer, age: f32) {
    let w = pic.width;
    par::rows_mut(&mut pic.data, w * 4, |_, row| {
        for px in row.chunks_exact_mut(4) {
            let a = px[3];
            if a <= 0.0 {
                continue;
            }
            let inv = 1.0 / a;
            let mut c = [px[0] * inv, px[1] * inv, px[2] * inv];
            let l = 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
            let warm = [1.0, 0.9, 0.74];
            for k in 0..3 {
                let mut v = c[k] + (l - c[k]) * 0.35 * age;
                v = 0.5 + (v - 0.5) * (1.0 - 0.18 * age);
                v = v * (1.0 - 0.16 * age) + warm[k] * 0.16 * age;
                c[k] = v;
            }
            px[0] = c[0] * a;
            px[1] = c[1] * a;
            px[2] = c[2] * a;
        }
    });
}

/// Paper texture: fine grain and a soft mottle, about `1 +- amp`.
struct Grain {
    fine: Noise,
    mottle: Noise,
    cf: f64,
    cm: f64,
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
            cf,
            cm,
            of: octaves_for(cf, 2.0),
            om: octaves_for(cm, 3.0),
        }
    }
    #[inline]
    fn at(&self, x: f32, y: f32, amp: f32) -> f32 {
        let f = fbm(&self.fine, x as f64 / self.cf, y as f64 / self.cf, self.of);
        let m = fbm(&self.mottle, x as f64 / self.cm, y as f64 / self.cm, self.om);
        1.0 + amp * (0.6 * f + 0.4 * m)
    }
}

/// Aged paper: yellower toward the edges and in blotches, with foxing spots.
struct Aging {
    age: f32,
    blotch: Noise,
    u: f32,
    w: f32,
    h: f32,
    seed: u64,
}

impl Aging {
    fn new(age: f32, seed: u64, u: f32, w: f32, h: f32) -> Self {
        Self { age, blotch: Noise::new(rng::hash1(seed, 21)), u, w, h, seed }
    }

    fn apply(&self, c: [f32; 3], x: f32, y: f32) -> [f32; 3] {
        if self.age <= 0.0 {
            return c;
        }
        let edge = x.min(y).min(self.w - x).min(self.h - y);
        let near = 1.0 - (edge / (0.25 * self.u)).clamp(0.0, 1.0);
        let cb = (0.12 * self.u) as f64;
        let bl = 0.5 + 0.5 * fbm(&self.blotch, x as f64 / cb, y as f64 / cb, octaves_for(cb, 4.0));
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
        for dj in -1..=1 {
            for di in -1..=1 {
                let hsh = rng::hash2(self.seed ^ 0xf0c5, gi + di, gj + dj);
                if rng::unit_f32(hsh) > 0.22 * self.age {
                    continue;
                }
                let mut r = rng::rng(hsh, 1);
                let sx = (gi + di) as f32 * cell + r.f32() * cell;
                let sy = (gj + dj) as f32 * cell + r.f32() * cell;
                let rad = self.u * (0.003 + 0.01 * r.f32());
                let d = (x - sx).hypot(y - sy);
                spot = spot.max(smoothstep(rad, 0.3 * rad, d) * (0.25 + 0.3 * r.f32()));
            }
        }
        let fox = [0.62, 0.45, 0.28];
        for k in 0..3 {
            out[k] += (fox[k] - out[k]) * spot * self.age.sqrt();
        }
        out
    }
}

/// Paints every pixel of `out` from `f(x, y) -> premultiplied color`.
fn fill(out: &mut Layer, f: impl Fn(f32, f32) -> [f32; 4] + Sync + Send) {
    let w = out.width;
    par::rows_mut(&mut out.data, w * 4, |y, row| {
        let py = y as f32 + 0.5;
        for x in 0..w {
            let c = f(x as f32 + 0.5, py);
            row[x * 4..x * 4 + 4].copy_from_slice(&c);
        }
    });
}

/// Composites the picture into the window, with `cut` giving extra window coverage
/// (for rounded window corners) and `shade` darkening it (inner shadows), both at
/// output pixel centers.
fn put_picture(
    out: &mut Layer,
    pic: &Layer,
    win: [usize; 4],
    cut: impl Fn(f32, f32) -> f32 + Sync + Send,
    shade: impl Fn(f32, f32) -> f32 + Sync + Send,
) {
    let w = out.width;
    let pw = pic.width;
    let band = &mut out.data[win[1] * w * 4..win[3] * w * 4];
    par::rows_mut(band, w * 4, |j, row| {
        let py = (win[1] + j) as f32 + 0.5;
        for x in win[0]..win[2] {
            let px = x as f32 + 0.5;
            let k = cut(px, py);
            if k <= 0.0 {
                continue;
            }
            let i = (j * pw + (x - win[0])) * 4;
            let s = &pic.data[i..i + 4];
            let sh = shade(px, py);
            let src = [s[0] * k * sh, s[1] * k * sh, s[2] * k * sh, s[3] * k];
            over(&mut row[x * 4..x * 4 + 4], src);
            if sh < 1.0 && s[3] < 1.0 {
                // Shadow also falls on the backing that shows through.
                let d = &mut row[x * 4..x * 4 + 4];
                let kk = 1.0 - (1.0 - sh) * (1.0 - s[3] * k);
                d[0] *= kk;
                d[1] *= kk;
                d[2] *= kk;
            }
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
    let mut s = 0.0f32;
    for i in 0..4 {
        s = 1.0 - (1.0 - s) * (1.0 - k[i] * (-d[i].max(0.0) / width).exp());
    }
    1.0 - s
}

fn instant(out: &mut Layer, pic: &Layer, c: &Ctx) {
    let base = c.col("#f3f0e7");
    let g = Grain::new(c.seed, c.u);
    let (ow, oh) = (out.width as f32, out.height as f32);
    let ag = Aging::new(c.age, c.seed, c.u, ow, oh);
    let wf = c.winf();
    fill(out, |x, y| {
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
    });
    let width = 0.01 * c.u + 0.5;
    put_picture(
        out,
        pic,
        c.win,
        |_, _| 1.0,
        |x, y| {
            inner_shadow(wf, x, y, width, [0.3, 0.38, 0.1, 0.08]) * inner_shadow(wf, x, y, 0.8, [0.2, 0.2, 0.2, 0.2])
        },
    );
}

fn print(out: &mut Layer, pic: &Layer, c: &Ctx) {
    let base = c.col("#f7f4eb");
    let g = Grain::new(c.seed, c.u);
    let (ow, oh) = (out.width as f32, out.height as f32);
    let ag = Aging::new(c.age, c.seed, c.u, ow, oh);
    let r = 0.012 * c.u + 0.5;
    fill(out, |x, y| {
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
    });
    put_picture(out, pic, c.win, |_, _| 1.0, |_, _| 1.0);
}

fn film(out: &mut Layer, pic: &Layer, c: &Ctx) {
    let base = c.col("#16110d");
    let (ow, oh) = (out.width as f32, out.height as f32);
    let wf = c.winf();
    let hb = wf[1];
    let pitch = 0.86 * hb;
    let (hx, hy, hr) = (0.255 * hb, 0.18 * hb, 0.09 * hb);
    let hole_cy = [0.55 * hb, oh - 0.55 * hb];
    let center = (wf[0] + wf[2]) / 2.0;
    let g = Grain::new(c.seed, c.u);
    let mark = rgb(Color::parse("#e9c46a").unwrap_or(Color::WHITE));
    let gap_rows = [hb - 0.24 * hb, oh - hb + 0.06 * hb];
    let mut r = rng::rng(c.seed, 0xf11);
    let bars: Vec<(f32, f32)> = (0..7).map(|_| (r.f32(), 0.5 + r.f32())).collect();
    fill(out, |x, y| {
        // Sprocket holes go right through.
        let k = ((x - center) / pitch - 0.5).round();
        let hcx = center + (k + 0.5) * pitch;
        let mut hole = 0.0f32;
        for &cy in &hole_cy {
            hole = hole.max(cover(rounded_rect_sd(x - hcx, y - cy, hx, hy, hr)));
        }
        let a = 0.97 * (1.0 - hole);
        if a <= 0.0 {
            return [0.0; 4];
        }
        let sheen = 0.07 * (-(((x / ow) * 0.7 + (y / oh) * 0.3 - 0.35) / 0.12).powi(2)).exp();
        let gr = g.at(x, y, 0.06);
        let mut col = [base[0] * gr + sheen, base[1] * gr + sheen, base[2] * gr + sheen];
        // Edge print between the holes and the picture on the bottom strip.
        if y > gap_rows[1] && y < gap_rows[1] + 0.12 * hb {
            let fx = (x - wf[0]) / (wf[2] - wf[0]);
            for (i, &(pos, wd)) in bars.iter().enumerate() {
                let bx = 0.08 + 0.12 * i as f32 + 0.04 * pos;
                if (fx - bx).abs() * (wf[2] - wf[0]) < 0.03 * hb * wd {
                    col = [mark[0] * 0.8, mark[1] * 0.8, mark[2] * 0.8];
                }
            }
        }
        if y > gap_rows[0] && y < gap_rows[0] + 0.14 * hb {
            let tx = x - (wf[0] + 0.06 * hb);
            let ty = (y - gap_rows[0] - 0.07 * hb).abs();
            if tx > 0.0 && tx < 0.14 * hb && ty < 0.07 * hb * (1.0 - tx / (0.14 * hb)) {
                col = [mark[0] * 0.8, mark[1] * 0.8, mark[2] * 0.8];
            }
        }
        premul(col, a)
    });
    let r = 0.012 * c.u + 0.5;
    let (cx, cy, hwx, hwy) =
        ((wf[0] + wf[2]) / 2.0, (wf[1] + wf[3]) / 2.0, (wf[2] - wf[0]) / 2.0, (wf[3] - wf[1]) / 2.0);
    put_picture(
        out,
        pic,
        c.win,
        |x, y| cover(rounded_rect_sd(x - cx, y - cy, hwx, hwy, r)),
        |x, y| inner_shadow(wf, x, y, 0.02 * c.u + 0.5, [0.25, 0.25, 0.25, 0.25]),
    );
}

fn slide(out: &mut Layer, pic: &Layer, c: &Ctx) {
    let base = c.col("#efebe2");
    let (ow, oh) = (out.width as f32, out.height as f32);
    let m = ow.max(oh);
    let wf = c.winf();
    let g = Grain::new(c.seed, c.u);
    let ag = Aging::new(c.age, c.seed, c.u, ow, oh);
    let (cx, cy, hwx, hwy) =
        ((wf[0] + wf[2]) / 2.0, (wf[1] + wf[3]) / 2.0, (wf[2] - wf[0]) / 2.0, (wf[3] - wf[1]) / 2.0);
    let wr = 0.03 * c.u + 0.5;
    let rim = 0.022 * m;
    let groove = 0.07 * m;
    fill(out, |x, y| {
        let sd = rounded_rect_sd(x - ow / 2.0, y - oh / 2.0, ow / 2.0, oh / 2.0, 0.05 * m);
        let a = cover(sd);
        if a <= 0.0 {
            return [0.0; 4];
        }
        let mut col = ag.apply(base, x, y);
        let mut k = g.at(x, y, 0.016);
        // Bevel sloping down into the window, lit from the top left.
        let dw = -rounded_rect_sd(x - cx, y - cy, hwx, hwy, wr);
        if dw > -1.0 && dw < rim {
            let nx = (x - cx).clamp(-hwx, hwx) - (x - cx);
            let ny = (y - cy).clamp(-hwy, hwy) - (y - cy);
            let nl = nx.hypot(ny).max(1e-3);
            let facing = (nx * LIGHT[0] + ny * LIGHT[1]) / nl;
            k *= 1.0 + 0.14 * facing * smoothstep(rim, 0.0, dw);
        }
        // A pressed groove framing the window.
        let dg = (dw - groove).abs();
        if dg < 0.006 * m + 1.0 {
            let side = if dw > groove { 1.0 } else { -1.0 };
            k *= 1.0 - 0.06 * smoothstep(0.006 * m + 1.0, 0.0, dg) * (0.6 + 0.4 * side);
        }
        k *= 1.0 - 0.06 * smoothstep(1.4, 0.0, sd);
        col = [col[0] * k, col[1] * k, col[2] * k];
        premul(col, a)
    });
    put_picture(
        out,
        pic,
        c.win,
        |x, y| cover(rounded_rect_sd(x - cx, y - cy, hwx, hwy, wr)),
        |x, y| inner_shadow(wf, x, y, 0.012 * c.u + 0.5, [0.35, 0.4, 0.08, 0.06]),
    );
}

fn stamp(out: &mut Layer, pic: &Layer, c: &Ctx) {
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
    let cr = (0.06 * rh).max(0.5) as f64;
    fill(out, |x, y| {
        let mut sd = x.min(y).min(ow - x).min(oh - y);
        // Nearest holes along each edge.
        let ix = (x / px_).round() * px_;
        let iy = (y / py_).round() * py_;
        for &(hx, hy) in &[(ix, 0.0), (ix, oh), (0.0, iy), (ow, iy)] {
            let hsh = rng::hash2(c.seed ^ 0x57a, (hx * 7.0) as i64, (hy * 13.0) as i64);
            let rr = rh * (0.94 + 0.12 * rng::unit_f32(hsh));
            sd = sd.min((x - hx).hypot(y - hy) - rr);
        }
        // Torn paper fibers along the perforations.
        sd += 0.12 * rh * fbm(&rough, x as f64 / cr, y as f64 / cr, 2.0);
        let a = cover(sd);
        if a <= 0.0 {
            return [0.0; 4];
        }
        let mut col = ag.apply(base, x, y);
        let k = g.at(x, y, 0.014) * (1.0 - 0.05 * smoothstep(1.2, 0.0, sd));
        col = [col[0] * k, col[1] * k, col[2] * k];
        premul(col, a)
    });
    put_picture(out, pic, c.win, |_, _| 1.0, |_, _| 1.0);
}

fn mat(out: &mut Layer, pic: &Layer, c: &Ctx) {
    let mold_rgb = c.col("#3b2a1e");
    let mat_rgb = rgb(Color::parse("#f1ece1").unwrap_or(Color::WHITE));
    let core_rgb = rgb(Color::parse("#fbf9f3").unwrap_or(Color::WHITE));
    let (ow, oh) = (out.width as f32, out.height as f32);
    let wf = c.winf();
    let matw = c.size.unwrap_or(0.14 * c.u);
    let mold = 0.45 * matw;
    let bev = (0.06 * matw).max(1.0);
    let g = Grain::new(c.seed, c.u);
    let ag = Aging::new(c.age, c.seed, c.u, ow, oh);
    let grain = Noise::new(rng::hash1(c.seed, 41));
    let inner = [mold, mold, ow - mold, oh - mold];
    fill(out, |x, y| {
        let d_out = [x, y, ow - x, oh - y];
        let dm = d_out.iter().copied().fold(f32::MAX, f32::min);
        if dm < mold {
            // Molding: a rounded profile, lit per side, with wood grain and mitred corners.
            let side = (0..4).min_by(|&a, &b| d_out[a].total_cmp(&d_out[b])).unwrap_or(0);
            let normals = [[-1.0f32, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]];
            let sf = normals[side][0] * LIGHT[0] + normals[side][1] * LIGHT[1];
            let r = dm / mold;
            let mut k = 1.0 + 0.34 * sf * (std::f32::consts::PI * r).cos() * (1.0 - 0.2 * r);
            k += 0.14 * (-((r - 0.22) / 0.08).powi(2)).exp() * (0.6 + 0.4 * sf);
            k -= 0.18 * (-((r - 0.72) / 0.05).powi(2)).exp();
            let along = if side % 2 == 1 { x } else { y } as f64;
            let gn = fbm(&grain, along / (1.2 * mold as f64), r as f64 * 7.0 + side as f64 * 13.0, 4.0);
            k *= 1.0 + 0.1 * gn;
            let mut sorted = d_out;
            sorted.sort_by(f32::total_cmp);
            if sorted[1] - sorted[0] < 0.7 {
                k *= 0.7;
            }
            let k = k.max(0.2);
            return premul([mold_rgb[0] * k, mold_rgb[1] * k, mold_rgb[2] * k], 1.0);
        }
        let dw = win_dist(wf, x, y);
        let outside_win = dw.iter().copied().fold(f32::MAX, |a, v| a.min(-v));
        let mut col = ag.apply(mat_rgb, x, y);
        let mut k = g.at(x, y, 0.012);
        if outside_win >= 0.0 && outside_win < bev {
            // The bevel: white core cut at 45 degrees, each side lit differently.
            let side = (0..4).max_by(|&a, &b| (-dw[a]).total_cmp(&(-dw[b]))).unwrap_or(0);
            let lit = [0.9, 0.86, 0.98, 1.0][side];
            col = core_rgb;
            k = lit * (1.0 - 0.12 * smoothstep(0.8, 0.0, outside_win));
        } else {
            // Shadow cast by the molding onto the mat.
            let di = [x - inner[0], y - inner[1], inner[2] - x, inner[3] - y];
            let s = 1.0
                - (1.0 - 0.3 * (-di[1] / (0.07 * matw)).exp())
                    * (1.0 - 0.24 * (-di[0] / (0.07 * matw)).exp())
                    * (1.0 - 0.06 * (-di[2] / (0.05 * matw)).exp())
                    * (1.0 - 0.05 * (-di[3] / (0.05 * matw)).exp());
            k *= 1.0 - s;
        }
        premul([col[0] * k, col[1] * k, col[2] * k], 1.0)
    });
    put_picture(
        out,
        pic,
        c.win,
        |_, _| 1.0,
        |x, y| inner_shadow(wf, x, y, 0.05 * matw + 0.5, [0.24, 0.32, 0.06, 0.04]),
    );
}
