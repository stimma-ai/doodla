//! Color from pictures: palettes clustered in OKLab, with roles.
//!
//! Matching a picture to another or to a palette, duotone and tritone are the filters
//! family's `match_color`, `duotone` and `tritone`; the palette's colors feed them.

use doodla_core::color::{Oklab, linear_to_oklab, linear_to_srgb_fast, oklab_to_linear, srgb_to_linear_fast};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::{Error, Layer, Result, par, rng};

/// One clustered color.
#[derive(Clone, Copy, Debug)]
pub struct Swatch {
    /// The color in OKLab.
    pub lab: Oklab,
    /// Share of the picture, 0..1.
    pub weight: f32,
}

#[inline]
fn lab_of(r: f32, g: f32, b: f32) -> Oklab {
    linear_to_oklab(srgb_to_linear_fast(r), srgb_to_linear_fast(g), srgb_to_linear_fast(b))
}

#[inline]
fn rgb_of(c: Oklab) -> [f32; 3] {
    let [r, g, b] = oklab_to_linear(c);
    [linear_to_srgb_fast(r.max(0.0)), linear_to_srgb_fast(g.max(0.0)), linear_to_srgb_fast(b.max(0.0))]
}

#[inline]
fn dist2(a: Oklab, b: Oklab) -> f32 {
    let (dl, da, db) = (a.l - b.l, a.a - b.a, a.b - b.b);
    dl * dl + da * da + db * db
}

/// Samples of the picture in OKLab with their alpha, one per cell of a grid of at most
/// about `max` cells, at a hashed position inside each cell (so stripes or checks that
/// line up with the grid are still sampled fairly).
pub fn samples(l: &Layer, max: usize) -> Vec<(Oklab, f32)> {
    let n = l.width * l.height;
    let step = ((n as f64 / max as f64).sqrt().ceil() as usize).max(1);
    let ys: Vec<usize> = (0..l.height).step_by(step).collect();
    let rows: Vec<Vec<(Oklab, f32)>> = par::map(ys.len(), |j| {
        let y0 = ys[j];
        let mut out = Vec::new();
        let mut x0 = 0;
        while x0 < l.width {
            let hsh = rng::hash2(0x9a1e77e, x0 as i64, y0 as i64);
            let x = (x0 + (hsh % step as u64) as usize).min(l.width - 1);
            let y = (y0 + ((hsh >> 32) % step as u64) as usize).min(l.height - 1);
            x0 += step;
            let p = l.pixel(x, y);
            if p[3] > 0.05 {
                let inv = 1.0 / p[3];
                out.push((lab_of(p[0] * inv, p[1] * inv, p[2] * inv), p[3].min(1.0)));
            }
        }
        out
    });
    rows.into_iter().flatten().collect()
}

/// Weighted k-means of `pts` (color, weight) into `k` centers, seeded by weighted
/// farthest-point picks from the heaviest point. Returns the centers and their weights.
fn kmeans(pts: &[(Oklab, f32)], k: usize) -> Vec<(Oklab, f32)> {
    let k = k.min(pts.len()).max(1);
    let first = pts.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|p| p.0).unwrap_or(pts[0].0);
    let mut centers: Vec<Oklab> = vec![first];
    let mut near = vec![f32::MAX; pts.len()];
    while centers.len() < k {
        let last = centers[centers.len() - 1];
        for (n, p) in near.iter_mut().zip(pts) {
            *n = n.min(dist2(p.0, last));
        }
        let (i, _) = pts
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.1.sqrt() * near[i]))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.0));
        centers.push(pts[i].0);
    }
    let mut assign = vec![0usize; pts.len()];
    for _ in 0..30 {
        let mut changed = false;
        for (i, p) in pts.iter().enumerate() {
            let mut best = (f32::MAX, 0);
            for (j, &c) in centers.iter().enumerate() {
                let d = dist2(p.0, c);
                if d < best.0 {
                    best = (d, j);
                }
            }
            changed |= assign[i] != best.1;
            assign[i] = best.1;
        }
        let mut acc = vec![[0.0f64; 4]; k];
        for (i, p) in pts.iter().enumerate() {
            let a = &mut acc[assign[i]];
            let w = p.1 as f64;
            a[0] += p.0.l as f64 * w;
            a[1] += p.0.a as f64 * w;
            a[2] += p.0.b as f64 * w;
            a[3] += w;
        }
        for (c, a) in centers.iter_mut().zip(&acc) {
            if a[3] > 0.0 {
                *c = Oklab { l: (a[0] / a[3]) as f32, a: (a[1] / a[3]) as f32, b: (a[2] / a[3]) as f32 };
            }
        }
        if !changed {
            break;
        }
    }
    let mut weights = vec![0.0f32; k];
    for (i, p) in pts.iter().enumerate() {
        weights[assign[i]] += p.1;
    }
    centers.into_iter().zip(weights).filter(|c| c.1 > 0.0).collect()
}

/// Squared difference for telling palette colors apart: hue and chroma count double,
/// since two shades of one color read as one palette entry.
#[inline]
fn distinct2(a: Oklab, b: Oklab) -> f32 {
    let (dl, da, db) = (a.l - b.l, a.a - b.a, a.b - b.b);
    dl * dl + 4.0 * (da * da + db * db)
}

#[inline]
fn chroma(c: Oklab) -> f32 {
    c.a.hypot(c.b)
}

/// Clusters samples into `k` swatches in OKLab. The picture is first split into about
/// twice as many fine clusters; the `k` kept are chosen to be both common and
/// distinct, with vivid colors favored, so a small blue scarf on a dark ground still
/// earns a swatch. Each swatch's weight is the share of the picture nearest to it.
pub fn cluster(samples: &[(Oklab, f32)], k: usize) -> Vec<Swatch> {
    // Histogram: 32 lightness by 32 x 32 opponent bins, each kept as its mean color.
    const NL: usize = 32;
    const NA: usize = 32;
    let mut bins: std::collections::BTreeMap<usize, [f64; 4]> = Default::default();
    for &(c, a) in samples {
        let li = (c.l.clamp(0.0, 0.9999) * NL as f32) as usize;
        let ai = (((c.a + 0.4) / 0.8).clamp(0.0, 0.9999) * NA as f32) as usize;
        let bi = (((c.b + 0.4) / 0.8).clamp(0.0, 0.9999) * NA as f32) as usize;
        let e = bins.entry((li * NA + ai) * NA + bi).or_default();
        let w = a as f64;
        e[0] += c.l as f64 * w;
        e[1] += c.a as f64 * w;
        e[2] += c.b as f64 * w;
        e[3] += w;
    }
    let pts: Vec<(Oklab, f32)> = bins
        .values()
        .filter(|e| e[3] > 0.0)
        .map(|e| (Oklab { l: (e[0] / e[3]) as f32, a: (e[1] / e[3]) as f32, b: (e[2] / e[3]) as f32 }, e[3] as f32))
        .collect();
    let total: f32 = pts.iter().map(|p| p.1).sum();
    if pts.is_empty() || total <= 0.0 {
        return Vec::new();
    }
    let k = k.max(1);
    let fine = kmeans(&pts, (3 * k).max(16));
    // Keep the heaviest, then greedily the cluster that is common, vivid and far from
    // everything kept so far.
    let mut kept: Vec<usize> = Vec::with_capacity(k);
    let heaviest = (0..fine.len()).max_by(|&a, &b| fine[a].1.total_cmp(&fine[b].1)).unwrap_or(0);
    kept.push(heaviest);
    while kept.len() < k.min(fine.len()) {
        let score = |i: usize| {
            let d = kept.iter().map(|&j| distinct2(fine[i].0, fine[j].0)).fold(f32::MAX, f32::min).sqrt();
            (fine[i].1 / total).powf(0.35) * (0.4 + 6.0 * chroma(fine[i].0)) * d
        };
        let next = (0..fine.len()).filter(|i| !kept.contains(i)).max_by(|&a, &b| score(a).total_cmp(&score(b)));
        match next {
            Some(i) => kept.push(i),
            None => break,
        }
    }
    // Weights: the share of the picture nearest to each kept color.
    let mut weights = vec![0.0f32; kept.len()];
    for p in &pts {
        let j = (0..kept.len())
            .min_by(|&a, &b| dist2(p.0, fine[kept[a]].0).total_cmp(&dist2(p.0, fine[kept[b]].0)))
            .unwrap_or(0);
        weights[j] += p.1;
    }
    let mut out: Vec<Swatch> =
        kept.iter().zip(&weights).map(|(&i, &w)| Swatch { lab: fine[i].0, weight: w / total }).collect();
    out.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    out
}

/// `#rrggbb` for an OKLab color.
pub fn hex(c: Oklab) -> String {
    let [r, g, b] = rgb_of(c);
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", q(r), q(g), q(b))
}

/// Picks the lightest, darkest and accent swatches (indices into `s`).
pub fn roles(s: &[Swatch]) -> (usize, usize, usize) {
    let lightest = (0..s.len()).max_by(|&a, &b| s[a].lab.l.total_cmp(&s[b].lab.l)).unwrap_or(0);
    let darkest = (0..s.len()).min_by(|&a, &b| s[a].lab.l.total_cmp(&s[b].lab.l)).unwrap_or(0);
    // The accent stands out from the picture's overall cast: the swatch farthest in
    // hue and chroma from the weighted mean color, a little favored when common.
    let tw: f32 = s.iter().map(|c| c.weight).sum::<f32>().max(1e-6);
    let ma = s.iter().map(|c| c.lab.a * c.weight).sum::<f32>() / tw;
    let mb = s.iter().map(|c| c.lab.b * c.weight).sum::<f32>() / tw;
    let score = |i: usize| (s[i].lab.a - ma).hypot(s[i].lab.b - mb) * s[i].weight.max(1e-4).powf(0.2);
    let accent = (0..s.len())
        .filter(|&i| s.len() < 3 || (i != lightest && i != darkest))
        .max_by(|&a, &b| score(a).total_cmp(&score(b)))
        .unwrap_or(0);
    (lightest, darkest, accent)
}

/// The palette op.
pub const PALETTE: OpSpec = OpSpec {
    name: "palette",
    family: "imagekit",
    kind: OpKind::Constructor,
    doc: "The dominant colors of a picture, clustered in OKLab. Returns a dict: 'colors' (hex strings, most \
          common first), 'weights' (share of the picture), and the roles 'lightest', 'darkest' and 'accent' \
          (the color that stands out most from the picture's overall cast). Every entry is a color argument, so \
          other elements can match the picture. Examples, with `pal = dd.palette(photo)`: type in its accent, \
          `p.fill(pal['accent']); p.text('Hello', 40, 80)`; a background from its own colors, \
          `p.background(p.linear_gradient(0, 0, 0, p.height, [pal['lightest'], pal['colors'][1]]))`; another \
          picture graded to it, `other.match_color(palette=pal['colors'])`; a duotone in its colors, \
          `photo.duotone(dark_color=pal['darkest'], light_color=pal['lightest'])`.",
    params: &[
        ParamSpec::layer("image").required().doc("The picture to read colors from."),
        ParamSpec::int("n", 5).range(1.0, 16.0).sweep(2.0, 8.0).doc("How many colors."),
    ],
    run: palette_op,
};

fn palette_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let img = p.layer("image").ok_or_else(|| Error::type_("palette: image is required"))?;
    let n = p.i("n").clamp(1, 16) as usize;
    let s = cluster(&samples(img, 16384), n);
    if s.is_empty() {
        return Err(Error::value("palette: the image is fully transparent"));
    }
    let (li, di, ai) = roles(&s);
    Ok(Value::Dict(vec![
        ("colors".into(), Value::List(s.iter().map(|c| Value::Str(hex(c.lab))).collect())),
        ("weights".into(), Value::List(s.iter().map(|c| Value::Float(c.weight as f64)).collect())),
        ("lightest".into(), Value::Str(hex(s[li].lab))),
        ("darkest".into(), Value::Str(hex(s[di].lab))),
        ("accent".into(), Value::Str(hex(s[ai].lab))),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Color;

    #[test]
    fn palette_finds_two_colors_and_roles() {
        let mut l = Layer::new(64, 64, 1.0);
        for y in 0..64 {
            for x in 0..64 {
                let c = if x < 40 {
                    [0.9, 0.9, 0.85, 1.0]
                } else if y < 32 {
                    [0.1, 0.1, 0.12, 1.0]
                } else {
                    [0.9, 0.2, 0.1, 1.0]
                };
                l.set_pixel(x, y, c);
            }
        }
        let s = cluster(&samples(&l, 4096), 3);
        assert_eq!(s.len(), 3);
        assert!(s[0].weight > 0.55);
        let (li, di, ai) = roles(&s);
        assert!(s[li].lab.l > 0.85 && s[di].lab.l < 0.3);
        assert!(s[ai].lab.a > 0.1, "accent should be the red");
        assert_eq!(hex(Color::rgb(1.0, 0.0, 0.0).to_oklab()), "#ff0000");
    }
}
