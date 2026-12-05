//! What line work reads from its source: tone (how much ink a spot needs) and
//! orientation (which way lines run to follow the form).
//!
//! Tone is darkness 0..1 sampled on a grid in document units. From a Layer it is one
//! minus the picture's perceived lightness (luma of the sRGB-encoded values over
//! white), the way an engraver judges a value; a Field is read directly as ink
//! coverage. Orientation comes from the structure tensor of the tone: lines run
//! along the image's iso-tone contours, so they wrap around forms the way an
//! engraver's burin does, and settle to a default angle where the image is flat.

use doodla_core::blur::{Edge, gaussian_field};
use doodla_core::op::{Object, Value};
use doodla_core::resample::resample_field;
use doodla_core::{Error, Field, Layer, Rect, Result, par};
use doodla_fields::Flow;
use std::sync::Arc;

/// The largest tone grid along either side.
const MAX_GRID: f64 = 2048.0;

/// Darkness 0..1 on a grid over the work's extent.
#[derive(Clone, Debug)]
pub struct Tone {
    /// The samples.
    pub f: Field,
}

/// How a Layer source maps onto the extent being drawn.
fn placement(src: Rect, ext: Rect) -> impl Fn(f64, f64) -> (f64, f64) {
    let same = (src.x - ext.x).abs() <= 0.005 * ext.w
        && (src.y - ext.y).abs() <= 0.005 * ext.h
        && (src.w - ext.w).abs() <= 0.005 * ext.w
        && (src.h - ext.h).abs() <= 0.005 * ext.h;
    // Anything else is stretched to cover the extent, keeping its proportions.
    let k = if same { 1.0 } else { (src.w / ext.w).min(src.h / ext.h) };
    let (sx, sy) = (src.x + src.w / 2.0, src.y + src.h / 2.0);
    let (ex, ey) = (ext.x + ext.w / 2.0, ext.y + ext.h / 2.0);
    move |x, y| if same { (x, y) } else { (sx + (x - ex) * k, sy + (y - ey) * k) }
}

/// Darkness of a layer's picture over white, on its own pixel grid.
pub fn darkness_of(layer: &Layer) -> Field {
    let mut f = Field::like_layer(layer);
    let w = layer.width;
    par::rows_zip_mut(&mut f.data, w, &layer.data, w * 4, |_, out, px| {
        for (o, p) in out.iter_mut().zip(px.chunks_exact(4)) {
            let bg = 1.0 - p[3].clamp(0.0, 1.0);
            let c = |v: f32| (v + bg).clamp(0.0, 1.0);
            *o = 1.0 - (0.2126 * c(p[0]) + 0.7152 * c(p[1]) + 0.0722 * c(p[2]));
        }
    });
    f
}

/// Grid dimensions for `ext` at about `cell` document units per sample.
pub fn grid_for(ext: Rect, cell: f64) -> (usize, usize) {
    let cell = cell.max(ext.w.max(ext.h) / MAX_GRID).max(1e-9);
    (((ext.w / cell).round() as usize).max(2), ((ext.h / cell).round() as usize).max(2))
}

impl Tone {
    /// Tone from a Layer (its picture) or a Field (ink coverage), sampled every
    /// `cell` document units over `ext`.
    pub fn from_value(v: &Value, ext: Rect, cell: f64, who: &str) -> Result<Tone> {
        match v {
            Value::Layer(l) => Ok(Tone::from_layer(l, ext, cell)),
            Value::Field(f) => Ok(Tone::from_field(f, ext, cell)),
            other => Err(Error::type_(format!(
                "{who}: source must be a Layer (a picture) or a Field (ink coverage 0..1), not {}",
                other.type_name()
            ))),
        }
    }

    /// Tone of a picture.
    pub fn from_layer(layer: &Layer, ext: Rect, cell: f64) -> Tone {
        let mut dark = darkness_of(layer);
        let src = layer.extent();
        let map = placement(src, ext);
        let (gw, gh) = grid_for(ext, cell);
        // Shrink a much finer picture first so sampling does not alias.
        let (a, _) = map(ext.x, ext.y);
        let (b, _) = map(ext.x + ext.w, ext.y);
        let src_px_per_cell = (b - a).abs() / gw as f64 * layer.density;
        if src_px_per_cell > 1.5 {
            let nw = ((layer.width as f64 / src_px_per_cell).round() as usize).max(2);
            let nh = ((layer.height as f64 / src_px_per_cell).round() as usize).max(2);
            dark = resample_field(&dark, nw, nh);
        }
        let mut f = Field::new(gw, gh, ext);
        par::rows_mut(&mut f.data, gw, |j, row| {
            let y = ext.y + (j as f64 + 0.5) * ext.h / gh as f64;
            for (i, o) in row.iter_mut().enumerate() {
                let x = ext.x + (i as f64 + 0.5) * ext.w / gw as f64;
                let (sx, sy) = map(x, y);
                *o = dark.sample(sx, sy).clamp(0.0, 1.0);
            }
        });
        Tone { f }
    }

    /// Tone from a field of ink coverage (read in document coordinates).
    pub fn from_field(src: &Field, ext: Rect, cell: f64) -> Tone {
        let (gw, gh) = grid_for(ext, cell);
        let mut f = Field::new(gw, gh, ext);
        par::rows_mut(&mut f.data, gw, |j, row| {
            let y = ext.y + (j as f64 + 0.5) * ext.h / gh as f64;
            for (i, o) in row.iter_mut().enumerate() {
                let x = ext.x + (i as f64 + 0.5) * ext.w / gw as f64;
                *o = src.sample(x, y).clamp(0.0, 1.0);
            }
        });
        Tone { f }
    }

    /// Document units per sample along x.
    pub fn cell(&self) -> f64 {
        self.f.extent.w / self.f.width as f64
    }

    /// Softens detail finer than `sigma` document units.
    pub fn blur(&mut self, sigma: f64) {
        let s = (sigma / self.cell()) as f32;
        if s > 0.05 {
            gaussian_field(&mut self.f, s, s, Edge::Extend);
        }
    }

    /// Applies a tone curve: `gamma` above 1 lightens, below 1 darkens; `contrast`
    /// steepens around the middle (0 leaves it alone).
    pub fn shape(&mut self, gamma: f64, contrast: f64) {
        let g = gamma.max(1e-3) as f32;
        let c = contrast as f32;
        par::rows_mut(&mut self.f.data, self.f.width, |_, row| {
            for v in row {
                let mut t = v.clamp(0.0, 1.0).powf(g);
                if c != 0.0 {
                    // A sigmoid around 0.5 whose slope there is 1 + 3 * contrast.
                    let k = 1.0 + 3.0 * c.max(-0.3);
                    let x = (t - 0.5) * 2.0;
                    let y = x * k / (1.0 + (k - 1.0) * x.abs());
                    t = (y * 0.5 + 0.5).clamp(0.0, 1.0);
                }
                *v = t;
            }
        });
    }

    /// Darkness at a document position.
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f64 {
        self.f.sample(x, y).clamp(0.0, 1.0) as f64
    }
}

/// Line orientation over the work: an angle at every point, stored as double-angle
/// components so it interpolates without the 180 degree ambiguity.
#[derive(Clone, Debug)]
pub struct Orient {
    c: Arc<Field>,
    s: Arc<Field>,
    rot: f64,
    rc: f64,
    rs: f64,
}

impl Orient {
    /// The same angle everywhere.
    pub fn constant(angle: f64, ext: Rect) -> Orient {
        let c = Field::from_data(1, 1, ext, vec![(2.0 * angle).cos() as f32]);
        let s = Field::from_data(1, 1, ext, vec![(2.0 * angle).sin() as f32]);
        Orient { c: Arc::new(c), s: Arc::new(s), rot: 0.0, rc: 1.0, rs: 0.0 }
    }

    /// Lines along the iso-tone contours of `tone`, smoothed over about `scale`
    /// document units, turning to `fallback` where the tone is flat.
    pub fn from_tone(tone: &Tone, scale: f64, fallback: f64) -> Orient {
        let ext = tone.f.extent;
        // Work on a grid a few samples per smoothing radius.
        let (gw, gh) = grid_for(ext, (scale / 5.0).max(tone.cell()));
        let mut t = if gw < tone.f.width { resample_field(&tone.f, gw, gh) } else { tone.f.clone() };
        let cell = ext.w / t.width as f64;
        let pre = (0.35 * scale / cell) as f32;
        gaussian_field(&mut t, pre, pre, Edge::Extend);
        let (gx, gy) = doodla_fields::flow::gradient(&t);
        let n = t.data.len();
        let mut a = Field::from_data(t.width, t.height, ext, vec![0.0; n]);
        let mut b = a.clone();
        for i in 0..n {
            let (x, y) = (gx.data[i], gy.data[i]);
            a.data[i] = x * x - y * y;
            b.data[i] = 2.0 * x * y;
        }
        let sig = (scale / cell) as f32;
        gaussian_field(&mut a, sig, sig, Edge::Extend);
        gaussian_field(&mut b, sig, sig, Edge::Extend);
        // Energy where the image has structure; flat areas lean to the fallback angle.
        let mean = a.data.iter().zip(&b.data).map(|(x, y)| (x * x + y * y).sqrt() as f64).sum::<f64>() / n as f64;
        let e0 = (0.15 * mean).max(1e-9) as f32;
        let (fc, fs) = ((2.0 * fallback).cos() as f32, (2.0 * fallback).sin() as f32);
        // Lines run across the gradient: the double angle turns by half a turn.
        for i in 0..n {
            a.data[i] = -a.data[i] + e0 * fc;
            b.data[i] = -b.data[i] + e0 * fs;
        }
        Orient { c: Arc::new(a), s: Arc::new(b), rot: 0.0, rc: 1.0, rs: 0.0 }
    }

    /// Lines along a flow (its direction; its strength is ignored).
    pub fn from_flow(flow: &Flow) -> Orient {
        let (fx, fy) = (&flow.x, &flow.y);
        let mut c = (**fx).clone();
        let mut s = (**fy).clone();
        for i in 0..c.data.len() {
            let (x, y) = (fx.data[i], fy.data[i.min(fy.data.len() - 1)]);
            let m = (x * x + y * y).max(1e-20);
            c.data[i] = (x * x - y * y) / m.sqrt();
            s.data[i] = 2.0 * x * y / m.sqrt();
        }
        Orient { c: Arc::new(c), s: Arc::new(s), rot: 0.0, rc: 1.0, rs: 0.0 }
    }

    /// Lines at the angle a field gives (radians) at each point.
    pub fn from_angles(f: &Field) -> Orient {
        let mut c = f.clone();
        let mut s = f.clone();
        for i in 0..f.data.len() {
            c.data[i] = (2.0 * f.data[i]).cos();
            s.data[i] = (2.0 * f.data[i]).sin();
        }
        Orient { c: Arc::new(c), s: Arc::new(s), rot: 0.0, rc: 1.0, rs: 0.0 }
    }

    /// From a `flow=` argument: a Flow object or a Field of angles.
    pub fn from_value(v: &Value, who: &str) -> Result<Option<Orient>> {
        match v {
            Value::None => Ok(None),
            Value::Object(o) => Ok(Some(Orient::from_flow(&flow_of(o)?))),
            Value::Field(f) => Ok(Some(Orient::from_angles(f))),
            other => Err(Error::type_(format!(
                "{who}: flow must be a Flow (from curl_flow, direction_flow, ...) or a Field of angles, not {}",
                other.type_name()
            ))),
        }
    }

    /// The same orientation turned by `angle` radians.
    pub fn rotated(&self, angle: f64) -> Orient {
        let rot = self.rot + angle;
        Orient { c: self.c.clone(), s: self.s.clone(), rot, rc: rot.cos(), rs: rot.sin() }
    }

    /// The line angle at a document position.
    #[inline]
    pub fn angle(&self, x: f64, y: f64) -> f64 {
        let c = self.c.sample(x, y) as f64;
        let s = self.s.sample(x, y) as f64;
        0.5 * s.atan2(c) + self.rot
    }

    /// A unit vector along the lines at a document position.
    #[inline]
    pub fn dir(&self, x: f64, y: f64) -> [f64; 2] {
        let c = self.c.sample(x, y) as f64;
        let s = self.s.sample(x, y) as f64;
        let m = (c * c + s * s).sqrt();
        // Half the double angle, without trigonometry.
        let (hc, hs) = if m > 1e-30 {
            let cn = c / m;
            (((1.0 + cn) * 0.5).max(0.0).sqrt(), ((1.0 - cn) * 0.5).max(0.0).sqrt().copysign(s))
        } else {
            (1.0, 0.0)
        };
        if self.rot == 0.0 { [hc, hs] } else { [hc * self.rc - hs * self.rs, hc * self.rs + hs * self.rc] }
    }
}

fn flow_of(o: &Object) -> Result<Flow> {
    Flow::from_object(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_darkness_reads_over_white() {
        let mut l = Layer::new(4, 4, 1.0);
        l.data.chunks_exact_mut(4).take(8).for_each(|p| p.copy_from_slice(&[0.0, 0.0, 0.0, 1.0]));
        let d = darkness_of(&l);
        assert!((d.data[0] - 1.0).abs() < 1e-6);
        assert!(d.data[15].abs() < 1e-6);
    }

    #[test]
    fn orientation_follows_contours() {
        // A vertical ramp: contours are horizontal lines.
        let ext = Rect::new(0.0, 0.0, 100.0, 100.0);
        let mut f = Field::new(100, 100, ext);
        for j in 0..100 {
            for i in 0..100 {
                f.data[j * 100 + i] = j as f32 / 100.0;
            }
        }
        let o = Orient::from_tone(&Tone { f }, 10.0, 1.0);
        let d = o.dir(50.0, 50.0);
        assert!(d[0].abs() > 0.99, "{d:?}");
    }
}
