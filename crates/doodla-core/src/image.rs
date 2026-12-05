//! Image encoding and decoding in memory (no file access here).

use crate::color::Color;
use crate::error::{Error, Result};
use crate::layer::Layer;

/// PNG export options.
#[derive(Clone, Copy, Debug)]
pub struct PngOptions {
    /// 8 or 16 bits per channel.
    pub bits: u8,
    /// Blue-noise dither on 8-bit export, to stop banding in smooth gradients.
    pub dither: bool,
}

impl Default for PngOptions {
    fn default() -> Self {
        Self { bits: 8, dither: true }
    }
}

/// Side of the tiled blue-noise threshold map.
const BLUE: usize = 64;

/// A 64 x 64 blue-noise threshold map in `[0, 1)`, every level used once, made with
/// the void-and-cluster method on a torus. Built once on first use (a few ms) and
/// identical everywhere: the starting pattern comes from the counter-based rng.
fn blue_noise() -> &'static [f32] {
    static MAP: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        const N: usize = BLUE * BLUE;
        // Toroidal Gaussian kernel by offset.
        let sigma2 = 2.0 * 1.5f32 * 1.5;
        let mut kernel = vec![0.0f32; N];
        for dy in 0..BLUE {
            for dx in 0..BLUE {
                let wx = dx.min(BLUE - dx) as f32;
                let wy = dy.min(BLUE - dy) as f32;
                kernel[dy * BLUE + dx] = (-(wx * wx + wy * wy) / sigma2).exp();
            }
        }
        let toggle = |energy: &mut [f32], p: usize, sign: f32| {
            let (px, py) = (p % BLUE, p / BLUE);
            for y in 0..BLUE {
                let ky = (y + BLUE - py) % BLUE * BLUE;
                let row = &mut energy[y * BLUE..y * BLUE + BLUE];
                for (x, e) in row.iter_mut().enumerate() {
                    *e += sign * kernel[ky + (x + BLUE - px) % BLUE];
                }
            }
        };
        let extreme = |energy: &[f32], on: &[bool], want_on: bool, max: bool| -> usize {
            let mut best = usize::MAX;
            let mut bv = if max { f32::MIN } else { f32::MAX };
            for i in 0..N {
                if on[i] == want_on && ((max && energy[i] > bv) || (!max && energy[i] < bv)) {
                    bv = energy[i];
                    best = i;
                }
            }
            best
        };
        // Initial pattern: about a tenth of the cells, from the deterministic rng.
        let mut on = vec![false; N];
        let mut energy = vec![0.0f32; N];
        let mut count = 0;
        let mut k = 0u64;
        while count < N / 10 {
            let p = (crate::rng::hash2(0x5eed_b10e, k as i64, 0) % N as u64) as usize;
            k += 1;
            if !on[p] {
                on[p] = true;
                toggle(&mut energy, p, 1.0);
                count += 1;
            }
        }
        // Relax: move the tightest cluster into the largest void until stable.
        for _ in 0..N {
            let c = extreme(&energy, &on, true, true);
            on[c] = false;
            toggle(&mut energy, c, -1.0);
            let v = extreme(&energy, &on, false, false);
            on[v] = true;
            toggle(&mut energy, v, 1.0);
            if v == c {
                break;
            }
        }
        let mut rank = vec![0usize; N];
        // Phase 1: rank the initial points by removing tightest clusters.
        {
            let (mut on1, mut e1) = (on.clone(), energy.clone());
            for r in (0..count).rev() {
                let c = extreme(&e1, &on1, true, true);
                on1[c] = false;
                toggle(&mut e1, c, -1.0);
                rank[c] = r;
            }
        }
        // Phase 2: fill the largest voids until the map is full.
        for r in count..N {
            let v = extreme(&energy, &on, false, false);
            on[v] = true;
            toggle(&mut energy, v, 1.0);
            rank[v] = r;
        }
        rank.iter().map(|&r| (r as f32 + 0.5) / N as f32).collect()
    })
}

/// JPEG export options.
#[derive(Clone, Copy, Debug)]
pub struct JpegOptions {
    /// Quality 1..100.
    pub quality: u8,
    /// Color the layer is flattened onto where it is not opaque (JPEG has no alpha).
    pub background: Color,
    /// Blue-noise dither before quantizing to 8 bits.
    pub dither: bool,
}

impl Default for JpegOptions {
    fn default() -> Self {
        Self { quality: 92, background: Color::rgba(1.0, 1.0, 1.0, 1.0), dither: true }
    }
}

/// Encodes a layer as a baseline JPEG (sRGB, flattened onto the background; full
/// color resolution at quality 90 and above, 4:2:0 below).
pub fn encode_jpeg(layer: &Layer, opts: JpegOptions) -> Result<Vec<u8>> {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Err(Error::value("cannot encode an empty layer"));
    }
    if w > 65535 || h > 65535 {
        return Err(Error::value(format!("JPEG is limited to 65535 pixels a side; this layer is {w} x {h}")));
    }
    if !(1..=100).contains(&opts.quality) {
        return Err(Error::value(format!("JPEG quality must be 1..100, got {}", opts.quality)));
    }
    let bg = opts.background.premultiplied();
    let mut raw = vec![0u8; w * h * 3];
    if opts.dither {
        let map = blue_noise();
        crate::par::rows_mut(&mut raw, w * 3, |y, row| {
            let srow = layer.row(y);
            let m0 = &map[((y) & 63) * BLUE..((y) & 63) * BLUE + BLUE];
            let m1 = &map[((y + 37) & 63) * BLUE..((y + 37) & 63) * BLUE + BLUE];
            let m2 = &map[((y + 11) & 63) * BLUE..((y + 11) & 63) * BLUE + BLUE];
            for x in 0..w {
                let p = &srow[x * 4..x * 4 + 4];
                let k = 1.0 - p[3].clamp(0.0, 1.0);
                let r = p[0].mul_add(1.0, bg[0] * k).clamp(0.0, 1.0);
                let g = p[1].mul_add(1.0, bg[1] * k).clamp(0.0, 1.0);
                let b = p[2].mul_add(1.0, bg[2] * k).clamp(0.0, 1.0);
                let o = x * 3;
                row[o] = r.mul_add(255.0, m0[x & 63]).min(255.0) as u8;
                row[o + 1] = g.mul_add(255.0, m1[(x + 19) & 63]).min(255.0) as u8;
                row[o + 2] = b.mul_add(255.0, m2[(x + 41) & 63]).min(255.0) as u8;
            }
        });
    } else {
        crate::par::rows_mut(&mut raw, w * 3, |y, row| {
            let srow = layer.row(y);
            for x in 0..w {
                let p = &srow[x * 4..x * 4 + 4];
                let k = 1.0 - p[3].clamp(0.0, 1.0);
                let r = (p[0] + bg[0] * k).clamp(0.0, 1.0);
                let g = (p[1] + bg[1] * k).clamp(0.0, 1.0);
                let b = (p[2] + bg[2] * k).clamp(0.0, 1.0);
                let o = x * 3;
                row[o] = r.mul_add(255.0, 0.5).min(255.0) as u8;
                row[o + 1] = g.mul_add(255.0, 0.5).min(255.0) as u8;
                row[o + 2] = b.mul_add(255.0, 0.5).min(255.0) as u8;
            }
        });
    }
    let mut out = Vec::with_capacity((w * h) / 2);
    let mut enc = jpeg_encoder::Encoder::new(&mut out, opts.quality);
    enc.set_sampling_factor(if opts.quality >= 90 {
        jpeg_encoder::SamplingFactor::R_4_4_4
    } else {
        jpeg_encoder::SamplingFactor::R_4_2_0
    });
    enc.encode(&raw, w as u16, h as u16, jpeg_encoder::ColorType::Rgb)
        .map_err(|e| Error::io(format!("JPEG encode failed: {e}")))?;
    Ok(out)
}

#[inline(always)]
fn unpremul_rgba(p: &[f32]) -> [f32; 4] {
    let a = p[3];
    if a >= 1.0 {
        [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0), p[2].clamp(0.0, 1.0), 1.0]
    } else if a > 0.0 {
        let inv = 1.0 / a;
        [(p[0] * inv).clamp(0.0, 1.0), (p[1] * inv).clamp(0.0, 1.0), (p[2] * inv).clamp(0.0, 1.0), a]
    } else {
        [0.0; 4]
    }
}

/// Encodes a layer as RGBA PNG (straight alpha, sRGB).
pub fn encode_png(layer: &Layer, opts: PngOptions) -> Result<Vec<u8>> {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Err(Error::value("cannot encode an empty layer"));
    }
    let bits = opts.bits;
    if bits != 8 && bits != 16 {
        return Err(Error::value(format!("PNG bits must be 8 or 16, got {bits}")));
    }
    let bpc = (bits / 8) as usize;
    let mut raw = vec![0u8; w * h * 4 * bpc];
    if bpc == 1 {
        if opts.dither {
            let map = blue_noise();
            crate::par::rows_mut(&mut raw, w * 4, |y, row| {
                let srow = layer.row(y);
                let m0 = &map[((y) & 63) * BLUE..((y) & 63) * BLUE + BLUE];
                let m1 = &map[((y + 37) & 63) * BLUE..((y + 37) & 63) * BLUE + BLUE];
                let m2 = &map[((y + 11) & 63) * BLUE..((y + 11) & 63) * BLUE + BLUE];
                let m3 = &map[((y + 53) & 63) * BLUE..((y + 53) & 63) * BLUE + BLUE];
                for x in 0..w {
                    let o = x * 4;
                    let v = unpremul_rgba(&srow[o..o + 4]);
                    row[o] = v[0].mul_add(255.0, m0[x & 63]).min(255.0) as u8;
                    row[o + 1] = v[1].mul_add(255.0, m1[(x + 19) & 63]).min(255.0) as u8;
                    row[o + 2] = v[2].mul_add(255.0, m2[(x + 41) & 63]).min(255.0) as u8;
                    row[o + 3] = v[3].mul_add(255.0, m3[(x + 29) & 63]).min(255.0) as u8;
                }
            });
        } else {
            crate::par::rows_mut(&mut raw, w * 4, |y, row| {
                let srow = layer.row(y);
                for x in 0..w {
                    let o = x * 4;
                    let v = unpremul_rgba(&srow[o..o + 4]);
                    row[o] = v[0].mul_add(255.0, 0.5).min(255.0) as u8;
                    row[o + 1] = v[1].mul_add(255.0, 0.5).min(255.0) as u8;
                    row[o + 2] = v[2].mul_add(255.0, 0.5).min(255.0) as u8;
                    row[o + 3] = v[3].mul_add(255.0, 0.5).min(255.0) as u8;
                }
            });
        }
    } else {
        crate::par::rows_mut(&mut raw, w * 8, |y, row| {
            let srow = layer.row(y);
            for x in 0..w {
                let o = x * 4;
                let v = unpremul_rgba(&srow[o..o + 4]);
                let bo = x * 8;
                let q0 = v[0].mul_add(65535.0, 0.5) as u16;
                let q1 = v[1].mul_add(65535.0, 0.5) as u16;
                let q2 = v[2].mul_add(65535.0, 0.5) as u16;
                let q3 = v[3].mul_add(65535.0, 0.5) as u16;
                row[bo..bo + 2].copy_from_slice(&q0.to_be_bytes());
                row[bo + 2..bo + 4].copy_from_slice(&q1.to_be_bytes());
                row[bo + 4..bo + 6].copy_from_slice(&q2.to_be_bytes());
                row[bo + 6..bo + 8].copy_from_slice(&q3.to_be_bytes());
            }
        });
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    {
        let mut enc = png::Encoder::new(&mut out, w as u32, h as u32);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(if bpc == 1 { png::BitDepth::Eight } else { png::BitDepth::Sixteen });
        enc.set_compression(png::Compression::Fast);
        enc.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut wr = enc.write_header().map_err(|e| Error::io(format!("PNG encode failed: {e}")))?;
        wr.write_image_data(&raw).map_err(|e| Error::io(format!("PNG encode failed: {e}")))?;
        wr.finish().map_err(|e| Error::io(format!("PNG encode failed: {e}")))?;
    }
    Ok(out)
}

/// Decodes PNG or JPEG bytes into a layer at the given density.
pub fn decode(bytes: &[u8], density: f64) -> Result<Layer> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        decode_png(bytes, density)
    } else if bytes.starts_with(&[0xff, 0xd8]) {
        decode_jpeg(bytes, density)
    } else {
        Err(Error::io("unrecognized image format; doodla reads PNG and JPEG"))
    }
}

/// Decodes a PNG of any color type and 8 or 16 bits.
pub fn decode_png(bytes: &[u8], density: f64) -> Result<Layer> {
    let err = |e: png::DecodingError| Error::io(format!("PNG decode failed: {e}"));
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND);
    let mut reader = dec.read_info().map_err(err)?;
    let size = reader.output_buffer_size().ok_or_else(|| Error::io("PNG too large"))?;
    let mut buf = vec![0u8; size];
    let info = reader.next_frame(&mut buf).map_err(err)?;
    let (w, h) = (info.width as usize, info.height as usize);
    let ch = info.color_type.samples();
    let sixteen = info.bit_depth == png::BitDepth::Sixteen;
    let line_bytes = info.line_size;
    let mut layer = Layer::new(w, h, density);
    if !sixteen {
        const INV255: f32 = 1.0 / 255.0;
        match ch {
            4 => crate::par::rows_mut(&mut layer.data, w * 4, |y, row| {
                let s = &buf[y * line_bytes..y * line_bytes + w * 4];
                for x in 0..w {
                    let o = x * 4;
                    let a = s[o + 3] as f32 * INV255;
                    let k = a * INV255;
                    row[o] = s[o] as f32 * k;
                    row[o + 1] = s[o + 1] as f32 * k;
                    row[o + 2] = s[o + 2] as f32 * k;
                    row[o + 3] = a;
                }
            }),
            3 => crate::par::rows_mut(&mut layer.data, w * 4, |y, row| {
                let s = &buf[y * line_bytes..y * line_bytes + w * 3];
                for x in 0..w {
                    let so = x * 3;
                    let o = x * 4;
                    row[o] = s[so] as f32 * INV255;
                    row[o + 1] = s[so + 1] as f32 * INV255;
                    row[o + 2] = s[so + 2] as f32 * INV255;
                    row[o + 3] = 1.0;
                }
            }),
            2 => crate::par::rows_mut(&mut layer.data, w * 4, |y, row| {
                let s = &buf[y * line_bytes..y * line_bytes + w * 2];
                for x in 0..w {
                    let so = x * 2;
                    let o = x * 4;
                    let a = s[so + 1] as f32 * INV255;
                    let g = s[so] as f32 * (a * INV255);
                    row[o] = g;
                    row[o + 1] = g;
                    row[o + 2] = g;
                    row[o + 3] = a;
                }
            }),
            _ => crate::par::rows_mut(&mut layer.data, w * 4, |y, row| {
                let s = &buf[y * line_bytes..y * line_bytes + w];
                for x in 0..w {
                    let o = x * 4;
                    let g = s[x] as f32 * INV255;
                    row[o] = g;
                    row[o + 1] = g;
                    row[o + 2] = g;
                    row[o + 3] = 1.0;
                }
            }),
        }
    } else {
        const INV65535: f32 = 1.0 / 65535.0;
        let get16 = |s: &[u8], i: usize| u16::from_be_bytes([s[i], s[i + 1]]) as f32;
        match ch {
            4 => crate::par::rows_mut(&mut layer.data, w * 4, |y, row| {
                let s = &buf[y * line_bytes..y * line_bytes + w * 8];
                for x in 0..w {
                    let so = x * 8;
                    let o = x * 4;
                    let a = get16(s, so + 6) * INV65535;
                    let k = a * INV65535;
                    row[o] = get16(s, so) * k;
                    row[o + 1] = get16(s, so + 2) * k;
                    row[o + 2] = get16(s, so + 4) * k;
                    row[o + 3] = a;
                }
            }),
            3 => crate::par::rows_mut(&mut layer.data, w * 4, |y, row| {
                let s = &buf[y * line_bytes..y * line_bytes + w * 6];
                for x in 0..w {
                    let so = x * 6;
                    let o = x * 4;
                    row[o] = get16(s, so) * INV65535;
                    row[o + 1] = get16(s, so + 2) * INV65535;
                    row[o + 2] = get16(s, so + 4) * INV65535;
                    row[o + 3] = 1.0;
                }
            }),
            2 => crate::par::rows_mut(&mut layer.data, w * 4, |y, row| {
                let s = &buf[y * line_bytes..y * line_bytes + w * 4];
                for x in 0..w {
                    let so = x * 4;
                    let o = x * 4;
                    let a = get16(s, so + 2) * INV65535;
                    let g = get16(s, so) * (a * INV65535);
                    row[o] = g;
                    row[o + 1] = g;
                    row[o + 2] = g;
                    row[o + 3] = a;
                }
            }),
            _ => crate::par::rows_mut(&mut layer.data, w * 4, |y, row| {
                let s = &buf[y * line_bytes..y * line_bytes + w * 2];
                for x in 0..w {
                    let o = x * 4;
                    let g = get16(s, x * 2) * INV65535;
                    row[o] = g;
                    row[o + 1] = g;
                    row[o + 2] = g;
                    row[o + 3] = 1.0;
                }
            }),
        }
    }
    Ok(layer)
}

/// Decodes a baseline or progressive JPEG.
pub fn decode_jpeg(bytes: &[u8], density: f64) -> Result<Layer> {
    use zune_core::bytestream::ZCursor;
    use zune_core::colorspace::ColorSpace;
    use zune_core::options::DecoderOptions;
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), opts);
    let px = dec.decode().map_err(|e| Error::io(format!("JPEG decode failed: {e:?}")))?;
    let info = dec.info().ok_or_else(|| Error::io("JPEG has no header"))?;
    let (w, h) = (info.width as usize, info.height as usize);
    if px.len() < w * h * 4 {
        return Err(Error::io("JPEG decode returned too few pixels"));
    }
    const INV255: f32 = 1.0 / 255.0;
    let mut layer = Layer::new(w, h, density);
    crate::par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let s = &px[y * w * 4..(y + 1) * w * 4];
        for (dst, &src) in row.iter_mut().zip(s) {
            *dst = src as f32 * INV255;
        }
        // Guarantee opaque alpha = 1.0 regardless of decoder alpha fill.
        for p in row.chunks_exact_mut(4) {
            p[3] = 1.0;
        }
    });
    Ok(layer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_round_trip_8_and_16() {
        let mut l = Layer::new(17, 9, 1.0);
        for y in 0..9 {
            for x in 0..17 {
                l.set_pixel(x, y, Color::rgba(x as f32 / 16.0, y as f32 / 8.0, 0.3, 0.75).premultiplied());
            }
        }
        let b16 = encode_png(&l, PngOptions { bits: 16, dither: false }).unwrap();
        let d = decode(&b16, 1.0).unwrap();
        for (a, b) in d.data.iter().zip(&l.data) {
            assert!((a - b).abs() < 1e-4);
        }
        let b8 = encode_png(&l, PngOptions::default()).unwrap();
        let d = decode(&b8, 2.0).unwrap();
        assert_eq!((d.width, d.height, d.density), (17, 9, 2.0));
        for (a, b) in d.data.iter().zip(&l.data) {
            assert!((a - b).abs() < 1.5 / 255.0);
        }
    }

    #[test]
    fn blue_noise_uses_every_level_once_and_is_high_frequency() {
        let map = blue_noise();
        let mut seen = vec![false; BLUE * BLUE];
        for &t in map {
            let i = (t * (BLUE * BLUE) as f32) as usize;
            assert!(!seen[i]);
            seen[i] = true;
        }
        // Blue noise: neighbors are anti-correlated, unlike white noise (about 0).
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for y in 0..BLUE {
            for x in 0..BLUE {
                let a = map[y * BLUE + x] as f64 - 0.5;
                let b = map[y * BLUE + (x + 1) % BLUE] as f64 - 0.5;
                num += a * b;
                den += a * a;
            }
        }
        assert!(num / den < -0.2, "neighbor correlation {}", num / den);
    }

    #[test]
    fn jpeg_round_trip() {
        let mut l = Layer::new(40, 24, 1.0);
        for y in 0..24 {
            for x in 0..40 {
                l.set_pixel(x, y, Color::rgba(x as f32 / 39.0, 0.5, y as f32 / 23.0, 1.0).premultiplied());
            }
        }
        l.set_pixel(0, 0, [0.0; 4]);
        let bytes = encode_jpeg(&l, JpegOptions::default()).unwrap();
        let d = decode(&bytes, 1.0).unwrap();
        assert_eq!((d.width, d.height), (40, 24));
        assert!(d.pixel(0, 0)[0] > 0.8, "transparent flattens onto white");
        let mut err = 0.0f32;
        for y in 4..24 {
            for x in 4..40 {
                for c in 0..3 {
                    err = err.max((d.pixel(x, y)[c] - l.pixel(x, y)[c]).abs());
                }
            }
        }
        assert!(err < 0.06, "max error {err}");
        assert!(encode_jpeg(&l, JpegOptions { quality: 0, ..Default::default() }).is_err());
    }

    #[test]
    fn dither_breaks_up_banding() {
        // A very shallow ramp: without dither, long runs of equal values.
        let mut l = Layer::new(256, 4, 1.0);
        for y in 0..4 {
            for x in 0..256 {
                let v = 0.4 + x as f32 / 256.0 * (4.0 / 255.0);
                l.set_pixel(x, y, [v, v, v, 1.0]);
            }
        }
        let plain = decode(&encode_png(&l, PngOptions { bits: 8, dither: false }).unwrap(), 1.0).unwrap();
        let dith = decode(&encode_png(&l, PngOptions::default()).unwrap(), 1.0).unwrap();
        let runs = |d: &Layer| (1..256).filter(|&x| d.pixel(x, 1)[0] != d.pixel(x - 1, 1)[0]).count();
        assert!(runs(&dith) > 4 * runs(&plain));
        // The mean is kept.
        let mean = |d: &Layer| (0..256).map(|x| d.pixel(x, 1)[0]).sum::<f32>() / 256.0;
        assert!((mean(&dith) - mean(&l)).abs() < 0.5 / 255.0);
    }
}
