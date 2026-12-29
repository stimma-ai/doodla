//! Image encoding and decoding in memory (no file access here).

use crate::color::Color;
use crate::error::{Error, Result};
use crate::layer::Layer;
use crate::simd::MulAdd;

/// PNG export options.
#[derive(Clone, Copy, Debug)]
pub struct PngOptions {
    /// 8 or 16 bits per channel.
    pub bits: u8,
    /// Blue-noise dither on 8-bit export, to stop banding in smooth gradients.
    pub dither: bool,
    /// Physical resolution in pixels per inch, written as a `pHYs` chunk (in pixels
    /// per meter, as PNG stores it). None writes no physical size.
    pub dpi: Option<f64>,
}

impl Default for PngOptions {
    fn default() -> Self {
        Self { bits: 8, dither: true, dpi: None }
    }
}

/// Pixels per meter for a resolution in pixels per inch, as PNG stores it; None for
/// a resolution that is not a positive finite number.
pub fn dpi_to_ppm(dpi: f64) -> Option<u32> {
    let ppm = (dpi / 0.0254).round();
    (dpi.is_finite() && dpi > 0.0 && ppm >= 1.0 && ppm <= u32::MAX as f64).then_some(ppm as u32)
}

/// Side of the tiled blue-noise threshold map.
const BLUE: usize = 64;

/// A 64 x 64 blue-noise threshold map in `[0, 1)`, every level used once, made with
/// the void-and-cluster method on a torus. Built once on first use (a few ms) and
/// identical everywhere: the starting pattern comes from the counter-based rng.
pub fn blue_noise() -> &'static [f32] {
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
    /// Physical resolution in pixels per inch, written in the JFIF header (rounded to
    /// a whole number). None leaves the header's density unspecified.
    pub dpi: Option<f64>,
}

impl Default for JpegOptions {
    fn default() -> Self {
        Self { quality: 92, background: Color::rgba(1.0, 1.0, 1.0, 1.0), dither: true, dpi: None }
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
        let (ox, oy) = dither_offset(layer);
        crate::par::rows_mut(&mut raw, w * 3, |y, row| {
            let srow = layer.row(y);
            let my = y + oy;
            let m0 = &map[((my) & 63) * BLUE..((my) & 63) * BLUE + BLUE];
            let m1 = &map[((my + 37) & 63) * BLUE..((my + 37) & 63) * BLUE + BLUE];
            let m2 = &map[((my + 11) & 63) * BLUE..((my + 11) & 63) * BLUE + BLUE];
            for x in 0..w {
                let p = &srow[x * 4..x * 4 + 4];
                let k = 1.0 - p[3].clamp(0.0, 1.0);
                let r = p[0].madd(1.0, bg[0] * k).clamp(0.0, 1.0);
                let g = p[1].madd(1.0, bg[1] * k).clamp(0.0, 1.0);
                let b = p[2].madd(1.0, bg[2] * k).clamp(0.0, 1.0);
                let o = x * 3;
                let mx = x + ox;
                row[o] = r.madd(255.0, m0[mx & 63]).min(255.0) as u8;
                row[o + 1] = g.madd(255.0, m1[(mx + 19) & 63]).min(255.0) as u8;
                row[o + 2] = b.madd(255.0, m2[(mx + 41) & 63]).min(255.0) as u8;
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
                row[o] = r.madd(255.0, 0.5).min(255.0) as u8;
                row[o + 1] = g.madd(255.0, 0.5).min(255.0) as u8;
                row[o + 2] = b.madd(255.0, 0.5).min(255.0) as u8;
            }
        });
    }
    let mut out = Vec::with_capacity((w * h) / 2);
    let mut enc = jpeg_encoder::Encoder::new(&mut out, opts.quality);
    if let Some(dpi) = opts.dpi.filter(|d| d.is_finite() && *d >= 0.5) {
        let d = dpi.round().min(u16::MAX as f64) as u16;
        enc.set_density(jpeg_encoder::PixelDensity::dpi(d));
    }
    enc.set_sampling_factor(if opts.quality >= 90 {
        jpeg_encoder::SamplingFactor::R_4_4_4
    } else {
        jpeg_encoder::SamplingFactor::R_4_2_0
    });
    enc.encode(&raw, w as u16, h as u16, jpeg_encoder::ColorType::Rgb)
        .map_err(|e| Error::io(format!("JPEG encode failed: {e}")))?;
    Ok(out)
}

/// Where the layer's first pixel falls in the document's pixel grid, modulo the dither
/// map, so a region exported on its own dithers exactly like the same area of the
/// full image.
fn dither_offset(layer: &Layer) -> (usize, usize) {
    let at = |o: f64| {
        let p = (o * layer.density).round();
        if p.is_finite() { (p.rem_euclid(BLUE as f64)) as usize } else { 0 }
    };
    (at(layer.origin.0), at(layer.origin.1))
}

#[inline(always)]
fn unpremul_rgba(p: &[f32]) -> [f32; 4] {
    let a = p[3];
    if a >= 1.0 {
        [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0), p[2].clamp(0.0, 1.0), 1.0]
    } else if a > 0.0 {
        [(p[0] / a).clamp(0.0, 1.0), (p[1] / a).clamp(0.0, 1.0), (p[2] / a).clamp(0.0, 1.0), a]
    } else {
        [0.0; 4]
    }
}

#[inline(always)]
fn clamped_rgba(p: &[f32]) -> [f32; 4] {
    let c = |v: f32| if v <= 0.0 || v.is_nan() { 0.0 } else { v.min(1.0) };
    [c(p[0]), c(p[1]), c(p[2]), c(p[3])]
}

/// Writes a layer's pixels as packed 8-bit sRGB RGBA into `dst` (`width * height * 4`
/// bytes), straight alpha unless `premultiplied` is true, optionally blue-noise
/// dithered.
pub fn write_rgba_u8(layer: &Layer, dst: &mut [u8], premultiplied: bool, dither: bool) -> Result<()> {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Err(Error::value("cannot encode an empty layer"));
    }
    let expected = w * h * 4;
    if dst.len() != expected {
        return Err(Error::value(format!("RGBA buffer length mismatch: expected {expected}, got {}", dst.len())));
    }
    let (y0, y1) = layer.dirty_row_range();
    let row_bytes = w * 4;
    if y0 > 0 {
        dst[..y0 * row_bytes].fill(0);
    }
    if y1 < h {
        dst[y1 * row_bytes..].fill(0);
    }
    if y0 >= y1 {
        return Ok(());
    }
    if !dither {
        crate::par::rows_mut(&mut dst[y0 * row_bytes..y1 * row_bytes], row_bytes, |ry, row| {
            crate::simd::rgba_f32_to_u8_row(layer.row(y0 + ry), row, premultiplied);
        });
    } else {
        let map = blue_noise();
        let (ox, oy) = dither_offset(layer);
        crate::par::rows_mut(&mut dst[y0 * row_bytes..y1 * row_bytes], row_bytes, |ry, row| {
            let srow = layer.row(y0 + ry);
            let y = y0 + ry + oy;
            let m0 = &map[((y) & 63) * BLUE..((y) & 63) * BLUE + BLUE];
            let m1 = &map[((y + 37) & 63) * BLUE..((y + 37) & 63) * BLUE + BLUE];
            let m2 = &map[((y + 11) & 63) * BLUE..((y + 11) & 63) * BLUE + BLUE];
            let m3 = &map[((y + 53) & 63) * BLUE..((y + 53) & 63) * BLUE + BLUE];
            for x in 0..w {
                let o = x * 4;
                let v = if premultiplied { clamped_rgba(&srow[o..o + 4]) } else { unpremul_rgba(&srow[o..o + 4]) };
                let mx = x + ox;
                row[o] = v[0].madd(255.0, m0[mx & 63]).min(255.0) as u8;
                row[o + 1] = v[1].madd(255.0, m1[(mx + 19) & 63]).min(255.0) as u8;
                row[o + 2] = v[2].madd(255.0, m2[(mx + 41) & 63]).min(255.0) as u8;
                row[o + 3] = v[3].madd(255.0, m3[(mx + 29) & 63]).min(255.0) as u8;
            }
        });
    }
    Ok(())
}

/// Encodes a layer as packed 8-bit sRGB RGBA bytes (`width * height * 4` bytes).
pub fn encode_rgba_u8(layer: &Layer, premultiplied: bool, dither: bool) -> Result<Vec<u8>> {
    let mut out = vec![0u8; layer.width * layer.height * 4];
    write_rgba_u8(layer, &mut out, premultiplied, dither)?;
    Ok(out)
}

/// Like [`write_rgba_u8`], and clears `layer` to transparent black in the same pass
/// (zeroing only non-zero blocks while hot in cache), leaving `layer` ready to reuse
/// for the next frame with zero extra clear pass.
pub fn write_rgba_u8_and_clear(layer: &mut Layer, dst: &mut [u8], premultiplied: bool, dither: bool) -> Result<()> {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Err(Error::value("cannot encode an empty layer"));
    }
    let expected = w * h * 4;
    if dst.len() != expected {
        return Err(Error::value(format!("RGBA buffer length mismatch: expected {expected}, got {}", dst.len())));
    }
    let (y0, y1) = layer.dirty_row_range();
    let row_bytes = w * 4;
    if y0 > 0 {
        dst[..y0 * row_bytes].fill(0);
    }
    if y1 < h {
        dst[y1 * row_bytes..].fill(0);
    }
    if y0 < y1 {
        let (ox, oy) = if dither { dither_offset(layer) } else { (0, 0) };
        let src_slice = &mut layer.data[y0 * row_bytes..y1 * row_bytes];
        let dst_slice = &mut dst[y0 * row_bytes..y1 * row_bytes];
        if !dither {
            crate::par::rows_zip_mut_both(src_slice, row_bytes, dst_slice, row_bytes, |_, srow, drow| {
                crate::simd::rgba_f32_to_u8_and_clear_row(srow, drow, premultiplied);
            });
        } else {
            let map = blue_noise();
            crate::par::rows_zip_mut_both(src_slice, row_bytes, dst_slice, row_bytes, |ry, srow, drow| {
                let y = y0 + ry + oy;
                let m0 = &map[((y) & 63) * BLUE..((y) & 63) * BLUE + BLUE];
                let m1 = &map[((y + 37) & 63) * BLUE..((y + 37) & 63) * BLUE + BLUE];
                let m2 = &map[((y + 11) & 63) * BLUE..((y + 11) & 63) * BLUE + BLUE];
                let m3 = &map[((y + 53) & 63) * BLUE..((y + 53) & 63) * BLUE + BLUE];
                for x in 0..w {
                    let o = x * 4;
                    let px = &mut srow[o..o + 4];
                    if px[0] == 0.0 && px[1] == 0.0 && px[2] == 0.0 && px[3] == 0.0 {
                        drow[o..o + 4].copy_from_slice(&[0; 4]);
                        continue;
                    }
                    let v = if premultiplied { clamped_rgba(px) } else { unpremul_rgba(px) };
                    px.copy_from_slice(&[0.0; 4]);
                    let mx = x + ox;
                    drow[o] = v[0].madd(255.0, m0[mx & 63]).min(255.0) as u8;
                    drow[o + 1] = v[1].madd(255.0, m1[(mx + 19) & 63]).min(255.0) as u8;
                    drow[o + 2] = v[2].madd(255.0, m2[(mx + 41) & 63]).min(255.0) as u8;
                    drow[o + 3] = v[3].madd(255.0, m3[(mx + 29) & 63]).min(255.0) as u8;
                }
            });
        }
    }
    layer.set_dirty_rows(0, 0);
    Ok(())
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
        write_rgba_u8(layer, &mut raw, false, opts.dither)?;
    } else {
        crate::par::rows_mut(&mut raw, w * 8, |y, row| {
            let srow = layer.row(y);
            for x in 0..w {
                let o = x * 4;
                let v = unpremul_rgba(&srow[o..o + 4]);
                let bo = x * 8;
                let q0 = v[0].madd(65535.0, 0.5) as u16;
                let q1 = v[1].madd(65535.0, 0.5) as u16;
                let q2 = v[2].madd(65535.0, 0.5) as u16;
                let q3 = v[3].madd(65535.0, 0.5) as u16;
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
        if let Some(ppm) = opts.dpi.and_then(dpi_to_ppm) {
            enc.set_pixel_dims(Some(png::PixelDimensions { xppu: ppm, yppu: ppm, unit: png::Unit::Meter }));
        }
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
    let gamma = png_source_gamma(reader.info());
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
    if let Some(g) = gamma {
        reencode_from_gamma(&mut layer, g);
    }
    Ok(layer)
}

/// The PNG's encoding gamma when it is not sRGB: `None` for sRGB (an `sRGB` chunk, an
/// ICC profile, no gamma information, or a gamma within 2% of the sRGB curve's 1/2.2).
fn png_source_gamma(info: &png::Info) -> Option<f32> {
    if info.srgb.is_some() || info.icc_profile.is_some() {
        return None;
    }
    let g = info.gama_chunk.or(info.source_gamma)?.into_value();
    if !(g.is_finite() && g > 0.0) || (g * 2.2 - 1.0).abs() < 0.02 {
        return None;
    }
    Some(g)
}

/// Converts samples stored as `light ^ gamma` to the layer's sRGB encoding.
fn reencode_from_gamma(layer: &mut Layer, gamma: f32) {
    let inv = 1.0 / gamma;
    crate::par::rows_mut(&mut layer.data, layer.width * 4, |_, row| {
        for px in row.chunks_exact_mut(4) {
            let a = px[3];
            if a <= 0.0 {
                continue;
            }
            for c in &mut px[..3] {
                let v = (*c / a).clamp(0.0, 1.0);
                *c = crate::color::linear_to_srgb(v.powf(inv)) * a;
            }
        }
    });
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
        let b16 = encode_png(&l, PngOptions { bits: 16, dither: false, dpi: None }).unwrap();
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
    fn png_and_jpeg_carry_the_resolution() {
        let l = Layer::new(8, 6, 1.0);
        for dpi in [150.0, 300.0] {
            let png_bytes = encode_png(&l, PngOptions { dpi: Some(dpi), ..Default::default() }).unwrap();
            let dec = png::Decoder::new(std::io::Cursor::new(&png_bytes[..]));
            let r = dec.read_info().unwrap();
            let pd = r.info().pixel_dims.expect("pHYs chunk");
            assert_eq!(pd.unit, png::Unit::Meter);
            assert_eq!(pd.xppu, dpi_to_ppm(dpi).unwrap());
            assert!((pd.xppu as f64 * 0.0254 - dpi).abs() < 0.02);
            let jpg = encode_jpeg(&l, JpegOptions { dpi: Some(dpi), ..Default::default() }).unwrap();
            // JFIF APP0: "JFIF\0", version, unit 1 (inches), then x and y density.
            let at = jpg.windows(5).position(|w| w == b"JFIF\0").unwrap();
            assert_eq!(jpg[at + 7], 1);
            assert_eq!(u16::from_be_bytes([jpg[at + 8], jpg[at + 9]]), dpi as u16);
        }
        let plain = encode_png(&l, PngOptions::default()).unwrap();
        let r = png::Decoder::new(std::io::Cursor::new(&plain[..])).read_info().unwrap();
        assert!(r.info().pixel_dims.is_none());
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
        let plain = decode(&encode_png(&l, PngOptions { bits: 8, dither: false, dpi: None }).unwrap(), 1.0).unwrap();
        let dith = decode(&encode_png(&l, PngOptions::default()).unwrap(), 1.0).unwrap();
        let runs = |d: &Layer| (1..256).filter(|&x| d.pixel(x, 1)[0] != d.pixel(x - 1, 1)[0]).count();
        assert!(runs(&dith) > 4 * runs(&plain));
        // The mean is kept.
        let mean = |d: &Layer| (0..256).map(|x| d.pixel(x, 1)[0]).sum::<f32>() / 256.0;
        assert!((mean(&dith) - mean(&l)).abs() < 0.5 / 255.0);
    }

    #[test]
    fn dither_follows_document_position() {
        // A crop exported on its own quantizes exactly like the same pixels of the whole.
        let mut full = Layer::new(160, 16, 1.0);
        full.fill(Color::rgb(127.5 / 255.0, 127.5 / 255.0, 127.5 / 255.0));
        let whole = decode(&encode_png(&full, PngOptions::default()).unwrap(), 1.0).unwrap();
        let mut crop = Layer::new(8, 8, 1.0);
        crop.fill(Color::rgb(127.5 / 255.0, 127.5 / 255.0, 127.5 / 255.0));
        crop.origin = (97.0, 2.0);
        let part = decode(&encode_png(&crop, PngOptions::default()).unwrap(), 1.0).unwrap();
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(part.pixel(x, y), whole.pixel(97 + x, 2 + y), "({x}, {y})");
            }
        }
    }

    /// A one-pixel 8-bit grayscale PNG with a gAMA chunk and no sRGB chunk.
    fn gray_png_with_gamma(sample: u8, gamma: u32) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, 1, 1);
            enc.set_color(png::ColorType::Grayscale);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_source_gamma(png::ScaledFloat::from_scaled(gamma));
            let mut wr = enc.write_header().unwrap();
            wr.write_image_data(&[sample]).unwrap();
        }
        out
    }

    #[test]
    fn png_gamma_is_converted_to_srgb() {
        // Linear samples (gamma 1): 128/255 of full light encodes to about 0.7366 in sRGB.
        let l = decode(&gray_png_with_gamma(128, 100_000), 1.0).unwrap();
        assert!((l.data[0] - 0.73665).abs() < 2e-3, "{}", l.data[0]);
        // The usual 1/2.2 is treated as sRGB and left alone.
        let l = decode(&gray_png_with_gamma(128, 45_455), 1.0).unwrap();
        assert!((l.data[0] - 128.0 / 255.0).abs() < 1e-6, "{}", l.data[0]);
    }
}
