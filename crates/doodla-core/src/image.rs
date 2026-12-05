//! Image encoding and decoding in memory (no file access here).

use crate::color::Color;
use crate::error::{Error, Result};
use crate::layer::Layer;

/// PNG export options.
#[derive(Clone, Copy, Debug)]
pub struct PngOptions {
    /// 8 or 16 bits per channel.
    pub bits: u8,
    /// Ordered dither on 8-bit export, to stop banding in smooth gradients.
    pub dither: bool,
}

impl Default for PngOptions {
    fn default() -> Self {
        Self { bits: 8, dither: true }
    }
}

/// A 16 x 16 ordered-dither threshold in `[0, 1)` at `(x, y)`.
#[inline]
fn bayer16(x: usize, y: usize) -> f32 {
    let (mut v, mut x, mut y) = (0u32, x as u32 & 15, y as u32 & 15);
    for _ in 0..4 {
        v = (v << 2) | (((x ^ y) & 1) << 1) | (y & 1);
        x >>= 1;
        y >>= 1;
    }
    // Bits above are produced least significant first; reverse into a proper index.
    let mut r = 0u32;
    for i in 0..4 {
        r |= ((v >> (2 * i)) & 3) << (2 * (3 - i));
    }
    (r as f32 + 0.5) / 256.0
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
    crate::par::rows_mut(&mut raw, w * 4 * bpc, |y, row| {
        for x in 0..w {
            let c = Color::from_premultiplied(layer.pixel(x, y));
            let vals = [c.r, c.g, c.b, c.a];
            for (k, v) in vals.iter().enumerate() {
                let v = v.clamp(0.0, 1.0);
                if bpc == 1 {
                    let t = if opts.dither { bayer16(x, y) } else { 0.5 };
                    row[x * 4 + k] = (v * 255.0 + t).floor().min(255.0) as u8;
                } else {
                    let q = (v * 65535.0 + 0.5) as u16;
                    row[(x * 4 + k) * 2..(x * 4 + k) * 2 + 2].copy_from_slice(&q.to_be_bytes());
                }
            }
        }
    });
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w as u32, h as u32);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(if bpc == 1 { png::BitDepth::Eight } else { png::BitDepth::Sixteen });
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
    let get = |i: usize| -> f32 {
        if sixteen { u16::from_be_bytes([buf[i * 2], buf[i * 2 + 1]]) as f32 / 65535.0 } else { buf[i] as f32 / 255.0 }
    };
    let line = info.line_size / if sixteen { 2 } else { 1 };
    let mut layer = Layer::new(w, h, density);
    crate::par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let b = y * line + x * ch;
            let (r, g, bl, a) = match ch {
                1 => (get(b), get(b), get(b), 1.0),
                2 => (get(b), get(b), get(b), get(b + 1)),
                3 => (get(b), get(b + 1), get(b + 2), 1.0),
                _ => (get(b), get(b + 1), get(b + 2), get(b + 3)),
            };
            row[x * 4..x * 4 + 4].copy_from_slice(&[r * a, g * a, bl * a, a]);
        }
    });
    Ok(layer)
}

/// Decodes a baseline or progressive JPEG.
pub fn decode_jpeg(bytes: &[u8], density: f64) -> Result<Layer> {
    use zune_core::bytestream::ZCursor;
    use zune_core::colorspace::ColorSpace;
    use zune_core::options::DecoderOptions;
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), opts);
    let px = dec.decode().map_err(|e| Error::io(format!("JPEG decode failed: {e:?}")))?;
    let info = dec.info().ok_or_else(|| Error::io("JPEG has no header"))?;
    let (w, h) = (info.width as usize, info.height as usize);
    if px.len() < w * h * 3 {
        return Err(Error::io("JPEG decode returned too few pixels"));
    }
    let mut layer = Layer::new(w, h, density);
    crate::par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let i = (y * w + x) * 3;
            row[x * 4..x * 4 + 4].copy_from_slice(&[
                px[i] as f32 / 255.0,
                px[i + 1] as f32 / 255.0,
                px[i + 2] as f32 / 255.0,
                1.0,
            ]);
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
    fn dither_threshold_covers_all_levels() {
        let mut seen = vec![false; 256];
        for y in 0..16 {
            for x in 0..16 {
                seen[(bayer16(x, y) * 256.0) as usize] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
    }
}
