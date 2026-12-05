//! Compresses the bundled font files into `OUT_DIR` at build time so the
//! compiled library carries half the font bytes while staying completely
//! self-contained with zero runtime disk access.

use flate2::Compression;
use flate2::write::DeflateEncoder;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

const CORE_FONTS: &[(&str, &str)] = &[
    ("inter_roman", "inter/Inter[opsz,wght].ttf"),
    ("inter_italic", "inter/Inter-Italic[opsz,wght].ttf"),
    ("ebgaramond_roman", "ebgaramond/EBGaramond[wght].ttf"),
    ("ebgaramond_italic", "ebgaramond/EBGaramond-Italic[wght].ttf"),
    ("playfair_roman", "playfairdisplay/PlayfairDisplay[wght].ttf"),
    ("playfair_italic", "playfairdisplay/PlayfairDisplay-Italic[wght].ttf"),
    ("greatvibes_regular", "greatvibes/GreatVibes-Regular.ttf"),
    ("jetbrainsmono_roman", "jetbrainsmono/JetBrainsMono[wght].ttf"),
    ("jetbrainsmono_italic", "jetbrainsmono/JetBrainsMono-Italic[wght].ttf"),
];

const FALLBACK_FONTS: &[(&str, &str)] = &[
    ("noto_arabic", "notonaskharabic/NotoNaskhArabic[wght].ttf"),
    ("noto_hebrew", "notosanshebrew/NotoSansHebrew[wdth,wght].ttf"),
    ("noto_devanagari", "notosansdevanagari/NotoSansDevanagari[wdth,wght].ttf"),
];

fn compress_font(fonts_dir: &Path, out_dir: &Path, name: &str, rel_path: &str) {
    let src = fonts_dir.join(rel_path);
    println!("cargo:rerun-if-changed={}", src.display());
    let dst = out_dir.join(format!("{name}.ttf.deflate"));
    let raw = fs::read(&src).unwrap_or_else(|e| panic!("failed to read bundled font {}: {e}", src.display()));
    let mut enc = DeflateEncoder::new(Vec::with_capacity(raw.len() / 2), Compression::best());
    enc.write_all(&raw).expect("deflate write");
    let compressed = enc.finish().expect("deflate finish");
    fs::write(&dst, compressed).unwrap_or_else(|e| panic!("failed to write {}: {e}", dst.display()));
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let fonts_dir = manifest_dir.join("../../assets/fonts");

    for &(name, rel) in CORE_FONTS {
        compress_font(&fonts_dir, &out_dir, name, rel);
    }
    if env::var_os("CARGO_FEATURE_FALLBACK_FONTS").is_some() {
        for &(name, rel) in FALLBACK_FONTS {
            compress_font(&fonts_dir, &out_dir, name, rel);
        }
    }
}
