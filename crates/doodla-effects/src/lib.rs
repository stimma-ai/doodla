//! The `effects` family: distortions, stylize filters, light effects and layer styles.
//!
//! - [`distort`]: displacement, waves, twirls, lenses, perspective and mesh warps,
//!   kaleidoscopes, flow. All resample through [`warp`].
//! - [`stylize`]: dithering, pixelate, cells, edges, oil paint, cartoon, glitch, CRT.
//! - [`light`]: bloom, glow, halation, leaks, vignette, aberration, rays, flares.
//! - [`styles`]: layer styles that read a layer's alpha: shadows, glows, outlines,
//!   bevels, overlays, long shadows, neon.
//! - [`looks`]: finished looks in one call (sticker, badge, neon sign, ...), stacks of styles.

use doodla_core::op::Registry;

pub mod distort;
pub mod light;
pub mod looks;
pub mod reach;
pub mod sdf;
pub mod styles;
pub mod stylize;
pub mod util;
pub mod warp;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    distort::register(reg);
    light::register(reg);
    styles::register(reg);
    stylize::register(reg);
    looks::register(reg);
    reach::register(reg);
}
