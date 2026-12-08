//! Core of doodla: pixels ([`Layer`]), scalar fields ([`Field`]), color, compositing,
//! randomness and noise, shared image kernels, the op registry, and image codecs.
//!
//! Engine crates depend only on this crate. It does no file, network, process or clock
//! access, and all parallelism goes through [`par`].

pub mod blend;
pub mod blur;
pub mod color;
pub mod distance;
pub mod error;
pub mod field;
pub mod image;
pub mod layer;
pub mod noise;
pub mod normals;
pub mod op;
pub mod par;
pub mod renamed;
pub mod resample;
pub mod rng;

mod color_names;
pub(crate) mod simd;

pub use blend::BlendMode;
pub use color::Color;
pub use error::{Error, ErrorKind, Result};
pub use field::Field;
pub use layer::{Layer, Rect};
