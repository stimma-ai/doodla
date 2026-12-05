//! The `glow` family: lines drawn in light.
//!
//! - `beam`: a spot traced along paths (vector displays, oscilloscopes, laser
//!   projectors) with dwell, persistence, jitter and flicker.
//! - `light_trail`: long-exposure light painting.
//! - `neon_tube`: bent glass tubes with a hot core, glass highlights, painted-out
//!   crossovers, electrodes, clips and light spilled onto the wall.
//! - `led_matrix` and `seven_segment`: LED displays.
//! - `nixie` and `flip_dot`: vintage Nixie cold-cathode tubes and electromagnetic flip-dot boards.
//! - `laser_beams`: beams fanning through haze.
//! - `tube_face`: the glass face of a display tube over what is drawn.
//! - `vector_text`: single-stroke lettering for all of the above.
//!
//! Every emitter deposits linear-light energy into a [`light::LightBuf`], spreads it
//! with multi-scale glow, and exposes it onto the layer so bright cores saturate
//! toward white while halos keep their color.

pub mod beam;
pub mod display;
pub mod font;
pub mod geom;
pub mod input;
pub mod laser;
pub mod led;
pub mod light;
pub mod neon;
pub mod screen;
mod script_font;

use doodla_core::op::{Reach, Registry};

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [
        beam::BEAM,
        beam::LIGHT_TRAIL,
        neon::NEON_TUBE,
        led::LED_MATRIX,
        led::SEVEN_SEGMENT,
        display::NIXIE,
        display::FLIP_DOT,
        laser::LASER_BEAMS,
        screen::TUBE_FACE,
        font::VECTOR_TEXT,
    ] {
        reg.add(op);
    }
    // How far each op reads around a pixel, so region renders draw just enough margin.
    beam::set_reach(reg);
    neon::set_reach(reg);
    led::set_reach(reg);
    display::set_reach(reg);
    laser::set_reach(reg);
    reg.set_reach("tube_face", Reach::Local);
    reg.set_reach("vector_text", Reach::Local);
}
