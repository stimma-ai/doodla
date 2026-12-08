//! The one list of family crates. Every crate's `register` is called here, once.

use doodla_core::op::Registry;
use std::sync::OnceLock;

/// The process-wide registry with every family's ops.
pub fn registry() -> &'static Registry {
    static REG: OnceLock<Registry> = OnceLock::new();
    REG.get_or_init(|| {
        let mut reg = Registry::new();
        doodla_vector::register(&mut reg);
        doodla_text::register(&mut reg);
        doodla_fields::register(&mut reg);
        doodla_filters::register(&mut reg);
        doodla_effects::register(&mut reg);
        doodla_paper::register(&mut reg);
        doodla_relief::register(&mut reg);
        doodla_strokes::register(&mut reg);
        doodla_print::register(&mut reg);
        doodla_imagekit::register(&mut reg);
        doodla_smoke::register(&mut reg);
        doodla_fluid::register(&mut reg);
        doodla_glow::register(&mut reg);
        doodla_marble::register(&mut reg);
        doodla_growth::register(&mut reg);
        doodla_engrave::register(&mut reg);
        doodla_glass::register(&mut reg);
        doodla_topo::register(&mut reg);
        doodla_wear::register(&mut reg);
        doodla_ornament::register(&mut reg);
        doodla_mosaic::register(&mut reg);
        doodla_stitch::register(&mut reg);
        reg
    })
}
