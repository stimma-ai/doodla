//! Keywords renamed in doodla 0.2, so a call with an old name fails with an error that
//! names the new spelling instead of a bare "unexpected argument". The old names do
//! not work: this table only explains them.

/// One renamed keyword.
pub struct Renamed {
    /// The ops it applies to.
    pub ops: &'static [&'static str],
    /// The old keyword.
    pub old: &'static str,
    /// What to write now: a keyword, or a short sentence when there is no one-to-one
    /// replacement.
    pub new: &'static str,
}

const fn r(ops: &'static [&'static str], old: &'static str, new: &'static str) -> Renamed {
    Renamed { ops, old, new }
}

/// The growth ops, whose `t` (growth progress) is now `progress`.
const GROWTH: &[&str] = &[
    "aggregate",
    "apollonian",
    "colonize",
    "cracks",
    "dendrite",
    "differential_growth",
    "fern",
    "fractal_curve",
    "fractal_field",
    "frost",
    "garland",
    "lightning",
    "lsystem",
    "reaction_diffusion",
    "rivers",
    "roots",
    "tree",
    "veins",
    "vine",
    "wreath",
];

/// Every renamed keyword, grouped by family.
pub static RENAMED: &[Renamed] = &[
    // `t` is the program's time in seconds everywhere; 0..1 growth is `progress`.
    r(GROWTH, "t", "progress"),
    r(&["field_mix"], "t", "mix"),
    // effects
    r(CENTERED_EFFECTS, "x", "center"),
    r(CENTERED_EFFECTS, "y", "center"),
    r(&["drop_shadow", "inner_shadow"], "dx", "shadow_offset"),
    r(&["drop_shadow", "inner_shadow"], "dy", "shadow_offset"),
    r(&["bevel", "gray_emboss"], "angle", "light_angle"),
    r(&["bevel"], "altitude", "light_elevation"),
    r(&["bevel"], "highlight", "highlight_color"),
    r(&["bevel"], "shadow", "shadow_color"),
    r(&["long_shadow", "layer_style"], "angle", "shadow_angle"),
    r(&["oil_paint"], "light", "light_angle"),
    r(&["neon"], "intensity", "strength"),
    r(&["cartoon"], "ink", "ink_color"),
    r(&["dither"], "mono", "monochrome"),
    r(&["gray_emboss"], "keep_color", "monochrome (keep_color=True is monochrome=False)"),
    // filters
    r(&["zoom_blur", "spin_blur"], "x", "center"),
    r(&["zoom_blur", "spin_blur"], "y", "center"),
    r(&["temperature"], "tint", "tint_shift"),
    // paper: paper= is a sheet or a stock name everywhere; other roles have their own names
    r(&["paper"], "tone", "color"),
    r(&["paper", "crumple", "fold", "wrinkle", "marble_stone"], "light", "light_strength"),
    r(&["halftone", "marble"], "paper", "paper_color"),
    // strokes
    r(STROKES, "size", "tip_width"),
    r(&["fluid.brush"], "size", "tip_width"),
    r(&["wash", "watercolor"], "wet", "paper_wetness (wet=True is paper_wetness=1)"),
    r(&["vector_text"], "size", "font_size"),
    // fluid
    r(&["fluid"], "canvas", "like"),
    r(&["fluid"], "wet", "paper_wetness"),
    r(&["fluid.bloom"], "wet", "paper_wetness"),
    r(&["fluid.drop", "fluid.splatter", "fluid.bloom"], "x", "center"),
    r(&["fluid.drop", "fluid.splatter", "fluid.bloom"], "y", "center"),
    r(&["fluid.drop", "fluid.splatter", "fluid.bloom"], "size", "diameter"),
    r(&["fluid.drip"], "size", "width"),
    r(&["fluid.run", "fluid.drip", "fluid.bloom"], "time", "duration"),
    r(&["fluid.pour", "fluid.cover"], "amount", "volume_ml"),
    r(&["fluid.splatter"], "amount", "load"),
    r(&["draw_fluid"], "dry", "finish ('dry' or 'wet')"),
    // glass
    r(&["glass", "glass_panel", "glass_shape", "magnifier", "water", "wet_glass"], "tint", "tint_color"),
    r(&["magnifier"], "x", "center"),
    r(&["magnifier"], "y", "center"),
    r(&["glass_panel"], "x", "rect"),
    r(&["glass_panel"], "y", "rect"),
    r(&["glass_panel"], "w", "rect"),
    r(&["glass_panel"], "h", "rect"),
    r(&["glass_panel"], "text_size", "font_size"),
    r(&["wet_glass"], "size", "drop_radius"),
    // glow
    r(&["beam", "laser_beams", "light_trail"], "intensity", "brightness"),
    r(&["laser_beams"], "x", "center"),
    r(&["laser_beams"], "y", "center"),
    r(&["flip_dot", "led_matrix"], "size", "diameter_fraction"),
    r(&["neon_tube"], "width", "diameter"),
    r(&["nixie", "seven_segment"], "size", "height"),
    // smoke
    r(&["smoke"], "light", "light_angle"),
    r(&["clouds"], "sun", "light_angle"),
    r(&["smoke"], "backlight_x", "backlight_position"),
    r(&["smoke"], "backlight_y", "backlight_position"),
    r(&["fog"], "light_x", "light_position"),
    r(&["fog"], "light_y", "light_position"),
    r(SMOKE_SOURCES, "amount", "emission"),
    r(&["smoke_point", "smoke_ring"], "x", "center"),
    r(&["smoke_point", "smoke_ring"], "y", "center"),
    r(&["smoke_line"], "x1", "points ([(x1, y1), (x2, y2)])"),
    r(&["smoke_line"], "y1", "points ([(x1, y1), (x2, y2)])"),
    r(&["smoke_line"], "x2", "points ([(x1, y1), (x2, y2)])"),
    r(&["smoke_line"], "y2", "points ([(x1, y1), (x2, y2)])"),
    // text
    r(TEXT_OPS, "size", "font_size"),
    r(&["text_on_circle"], "cx", "center"),
    r(&["text_on_circle"], "cy", "center"),
    // imagekit
    r(&["paste", "place_photo", "push_pin", "paper_clip", "tape"], "x", "center"),
    r(&["paste", "place_photo", "push_pin", "paper_clip", "tape"], "y", "center"),
    r(&["photo_corners"], "x", "rect"),
    r(&["photo_corners"], "y", "rect"),
    r(&["photo_corners"], "width", "rect"),
    r(&["photo_corners"], "height", "rect"),
    r(&["shadow"], "angle", "shadow_angle"),
    // marble
    r(BATH_CENTERED, "x", "center"),
    r(BATH_CENTERED, "y", "center"),
    r(&["bath.spiral"], "clockwise", "turns (its sign: positive turns clockwise, negative counterclockwise)"),
    r(&["bath.sprinkle"], "x", "region"),
    r(&["bath.sprinkle"], "y", "region"),
    r(&["bath.sprinkle"], "width", "region"),
    r(&["bath.sprinkle"], "height", "region"),
    r(&["marble_bath"], "width", "extent"),
    r(&["marble_bath"], "height", "extent"),
    // fields
    r(&["pattern", "ramp", "symmetry"], "x", "center"),
    r(&["pattern", "ramp", "symmetry"], "y", "center"),
    r(&["pack_circles"], "size", "radius_field"),
    r(&["scatter"], "density", "density_field"),
    r(&["field_sharpen"], "amount", "strength"),
    // relief, engrave, print
    r(&["relief"], "intensity", "light_strength"),
    r(&["wax_seal"], "x", "center"),
    r(&["wax_seal"], "y", "center"),
    r(&["gel"], "tint", "tint_color"),
    r(&["stipple"], "size", "diameter_fraction"),
    r(&["letterpress", "screenprint"], "light", "light_angle"),
    r(&["duotone", "tritone"], "dark", "dark_color"),
    r(&["duotone", "tritone"], "light", "light_color"),
    r(&["tritone"], "mid", "mid_color"),
    r(&["vignette"], "size", "clear_fraction"),
];

/// Bath methods that take `center=(x, y)` in place of `x=` and `y=`.
const BATH_CENTERED: &[&str] = &["bath.drop", "bath.rings", "bath.spiral", "bath.stir", "bath.tine", "bath.vortex"];

/// Text ops, whose `size` (the font size) is now `font_size`.
const TEXT_OPS: &[&str] = &["text", "text_field", "text_layout", "text_on_circle", "text_on_path", "text_paths"];

/// Smoke source constructors, whose `amount` is now `emission`.
const SMOKE_SOURCES: &[&str] = &["smoke_area", "smoke_line", "smoke_path", "smoke_point", "smoke_ring"];

/// Stroke ops, whose `size` (the width of the tip) is now `tip_width`.
const STROKES: &[&str] = &[
    "airbrush",
    "brush",
    "charcoal",
    "crayon",
    "erase",
    "hatch",
    "highlighter",
    "marker",
    "pastel",
    "pen",
    "pencil",
    "smudge",
    "watercolor",
];

/// Effects that take one `center=(x, y)` in place of `x=` and `y=`.
const CENTERED_EFFECTS: &[&str] = &[
    "bulge",
    "chromatic_aberration",
    "kaleidoscope",
    "lens_distortion",
    "lens_flare",
    "light_rays",
    "mirror",
    "pinch",
    "polar",
    "ripple",
    "spherize",
    "twirl",
    "vignette",
];

/// The error message for op `op` called with the old keyword `old`, if it was renamed.
pub fn message(op: &str, old: &str) -> Option<String> {
    let hit = RENAMED.iter().find(|e| e.old == old && e.ops.contains(&op))?;
    let is_name = hit.new.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    Some(if is_name {
        format!("{op}() has no argument '{old}': it is called '{}' now.", hit.new)
    } else {
        format!("{op}() has no argument '{old}': {}", hit.new)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_name_the_new_spelling() {
        assert!(message("no_such_op", "x").is_none());
        let m = message("tree", "t").unwrap();
        assert!(m.contains("'t'") && m.contains("'progress'"), "{m}");
    }
}
