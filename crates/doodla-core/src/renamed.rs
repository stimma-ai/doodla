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
];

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
