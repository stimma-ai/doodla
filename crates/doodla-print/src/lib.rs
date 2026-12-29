//! The `print` family: printing processes as plates of ink laid onto stock.
//!
//! Every process op (`letterpress`, `riso`, `screenprint`, `offset_print`, `newsprint`,
//! `photocopy`, `stamp`, `woodblock`, `linocut`) is a material: called on a layer, it
//! prints one ink (or, for a color image, a separation of several) onto whatever is
//! already there, which plays the stock. Calling ops one after another prints plates
//! in order, and translucent inks overprint subtractively. All processes share one
//! vocabulary (`art`, `ink`, `screen`, `lpi`, `misregister`, `pressure`, `tooth`, ...)
//! with defaults that make each look like itself. `halftone` is a plain filter and
//! `separate` splits an image into ink coverages.
//!
//! Physical sizes (screen ruling, grain, misregistration, mesh) follow the document's
//! units per inch, so prints keep their scale at any density.

pub mod inks;
pub mod plate;
pub mod screen;
pub mod separate;
pub mod texture;

use doodla_core::op::{
    DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Scalar, Value,
};
use doodla_core::rng::{hash, unit_f64};
use doodla_core::{Color, Error, Field, Layer, Rect, Result};
use inks::InkArg;
use plate::{Extras, Plate, Process};
use screen::{DOT_NAMES, Dot, ScreenKind};
use separate::Alpha;
use std::f64::consts::TAU;
use std::sync::Arc;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in
        [LETTERPRESS, RISO, SCREENPRINT, OFFSET, NEWSPRINT, PHOTOCOPY, STAMP, WOODBLOCK, LINOCUT, HALFTONE, SEPARATE]
    {
        reg.add(op);
    }
    reg.set_reach("letterpress", Reach::Fn(|p| process_reach(p, Process::Letterpress)));
    reg.set_reach("riso", Reach::Fn(|p| process_reach(p, Process::Riso)));
    reg.set_reach("screenprint", Reach::Fn(|p| process_reach(p, Process::Screenprint)));
    reg.set_reach("offset_print", Reach::Fn(|p| process_reach(p, Process::Offset)));
    reg.set_reach("newsprint", Reach::Fn(|p| process_reach(p, Process::Newsprint)));
    reg.set_reach("photocopy", Reach::Fn(|p| process_reach(p, Process::Photocopy)));
    reg.set_reach("stamp", Reach::Fn(|p| process_reach(p, Process::Stamp)));
    reg.set_reach("woodblock", Reach::Fn(|p| process_reach(p, Process::Woodblock)));
    reg.set_reach("linocut", Reach::Fn(|p| process_reach(p, Process::Linocut)));
    // The screen is anchored to the document; edges read their neighbors.
    reg.set_reach("halftone", Reach::Lengths(&[], 2.0));
    reg.set_reach("separate", Reach::Fn(|p| if p.is_set("inks") { 0.0 } else { f64::INFINITY }));
}

/// How far a process reads around each pixel, in pixels: the plate's registration
/// (shift, misregistration and the small turn that comes with it), then the widest
/// neighborhood the process blurs or shades over. Anything that depends on the whole
/// image (automatic inks, a mirrored reverse side, a turn about the sheet's corner)
/// reaches everywhere.
fn process_reach(p: &Params, process: Process) -> f64 {
    let spec = process_spec(process);
    let mm = p.inch() * p.density() / 25.4;
    let num = |name: &str| if spec.param(name).is_some() { p.f(name) } else { 0.0 };
    // Inks chosen from the whole image.
    if matches!(p.get("art"), Value::Layer(_))
        && matches!(process, Process::Riso | Process::Screenprint)
        && matches!(inks::parse(p.get("ink")), Ok(InkArg::Auto))
    {
        return f64::INFINITY;
    }
    // The reverse side, mirrored about the sheet's middle.
    if num("show_through") > 0.0 && !has(p, spec, "back") {
        return f64::INFINITY;
    }
    // A turn pivots on the document origin, so it moves far corners far.
    if p.angle("rotate") != 0.0 {
        return f64::INFINITY;
    }
    let phys = physical(process);
    let mis = opt_len(p, "misregister", phys.misregister_mm * mm);
    // The random turn that comes with misregistration moves a point by at most about
    // 1.2 times the drift across the sheet's diagonal.
    let register = p.len("shift_x").abs() + p.len("shift_y").abs() + mis * (1.0 + 1.2 * std::f64::consts::SQRT_2);
    let mut near: f64 = 3.0 * plate::edge_softening_mm(process) * mm;
    let mut wider = |r_mm: f64| near = near.max(3.0 * r_mm * mm);
    wider(0.045); // absorbent stock wicking the edges
    wider(0.18); // squash rims
    if p.s("screen") == "auto" {
        wider(1.5); // where the art is tones
    }
    match process {
        Process::Woodblock | Process::Linocut => wider(1.6), // gouge marks near the image
        Process::Photocopy => wider(1.4),                    // hollow solids
        Process::Stamp => near += (0.45 + 0.55 * num("double")) * mm, // the slipped second impression
        Process::Newsprint => wider(0.3),                    // the given reverse side, soaked through
        // The squash rim fades in with stroke width, measured over about a millimeter.
        Process::Letterpress => near = near.max(1.1 * mm),
        _ => {}
    }
    // Relief: the impression or the ink film, its shadow and the occlusion around it.
    let relief = match process {
        Process::Letterpress => {
            let depth = opt_len(p, "deboss", 0.12 * mm);
            if depth > 0.0 {
                0.7 * depth + 0.03 * mm + 0.5 * depth + 2.3 * depth + 18.0 * depth + 0.3 * mm
            } else {
                0.0
            }
        }
        Process::Screenprint if num("ridge") > 0.0 => 0.2 * mm + 2.3 * 0.05 * mm,
        _ => 0.0,
    };
    register + near + relief + 3.0
}

fn process_spec(process: Process) -> &'static OpSpec {
    match process {
        Process::Letterpress => &LETTERPRESS,
        Process::Riso => &RISO,
        Process::Screenprint => &SCREENPRINT,
        Process::Offset => &OFFSET,
        Process::Newsprint => &NEWSPRINT,
        Process::Photocopy => &PHOTOCOPY,
        Process::Stamp => &STAMP,
        Process::Woodblock => &WOODBLOCK,
        Process::Linocut => &LINOCUT,
        Process::Clean => &HALFTONE,
    }
}

macro_rules! ink_doc {
    ($auto:literal) => {
        concat!(
            "A printing ink: a preset name (black, blue, navy, teal, aqua, green, yellow, orange, red, pink, purple, ",
            "brown, gold, gray, white, cyan, magenta; real ink colors, so 'blue' is a riso blue, not CSS blue), or an ",
            "exact color as '#hex' or dd.Color. A list of inks, or 'cmyk', separates a color Layer into plates. 'auto': ",
            $auto
        )
    };
}

const DEG: f64 = std::f64::consts::PI / 180.0;

const fn art() -> ParamSpec {
    ParamSpec::new("art", ParamKind::Any, DefaultValue::Required).doc(
        "What to print, where it lies on the page: a Field of ink coverage (0..1) such as text_field() returns, or a Layer read as camera-ready art (dark is ink, white or clear is none), such as a create_graphics() surface drawn in black or with a photograph placed on it.",
    )
}

/// The parameters every process shares, with that process's defaults.
macro_rules! process_op {
    (
        $const:ident, $name:literal, $doc:literal, $process:expr,
        ink: $ink:literal, screen: $screen:literal, lpi: $lpi:expr, angle: $angle_doc:literal,
        grain: $grain:literal, misregister: $mis:literal, gain: $gain:expr, mottle: $mottle:expr,
        streaks: $streaks:expr, banding: $banding:expr, pressure: $pressure:expr, tooth: $tooth:expr,
        absorbency: $abs:expr, opacity: $opacity:expr, strength: $strength:expr,
        extra: [$($extra:expr),* $(,)?]
    ) => {
        #[doc = $doc]
        pub const $const: OpSpec = OpSpec {
            name: $name,
            family: "print",
            kind: OpKind::Material,
            doc: $doc,
            params: &[
                art(),
                ParamSpec::new("ink", ParamKind::Any, DefaultValue::Str("auto")).doc(ink_doc!($ink)),
                ParamSpec::choice("screen", PROCESS_SCREENS, "auto").doc(concat!(
                    "How tones print: solid (line art: every pixel either takes full ink or none, so a tint or \
                     translucent fill prints as solid ink), halftone (dots), lines, stochastic (grain) or \
                     continuous. For a tint on a spot plate use halftone. 'auto': ",
                    $screen
                )),
                ParamSpec::float("lpi", $lpi).range(1.0, 1000.0).sweep(20.0, 200.0)
                    .doc("Halftone and line screen ruling, in lines per inch."),
                ParamSpec::angle("angle", 0.0).optional().doc(concat!(
                    "Screen angle (default ", $angle_doc,
                    "; other inks get their own angle, as on press, so plates printed one after another do not sit dot on dot)."
                )),
                ParamSpec::choice("dot", DOT_NAMES, "round").doc("Halftone dot shape."),
                ParamSpec::length("grain", 0.0).optional().range(0.0, 1e9)
                    .doc(concat!("Size of stochastic screen grains (default ", $grain, ").")),
                ParamSpec::length("misregister", 0.0).optional().range(0.0, 1e9).sweep(0.0, 4.0)
                    .doc(concat!("How far plates drift from true register, at random per ink (default ", $mis, ").")),
                ParamSpec::length("shift_x", 0.0).doc("Extra plate offset to the right."),
                ParamSpec::length("shift_y", 0.0).doc("Extra plate offset downward."),
                ParamSpec::angle("rotate", 0.0).doc("Extra plate rotation (skew against the sheet)."),
                ParamSpec::float("gain", $gain).range(-0.5, 0.5).sweep(0.0, 0.35)
                    .doc("Dot gain: how much a 50% screen tone darkens on press."),
                ParamSpec::float("mottle", $mottle).range(0.0, 2.0).sweep(0.0, 1.0).doc("Blotchy unevenness of the ink film."),
                ParamSpec::float("streaks", $streaks).range(0.0, 2.0).sweep(0.0, 1.0)
                    .doc("Roller streaks running along the paper feed (down the sheet)."),
                ParamSpec::float("banding", $banding).range(0.0, 2.0).sweep(0.0, 1.0)
                    .doc("Light and dark bands across the sheet."),
                ParamSpec::float("pressure", $pressure).range(0.0, 1.5).sweep(0.3, 1.0)
                    .doc("How firmly the ink meets the paper; low pressure skips the low spots of the surface."),
                ParamSpec::scalar("tooth", $tooth).range(0.0, 2.0).sweep(0.0, 1.0)
                    .doc("Paper surface roughness 0..1, or a Field of paper surface height (0..1, high is a peak)."),
                ParamSpec::scalar("absorbency", $abs).range(0.0, 1.0).sweep(0.0, 1.0)
                    .doc("How much the stock wicks ink outward and dulls it, 0..1 or a Field."),
                ParamSpec::new("paper", ParamKind::Any, DefaultValue::None).doc(
                    "A stock name such as 'cotton_rag' (laid first when the layer is clear), or the dict paper_sheet() returns: the ink meets that sheet's real surface ('tooth' and 'relative_height') and soaks in by its 'absorbency' (in place of tooth= and absorbency=).",
                ),
                ParamSpec::float("opacity", $opacity).range(0.0, 1.0).sweep(0.0, 1.0)
                    .doc("Hiding power: 0 is a transparent ink that overprints, 1 covers what is under it; a separated image always prints translucent."),
                ParamSpec::float("strength", $strength).range(0.0, 3.0).sweep(0.5, 1.5).doc("Ink film thickness."),
                ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
                $($extra),*
            ],
            run: |ctx, p| run_process(ctx, p, $process),
        };
    };
}

const fn light() -> ParamSpec {
    ParamSpec::angle("light_angle", -135.0 * DEG)
        .doc("Direction the raking light comes from (0 is from the right, -90deg from the top).")
}

process_op!(
    LETTERPRESS, "letterpress",
    "Letterpress: relief type and cuts pressed into soft paper. Ink squashes into a darker rim at the edges, solids are slightly salty, and the impression is shaded by raking light. Type on cotton paper in one call: `p.letterpress(p.text_field('Hello', 40, 120, font_size=72), paper='cotton_rag')` (p.text_field fills the canvas's grid; dd.text_field needs like=layer outside a program). Small type stays crisp: the squashed rim only builds up on strokes wider than about 0.5 mm. Draw p5 shapes for a cut on an offscreen canvas (create_graphics) and pass it as art.",
    Process::Letterpress,
    ink: "black.", screen: "solid for line art, halftone for a photograph or tints.", lpi: 100.0, angle: "45deg", grain: "0.08 mm", misregister: "0",
    gain: 0.14, mottle: 0.25, streaks: 0.0, banding: 0.0, pressure: 0.62, tooth: 0.6, absorbency: 0.25,
    opacity: 0.1, strength: 1.0,
    extra: [
        ParamSpec::float("squash", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("Ink squeezed out to a darker ring along every edge."),
        ParamSpec::length("deboss", 0.0).optional().range(0.0, 1e9).doc("Depth of the impression in the paper (default 0.12 mm; 0 for a kiss impression)."),
        light(),
    ]
);

process_op!(
    RISO, "riso",
    "Risograph: grainy, translucent, slightly fluorescent spot inks with uneven solids, roller marks and loose registration. Print one ink per call, or pass a color image to split it into two inks. A two-color riso of a photo: layer.riso(photo, paper='recycled'), or name the inks with ink=['pink', 'teal'].",
    Process::Riso,
    ink: "blue; a color image is split into the two inks that suit it best.", screen: "stochastic grain.", lpi: 60.0,
    angle: "45deg", grain: "0.12 mm", misregister: "0.35 mm",
    gain: 0.1, mottle: 0.45, streaks: 0.4, banding: 0.25, pressure: 0.72, tooth: 0.5, absorbency: 0.2,
    opacity: 0.04, strength: 1.0,
    extra: []
);

process_op!(
    SCREENPRINT, "screenprint",
    "Screen print: a thick, opaque ink film with a faint mesh texture, slightly raised edges and the odd pinhole. Light inks cover dark stock. A poster in three inks: `layer.screenprint(photo, ink=['#f2c14e', '#e4572e', '#1d3557'], paper='cardstock')`, where photo is any Layer with the design in color.",
    Process::Screenprint,
    ink: "black; a color image is split into three spot inks.", screen: "solid for line art, halftone for a photograph or tints.", lpi: 45.0, angle: "22.5deg",
    grain: "0.1 mm", misregister: "0.12 mm",
    gain: 0.1, mottle: 0.12, streaks: 0.1, banding: 0.0, pressure: 0.85, tooth: 0.3, absorbency: 0.05,
    opacity: 0.9, strength: 1.1,
    extra: [
        ParamSpec::float("mesh", 200.0).range(20.0, 500.0).sweep(60.0, 300.0).doc("Mesh count in threads per inch; coarser meshes show more texture."),
        ParamSpec::float("pinholes", 0.3).range(0.0, 1.0).sweep(0.0, 1.0).doc("Tiny voids in the ink film."),
        ParamSpec::float("ridge", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("Ink piled up along the edges, catching the light."),
        light(),
    ]
);

process_op!(
    OFFSET, "offset_print",
    "Offset lithography: clean, fine halftones in transparent process inks. A color image prints as a CMYK separation with rosettes.",
    Process::Offset,
    ink: "process black; a color image prints in CMYK.", screen: "halftone.", lpi: 150.0, angle: "45deg",
    grain: "0.03 mm", misregister: "0.03 mm",
    gain: 0.12, mottle: 0.06, streaks: 0.03, banding: 0.02, pressure: 0.95, tooth: 0.25, absorbency: 0.1,
    opacity: 0.0, strength: 1.0,
    extra: []
);

process_op!(
    NEWSPRINT, "newsprint",
    "Newspaper printing: coarse halftone dots that spread into gray, absorbent stock, weak blacks, and the reverse side showing through. A color image prints in CMYK.",
    Process::Newsprint,
    ink: "process black; a color image prints in CMYK.", screen: "halftone.", lpi: 75.0, angle: "45deg",
    grain: "0.06 mm", misregister: "0.15 mm",
    gain: 0.22, mottle: 0.2, streaks: 0.12, banding: 0.06, pressure: 0.82, tooth: 0.45, absorbency: 0.6,
    opacity: 0.0, strength: 0.85,
    extra: [
        ParamSpec::float("show_through", 0.15).range(0.0, 1.0).sweep(0.0, 0.5).doc("How much of the reverse side shows through the stock."),
        ParamSpec::new("back", ParamKind::Any, DefaultValue::None).doc("Art on the reverse side (Field or Layer); defaults to this art, mirrored."),
    ]
);

process_op!(
    PHOTOCOPY, "photocopy",
    "Photocopy: hard contrast, grainy toner, stray specks, bands across the sheet, hollow solids and a dark burn along the paper edge.",
    Process::Photocopy,
    ink: "black.", screen: "stochastic grain.", lpi: 85.0, angle: "45deg", grain: "0.06 mm", misregister: "0",
    gain: 0.0, mottle: 0.2, streaks: 0.25, banding: 0.45, pressure: 0.82, tooth: 0.3, absorbency: 0.0,
    opacity: 0.6, strength: 1.0,
    extra: [
        ParamSpec::float("contrast", 0.7).range(0.0, 1.0).sweep(0.0, 1.0).doc("How hard tones snap to black or white."),
        ParamSpec::float("toner", 0.4).range(0.0, 1.0).sweep(0.0, 1.0).doc("Stray toner specks on the white."),
        ParamSpec::length("burn", 0.0).optional().range(0.0, 1e9).doc("Width of the dark band along the sheet edges (default 3 mm; 0 for none)."),
        ParamSpec::float("hollow", 0.4).range(0.0, 1.0).sweep(0.0, 1.0).doc("How much large solids fade toward their middle."),
    ]
);

process_op!(
    STAMP, "stamp",
    "Rubber stamp: uneven hand pressure, partial contact, ink pooled at the edges and slightly feathered into the paper.",
    Process::Stamp,
    ink: "red.", screen: "solid for line art, halftone for a photograph or tints.", lpi: 60.0, angle: "45deg", grain: "0.08 mm", misregister: "0",
    gain: 0.1, mottle: 0.55, streaks: 0.0, banding: 0.0, pressure: 0.52, tooth: 0.6, absorbency: 0.35,
    opacity: 0.08, strength: 1.0,
    extra: [
        ParamSpec::float("squash", 0.4).range(0.0, 1.0).sweep(0.0, 1.0).doc("Ink pooled into a darker rim at the edges."),
        ParamSpec::float("rock", 0.55).range(0.0, 1.0).sweep(0.0, 1.0).doc("Pressure falling off toward one side, as from a tilted stamp."),
        ParamSpec::float("double", 0.0).range(0.0, 1.0).sweep(0.0, 0.5).doc("Faint second impression shifted slightly, as from a hand slipping on the page."),
    ]
);

process_op!(
    WOODBLOCK, "woodblock",
    "Woodblock (woodcut) print: wood grain in the solids, ragged carved edges, and stray gouge marks catching ink in carved-out areas.",
    Process::Woodblock,
    ink: "black.", screen: "solid for line art, a line screen for a photograph or tints.", lpi: 40.0, angle: "45deg", grain: "0.1 mm", misregister: "0",
    gain: 0.1, mottle: 0.35, streaks: 0.0, banding: 0.0, pressure: 0.6, tooth: 0.55, absorbency: 0.35,
    opacity: 0.15, strength: 1.0,
    extra: [
        ParamSpec::float("wood", 0.85).range(0.0, 1.0).sweep(0.0, 1.0).doc("How strongly the wood grain shows in solids."),
        ParamSpec::angle("wood_angle", 0.0).doc("Direction the grain runs."),
        ParamSpec::float("chatter", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("Gouge marks left in carved areas near the image."),
    ]
);

process_op!(
    LINOCUT, "linocut",
    "Linocut: dense, slightly mottled solids with hand-burnishing marks, crisp carved edges, and gouge marks in cleared areas.",
    Process::Linocut,
    ink: "black.", screen: "solid for line art, a line screen for a photograph or tints.", lpi: 40.0, angle: "45deg", grain: "0.1 mm", misregister: "0",
    gain: 0.1, mottle: 0.3, streaks: 0.0, banding: 0.0, pressure: 0.62, tooth: 0.5, absorbency: 0.25,
    opacity: 0.25, strength: 1.05,
    extra: [
        ParamSpec::float("chatter", 0.4).range(0.0, 1.0).sweep(0.0, 1.0).doc("Gouge marks left in carved areas near the image."),
        ParamSpec::float("burnish", 0.4).range(0.0, 1.0).sweep(0.0, 1.0).doc("Uneven pressure from rubbing the print by hand."),
    ]
);

/// Physical defaults per process, in millimeters and degrees, and the screens
/// `screen='auto'` picks for line art and for tones.
struct Physical {
    ink: &'static str,
    grain_mm: f64,
    misregister_mm: f64,
    angle_deg: f64,
    line_art: ScreenKind,
    tones: ScreenKind,
}

fn physical(p: Process) -> Physical {
    use ScreenKind::{Halftone, Lines, Solid, Stochastic};
    let f = |ink, grain_mm, misregister_mm, angle_deg, line_art, tones| Physical {
        ink,
        grain_mm,
        misregister_mm,
        angle_deg,
        line_art,
        tones,
    };
    match p {
        Process::Letterpress => f("black", 0.08, 0.0, 45.0, Solid, Halftone),
        Process::Riso => f("blue", 0.12, 0.35, 45.0, Stochastic, Stochastic),
        Process::Screenprint => f("black", 0.1, 0.12, 22.5, Solid, Halftone),
        Process::Offset => f("process_black", 0.03, 0.03, 45.0, Halftone, Halftone),
        Process::Newsprint => f("process_black", 0.06, 0.15, 45.0, Halftone, Halftone),
        Process::Photocopy => f("black", 0.06, 0.0, 45.0, Stochastic, Stochastic),
        Process::Stamp => f("red", 0.08, 0.0, 45.0, Solid, Halftone),
        Process::Woodblock => f("black", 0.1, 0.0, 45.0, Solid, Lines),
        Process::Linocut => f("black", 0.1, 0.0, 45.0, Solid, Lines),
        Process::Clean => f("black", 0.05, 0.0, 45.0, Halftone, Halftone),
    }
}

/// Screens a process accepts; 'auto' lets the art decide.
const PROCESS_SCREENS: &[&str] = &["auto", "solid", "halftone", "lines", "stochastic", "continuous"];

/// Most inks a print takes at once (as in `separate`).
const MAX_INKS: usize = 6;

/// The screen angle an ink conventionally takes, as an offset from black's: yellow
/// at 0, cyan and blues at 15, orange and browns at 30, greens and purples at 60,
/// reds, pinks and magentas at 75 degrees. Neutral inks keep black's angle.
fn ink_angle_offset(ink: Color) -> f64 {
    let ok = ink.to_oklab();
    if ok.a.hypot(ok.b) < 0.05 {
        return 0.0;
    }
    let hue = (ok.b.atan2(ok.a) as f64).to_degrees().rem_euclid(360.0);
    let deg = match hue {
        h if !(40.0..345.0).contains(&h) => 75.0,
        h if h < 80.0 => 30.0,
        h if h < 125.0 => 0.0,
        h if h < 180.0 => 60.0,
        h if h < 285.0 => 15.0,
        _ => 60.0,
    };
    (deg - 45.0) * DEG
}

fn f32p(p: &Params, name: &str) -> f32 {
    p.f(name) as f32
}

fn opt_len(p: &Params, name: &str, default_px: f64) -> f64 {
    if p.is_set(name) { p.len(name) } else { default_px }
}

fn has(p: &Params, spec: &OpSpec, name: &str) -> bool {
    spec.param(name).is_some() && p.is_set(name)
}

/// Reads the shared parameters into a plate template.
fn base_plate(spec: &OpSpec, p: &Params, process: Process, px_per_inch: f64, canvas: Rect) -> Plate {
    let phys = physical(process);
    let mm = px_per_inch / 25.4;
    let num = |name: &str, d: f32| if spec.param(name).is_some() { f32p(p, name) } else { d };
    let x = Extras {
        squash: num("squash", 0.0),
        deboss_px: if spec.param("deboss").is_some() { opt_len(p, "deboss", 0.12 * mm) } else { 0.0 },
        light: if spec.param("light_angle").is_some() { p.angle("light_angle") } else { -135.0 * DEG },
        mesh_px: if spec.param("mesh").is_some() { px_per_inch / p.f("mesh") } else { 0.0 },
        pinholes: num("pinholes", 0.0),
        ridge: num("ridge", 0.0),
        show_through: num("show_through", 0.0),
        contrast: num("contrast", 0.0),
        toner: num("toner", 0.0),
        burn_px: if spec.param("burn").is_some() { opt_len(p, "burn", 3.0 * mm) } else { 0.0 },
        hollow: num("hollow", 0.0),
        rock: num("rock", 0.0),
        double: num("double", 0.0),
        wood: num("wood", 0.0),
        wood_angle: if spec.param("wood_angle").is_some() { p.angle("wood_angle") } else { 0.0 },
        chatter: num("chatter", 0.0),
        burnish: num("burnish", 0.0),
    };
    Plate {
        process,
        ink: Color::BLACK,
        screen: match p.s("screen") {
            "auto" => phys.line_art,
            name => ScreenKind::from_name(name),
        },
        tones_screen: (p.s("screen") == "auto").then_some(phys.tones),
        dot: Dot::from_name(p.s("dot")),
        cell_px: px_per_inch / p.f("lpi"),
        angle: if p.is_set("angle") { p.angle("angle") } else { phys.angle_deg * DEG },
        grain_px: opt_len(p, "grain", phys.grain_mm * mm),
        shift: (p.len("shift_x"), p.len("shift_y")),
        rotate: p.angle("rotate"),
        gain: f32p(p, "gain"),
        prepress_gain: 0.0,
        mottle: f32p(p, "mottle"),
        streaks: f32p(p, "streaks"),
        banding: f32p(p, "banding"),
        pressure: f32p(p, "pressure"),
        paper_tooth: paper_field_arc(p, "tooth"),
        paper_height: paper_field_arc(p, "relative_height"),
        tooth: p.scalar("tooth"),
        absorbency: paper_field(p, "absorbency").unwrap_or_else(|| p.scalar("absorbency")),
        opacity: f32p(p, "opacity"),
        strength: f32p(p, "strength"),
        paper_seed: p.seed("seed"),
        plate_seed: 0,
        mm,
        canvas,
        x,
    }
}

/// One Field of the `paper=` dict (what `paper_sheet()` returns).
fn paper_field_arc(p: &Params, key: &str) -> Option<Arc<Field>> {
    let Value::Dict(items) = p.get("paper") else { return None };
    items.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
        Value::Field(f) => Some(f.clone()),
        _ => None,
    })
}

/// One Field of the `paper=` dict (what `paper_sheet()` returns), as a scalar.
fn paper_field(p: &Params, key: &str) -> Option<Scalar> {
    paper_field_arc(p, key).map(|field| Scalar::Field { field, scale: 1.0 })
}

/// Turns an `art=` value into a coverage field (Layers are read as camera-ready art).
fn coverage_of(v: &Value, layer: &Layer, what: &str) -> Result<Arc<Field>> {
    let f = match v {
        Value::Field(f) => f.clone(),
        Value::Layer(l) => Arc::new(separate::darkness(l)),
        Value::Array(a) if a.shape.len() == 2 => {
            Arc::new(Field::from_data(a.shape[1], a.shape[0], layer.extent(), a.data.clone()))
        }
        v => return Err(Error::type_(format!("{what} expects a Field, a Layer or a 2D array, got {}", v.type_name()))),
    };
    if f.width == 0 || f.height == 0 {
        return Err(Error::value(format!("{what} is empty ({} x {} samples)", f.width, f.height)));
    }
    Ok(f)
}

fn ink_key(c: Color) -> i64 {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as i64;
    (b(c.r) << 16) | (b(c.g) << 8) | b(c.b)
}

/// Screen angle offsets for the plates of a separation, by darkness rank.
const SPOT_ANGLES: [f64; 6] = [0.0, 30.0, -30.0, -45.0, 15.0, -15.0];

fn run_process(ctx: &mut OpCtx, p: &Params, process: Process) -> Result<Value> {
    let spec = process_spec(process);
    let px_per_inch = ctx.inch * ctx.density;
    let density = ctx.density;
    let canvas_hint = if ctx.canvas.w > 0.0 && ctx.canvas.h > 0.0 { ctx.canvas } else { ctx.extent };
    let layer = ctx.layer()?;
    let canvas = if canvas_hint.w > 0.0 && canvas_hint.h > 0.0 { canvas_hint } else { layer.extent() };
    let base = base_plate(spec, p, process, px_per_inch, canvas);
    let ink_arg = inks::parse(p.get("ink"))?;
    if let InkArg::Many(list) = &ink_arg {
        if list.len() > MAX_INKS {
            return Err(Error::value(format!("{}: at most {MAX_INKS} inks, got {}", spec.name, list.len())));
        }
    }
    if let Value::Layer(img) = p.get("art") {
        if img.width == 0 || img.height == 0 {
            return Err(Error::value(format!("{}: art is empty ({} x {} pixels)", spec.name, img.width, img.height)));
        }
    }
    let misregister = opt_len(p, "misregister", physical(process).misregister_mm * base.mm);
    let default_ink = inks::named(physical(process).ink).unwrap_or(Color::BLACK);

    // Which inks print which coverage, in printing order. A separated image keeps its
    // alpha apart and mixes the print with the stock by it afterwards.
    let area = match p.get("art") {
        Value::Layer(img) if separate::has_color(img) || matches!(ink_arg, InkArg::Cmyk | InkArg::Many(_)) => {
            separate::area(img)
        }
        _ => None,
    };
    let alpha = if area.is_some() { separate::Alpha::Area } else { separate::Alpha::Fold };
    let mut cmyk = false;
    let arts: Vec<(Color, Arc<Field>)> = match (p.get("art"), &ink_arg) {
        (Value::Layer(img), InkArg::Cmyk) => {
            cmyk = true;
            inks::process_inks().into_iter().zip(separate::cmyk(img, 1.0, alpha).into_iter().map(Arc::new)).collect()
        }
        (Value::Layer(img), InkArg::Many(list)) => {
            list.iter().copied().zip(separate::spot(img, list, alpha).into_iter().map(Arc::new)).collect()
        }
        (Value::Layer(img), InkArg::Auto) if separate::has_color(img) => match process {
            Process::Offset | Process::Newsprint => {
                cmyk = true;
                inks::process_inks()
                    .into_iter()
                    .zip(separate::cmyk(img, 1.0, alpha).into_iter().map(Arc::new))
                    .collect()
            }
            Process::Riso | Process::Screenprint => {
                let count = if process == Process::Riso { 2 } else { 3 };
                let palette: Vec<Color> = inks::AUTO_PALETTE.iter().filter_map(|n| inks::named(n)).collect();
                let chosen = separate::choose_inks(img, count, &palette);
                chosen.iter().copied().zip(separate::spot(img, &chosen, alpha).into_iter().map(Arc::new)).collect()
            }
            _ => vec![(default_ink, coverage_of(p.get("art"), layer, "art")?)],
        },
        (art, InkArg::One(c)) => vec![(*c, coverage_of(art, layer, "art")?)],
        (art, InkArg::Auto) => vec![(default_ink, coverage_of(art, layer, "art")?)],
        (_, _) => {
            return Err(Error::value(format!(
                "{}: a list of inks or 'cmyk' separates a color image; art must be a Layer, not a Field (a Field is one plate in one ink)",
                spec.name
            )));
        }
    };

    // Screen angles: CMYK in the usual arrangement, spot inks spread by darkness.
    let n = arts.len();
    let mut angles = vec![base.angle; n];
    if n == 1 && !cmyk && !p.is_set("angle") {
        angles[0] += ink_angle_offset(arts[0].0);
    } else if cmyk {
        angles = [-30.0, 30.0, -45.0, 0.0].iter().map(|d| base.angle + d * DEG).collect();
    } else if n > 1 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| separate::luminance(arts[a].0).total_cmp(&separate::luminance(arts[b].0)));
        for (rank, &i) in order.iter().enumerate() {
            angles[i] = base.angle + SPOT_ANGLES[rank % SPOT_ANGLES.len()] * DEG;
        }
    }

    let size_px = canvas.w.max(canvas.h) * density;
    // A photograph goes through prepress: its plates are thinned for the gain this
    // process usually has, and a separation assumes inks that mix, so it prints them
    // translucent.
    let from_image = matches!(p.get("art"), Value::Layer(_));
    let usual_gain = match spec.param("gain").map(|s| &s.default) {
        Some(DefaultValue::Float(g)) => *g as f32,
        _ => 0.0,
    };
    let separated = n > 1 || cmyk;
    let plates: Vec<(Plate, Arc<Field>)> = arts
        .into_iter()
        .enumerate()
        .map(|(i, (ink, art))| {
            let mut pl = base.clone();
            pl.ink = ink;
            pl.angle = angles[i];
            if from_image {
                pl.prepress_gain = usual_gain;
            }
            if separated {
                pl.opacity = pl.opacity.min(0.15);
            }
            pl.plate_seed = hash(pl.paper_seed, &[i as i64, ink_key(ink)]);
            if misregister > 0.0 {
                let s = pl.plate_seed;
                let theta = unit_f64(hash(s, &[1])) * TAU;
                let mag = misregister * (0.45 + 0.55 * unit_f64(hash(s, &[2])));
                pl.shift.0 += theta.cos() * mag;
                pl.shift.1 += theta.sin() * mag;
                pl.rotate += (unit_f64(hash(s, &[3])) - 0.5) * 1.2 * misregister / size_px.max(1.0);
            }
            (pl, art)
        })
        .collect();

    let back = if has(p, spec, "back") { Some(coverage_of(p.get("back"), layer, "back")?) } else { None };
    let refs: Vec<(Plate, &Field)> = plates.iter().map(|(pl, a)| (pl.clone(), a.as_ref())).collect();
    // Plates of one ink print the art's alpha as coverage; only separations need the area.
    let area = if separated { area } else { None };
    plate::print(layer, &refs, back.as_deref(), area.as_ref());
    Ok(Value::None)
}

/// Standalone halftone filter.
pub const HALFTONE: OpSpec = OpSpec {
    name: "halftone",
    family: "print",
    kind: OpKind::Filter,
    doc: "Turns the layer into a clean halftone: one ink from its tones (mono), or a CMYK separation with rosettes. Without paper= the background stays clear. Halftone an image: img.halftone(), or img.halftone(lpi=40, mode='cmyk', paper_color='white') for color.",
    params: &[
        ParamSpec::float("lpi", 25.0).range(1.0, 1000.0).sweep(5.0, 80.0).doc("Screen ruling in lines per inch."),
        ParamSpec::angle("angle", 45.0 * DEG).doc("Screen angle (the black plate's in CMYK)."),
        ParamSpec::choice("dot", DOT_NAMES, "round").doc("Dot shape."),
        ParamSpec::choice("screen", &["halftone", "lines", "stochastic"], "halftone")
            .doc("Dots, lines, or stochastic grain."),
        ParamSpec::choice("mode", &["mono", "cmyk"], "mono")
            .doc("One ink from the layer's tones, or four process inks."),
        ParamSpec::new("ink", ParamKind::Any, DefaultValue::Str("black"))
            .doc("Ink for mono: a preset ink name (as 'blue', a printing ink) or an exact '#hex' or dd.Color."),
        ParamSpec::color("paper_color", "white").doc(
            "Paper color under the dots, white by default; 'transparent' leaves clear screen dots for compositing.",
        ),
        ParamSpec::length("grain", 0.0)
            .optional()
            .range(0.0, 1e9)
            .doc("Grain size for the stochastic screen (default a third of a halftone cell)."),
        ParamSpec::float("gain", 0.0)
            .range(-0.5, 0.5)
            .sweep(0.0, 0.35)
            .doc("Dot gain: how much a 50% screen tone darkens on press."),
    ],
    run: halftone_op,
};

fn halftone_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let px_per_inch = ctx.inch * ctx.density;
    let cell_px = px_per_inch / p.f("lpi");
    let mm = px_per_inch / 25.4;
    let ink = inks::color(p.get("ink"))?;
    let paper = p.color("paper_color");
    let cmyk = p.s("mode") == "cmyk";
    let seed = ctx.seed;
    let canvas_hint = if ctx.canvas.w > 0.0 && ctx.canvas.h > 0.0 { ctx.canvas } else { ctx.extent };
    let layer = ctx.layer()?;
    let canvas = if canvas_hint.w > 0.0 && canvas_hint.h > 0.0 { canvas_hint } else { layer.extent() };
    let template = Plate {
        process: Process::Clean,
        ink,
        screen: ScreenKind::from_name(p.s("screen")),
        tones_screen: None,
        dot: Dot::from_name(p.s("dot")),
        cell_px,
        angle: p.angle("angle"),
        grain_px: opt_len(p, "grain", cell_px / 3.0),
        shift: (0.0, 0.0),
        rotate: 0.0,
        gain: f32p(p, "gain"),
        prepress_gain: 0.0,
        mottle: 0.0,
        streaks: 0.0,
        banding: 0.0,
        pressure: 1.0,
        paper_tooth: None,
        paper_height: None,
        tooth: Scalar::Const(0.0),
        absorbency: Scalar::Const(0.0),
        opacity: 0.0,
        strength: 1.0,
        paper_seed: seed,
        plate_seed: seed,
        mm,
        canvas,
        x: Extras::default(),
    };
    let arts: Vec<(Color, Field)> = if cmyk {
        inks::process_inks().into_iter().zip(separate::cmyk(layer, 1.0, separate::Alpha::Fold)).collect()
    } else {
        vec![(ink, separate::darkness(layer))]
    };
    let offsets = [-30.0, 30.0, -45.0, 0.0];
    let plates: Vec<(Plate, &Field)> = arts
        .iter()
        .enumerate()
        .map(|(i, (c, f))| {
            let mut pl = template.clone();
            pl.ink = *c;
            pl.plate_seed = hash(seed, &[i as i64]);
            if cmyk {
                pl.angle += offsets[i] * DEG;
            }
            (pl, f)
        })
        .collect();
    if paper.a > 0.0 {
        layer.fill(paper);
    } else {
        layer.data.fill(0.0);
    }
    plate::print(layer, &plates, None, None);
    Ok(Value::None)
}

/// Color separation.
pub const SEPARATE: OpSpec = OpSpec {
    name: "separate",
    family: "print",
    kind: OpKind::Constructor,
    doc: "Splits an image into ink coverages for printing: a list of {'ink': '#rrggbb', 'coverage': Field}, in printing order. Pass inks, 'cmyk', or nothing to choose count inks automatically.",
    params: &[
        ParamSpec::layer("image").required().doc("The image to separate."),
        ParamSpec::new("inks", ParamKind::Any, DefaultValue::None).doc(
            "A list of ink names or colors, or 'cmyk'. When not given, the best inks are chosen from the spot palette.",
        ),
        ParamSpec::int("count", 2).range(1.0, 4.0).doc("How many inks to choose automatically."),
        ParamSpec::float("black", 1.0)
            .range(0.0, 1.0)
            .doc("CMYK only: how much of the gray component the black plate carries."),
    ],
    run: separate_op,
};

fn separate_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let img = p.layer("image").ok_or_else(|| Error::type_("separate() needs image="))?;
    let (inks, fields): (Vec<Color>, Vec<Field>) = match inks::parse(p.get("inks"))? {
        InkArg::Cmyk => (inks::process_inks().to_vec(), separate::cmyk(img, p.f("black") as f32, Alpha::Fold)),
        InkArg::One(c) => (vec![c], separate::spot(img, &[c], Alpha::Fold)),
        InkArg::Many(list) => {
            if list.len() > 6 {
                return Err(Error::value("separate: at most six inks"));
            }
            let f = separate::spot(img, &list, Alpha::Fold);
            (list, f)
        }
        InkArg::Auto => {
            let palette: Vec<Color> = inks::AUTO_PALETTE.iter().filter_map(|n| inks::named(n)).collect();
            let chosen = separate::choose_inks(img, p.i("count") as usize, &palette);
            let f = separate::spot(img, &chosen, Alpha::Fold);
            (chosen, f)
        }
    };
    Ok(Value::List(
        inks.into_iter()
            .zip(fields)
            .map(|(c, f)| {
                Value::Dict(vec![
                    ("ink".to_string(), Value::Str(inks::to_hex(c))),
                    ("coverage".to_string(), Value::Field(Arc::new(f))),
                ])
            })
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Rect;
    use doodla_core::op::{Env, Target};

    fn reg() -> Registry {
        let mut r = Registry::new();
        register(&mut r);
        r
    }

    fn env() -> Env {
        Env { inch: 100.0, seed: 3, ..Default::default() }
    }

    fn square_art(w: usize) -> Arc<Field> {
        square_art_in(w, w as f64)
    }

    fn square_art_in(w: usize, size: f64) -> Arc<Field> {
        let mut data = vec![0.0; w * w];
        for y in w / 4..3 * w / 4 {
            for x in w / 4..3 * w / 4 {
                data[y * w + x] = 1.0;
            }
        }
        Arc::new(Field::from_data(w, w, Rect::new(0.0, 0.0, size, size), data))
    }

    fn call(r: &Registry, op: &str, l: &mut Layer, args: Vec<(&str, Value)>) {
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        r.call(op, Target::Layer(l), args, env()).unwrap();
    }

    #[test]
    fn every_process_prints_ink_inside_and_not_outside() {
        let r = reg();
        let w = 96;
        for op in [
            "letterpress",
            "riso",
            "screenprint",
            "offset_print",
            "newsprint",
            "photocopy",
            "stamp",
            "woodblock",
            "linocut",
        ] {
            let mut l = Layer::filled(w, w, 4.0, Color::WHITE);
            let mut args = vec![("art", Value::Field(square_art_in(w, w as f64 / 4.0)))];
            match op {
                "photocopy" => args.push(("burn", Value::Float(0.0))),
                "newsprint" => args.push(("show_through", Value::Float(0.0))),
                _ => {}
            }
            call(&r, op, &mut l, args);
            let mean = |x0: usize, x1: usize| {
                let mut s = 0.0;
                for y in x0..x1 {
                    for x in x0..x1 {
                        s += l.pixel(x, y)[1];
                    }
                }
                s / ((x1 - x0) * (x1 - x0)) as f32
            };
            let inside = mean(w / 4 + 6, 3 * w / 4 - 6);
            let corner = mean(0, 8);
            assert!(inside < 0.55, "{op}: inside {inside}");
            assert!(corner > 0.8, "{op}: outside {corner}");
        }
    }

    #[test]
    fn deterministic_across_thread_counts() {
        let r = reg();
        let run = |threads| {
            doodla_core::par::with_threads(threads, || {
                let mut l = Layer::filled(80, 64, 3.0, Color::WHITE);
                call(
                    &r,
                    "riso",
                    &mut l,
                    vec![("art", Value::Field(square_art(64))), ("ink", Value::Str("pink".into()))],
                );
                call(&r, "letterpress", &mut l, vec![("art", Value::Field(square_art(64)))]);
                std::mem::take(&mut l.data)
            })
        };
        assert_eq!(run(1), run(5));
    }

    #[test]
    fn color_image_offset_prints_in_cmyk() {
        let r = reg();
        let mut img = Layer::new(32, 32, 1.0);
        for y in 0..32 {
            for x in 0..32 {
                img.set_pixel(x, y, Color::rgb(x as f32 / 31.0, 0.3, 1.0 - y as f32 / 31.0).premultiplied());
            }
        }
        let mut l = Layer::filled(32, 32, 1.0, Color::WHITE);
        call(&r, "offset_print", &mut l, vec![("art", Value::Layer(Arc::new(img)))]);
        let px = l.pixel(28, 4);
        assert!(px[0] > px[1], "reddish corner stays reddish: {px:?}");
    }

    #[test]
    fn separate_returns_inks_and_fields() {
        let r = reg();
        let img = Arc::new(Layer::filled(8, 8, 1.0, Color::rgb(0.9, 0.3, 0.5)));
        let out = r
            .call(
                "separate",
                Target::None,
                vec![("image".into(), Value::Layer(img)), ("count".into(), Value::Int(2))],
                env(),
            )
            .unwrap();
        let Value::List(items) = out else { panic!() };
        assert_eq!(items.len(), 2);
        assert!(matches!(&items[0], Value::Dict(d) if d[0].0 == "ink" && matches!(d[1].1, Value::Field(_))));
    }

    #[test]
    fn halftone_filter_keeps_the_mean_tone() {
        let r = reg();
        let mut l = Layer::filled(128, 128, 1.0, Color::rgb(0.5, 0.5, 0.5));
        call(&r, "halftone", &mut l, vec![("lpi", Value::Float(10.0)), ("paper_color", Value::Str("white".into()))]);
        let mean_lin: f32 =
            l.data.chunks_exact(4).map(|p| doodla_core::color::srgb_to_linear(p[0])).sum::<f32>() / (128.0 * 128.0);
        let target = doodla_core::color::srgb_to_linear(0.5);
        // Black ink is not perfectly black, so the print is a touch lighter.
        assert!((mean_lin - target).abs() < 0.04, "{mean_lin} vs {target}");
    }

    #[test]
    fn reach_is_bounded_unless_the_whole_image_decides() {
        let env = Env { inch: 100.0, density: 3.0, seed: 3, ..Default::default() };
        let reach = |op: &str, args: Vec<(&str, Value)>| {
            let spec = [LETTERPRESS, RISO, SCREENPRINT, OFFSET, NEWSPRINT, PHOTOCOPY, STAMP, WOODBLOCK, LINOCUT]
                .into_iter()
                .find(|s| s.name == op)
                .unwrap();
            let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
            let p = doodla_core::op::bind(&spec, args, &env).unwrap();
            let process = match op {
                "letterpress" => Process::Letterpress,
                "riso" => Process::Riso,
                "screenprint" => Process::Screenprint,
                "offset_print" => Process::Offset,
                "newsprint" => Process::Newsprint,
                "photocopy" => Process::Photocopy,
                "stamp" => Process::Stamp,
                "woodblock" => Process::Woodblock,
                _ => Process::Linocut,
            };
            process_reach(&p, process)
        };
        let art = || ("art", Value::Field(square_art(16)));
        // 300 pixels per inch: about 12 pixels per millimeter.
        for op in ["letterpress", "riso", "screenprint", "offset_print", "photocopy", "stamp", "woodblock", "linocut"] {
            let r = reach(op, vec![art()]);
            assert!(r.is_finite() && r < 200.0, "{op}: {r}");
        }
        let photo = Value::Layer(Arc::new(Layer::filled(8, 8, 1.0, Color::rgb(0.9, 0.3, 0.5))));
        assert!(reach("riso", vec![("art", photo.clone())]).is_infinite(), "automatic inks read the whole image");
        assert!(reach("riso", vec![("art", photo), ("ink", Value::Str("cmyk".into()))]).is_finite());
        assert!(reach("newsprint", vec![art()]).is_infinite(), "the mirrored reverse side");
        assert!(reach("newsprint", vec![art(), ("show_through", Value::Float(0.0))]).is_finite());
        assert!(reach("offset_print", vec![art(), ("rotate", Value::Float(0.01))]).is_infinite());
    }

    #[test]
    fn a_field_with_many_inks_is_an_error() {
        let r = reg();
        let mut l = Layer::filled(8, 8, 1.0, Color::WHITE);
        let inks = Value::List(vec![Value::Str("pink".into()), Value::Str("blue".into())]);
        let args = vec![("art".to_string(), Value::Field(square_art(8))), ("ink".to_string(), inks)];
        let e = r.call("riso", Target::Layer(&mut l), args, env()).unwrap_err();
        assert!(e.message.contains("one plate"), "{}", e.message);
    }
}
