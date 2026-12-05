//! Flowing single-stroke script alphabet designed to be bent from neon tubing.
//!
//! Coordinates share the block font's 6-unit capital height (`y = 0` cap top, `y = 6`
//! baseline, y down). Lowercase x-height spans `y = 2.6..6.0`, ascenders reach `0.0`,
//! and descenders reach `8.4`. Adjacent glyphs with matching join points merge into
//! continuous C1-smooth cubic Bezier runs, avoiding unnecessary blacked-out crossovers.

/// How a glyph connects to its left or right neighbor.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Join {
    /// Stands on its own on this side.
    Break,
    /// Connects near the baseline (`y ~ 5.0`).
    Low,
    /// Connects near the x-height (`y ~ 3.1`, e.g. exits of `b`, `o`, `v`, `w`).
    High,
}

struct Glyph {
    adv: f64,
    entry: Join,
    exit: Join,
    /// Mini-SVG path commands (`M`, `L`, `Q`, `C`, `S`), with secondary strokes
    /// (crossbars, dots, accents) separated by `;`.
    strokes: &'static str,
}

const fn g(adv: f64, entry: Join, exit: Join, strokes: &'static str) -> Glyph {
    Glyph { adv, entry, exit, strokes }
}

fn glyph(c: char) -> Option<Glyph> {
    use Join::{Break as None, High, Low};
    Some(match c {
        // ---- Uppercase A-Z ----
        'A' => g(
            5.0,
            None,
            Low,
            "M 0.3,5.9 C 1.0,4.0 1.9,1.6 2.7,0.1 C 3.4,1.7 4.0,4.0 4.3,5.4 C 4.4,5.9 4.7,5.6 5.0,5.0; M 1.1,4.0 Q 2.6,3.7 4.0,3.9",
        ),
        'B' => g(
            4.8,
            None,
            None,
            "M 0.6,5.8 C 0.8,4.0 1.1,1.9 1.4,0.2 C 2.7,-0.1 4.3,0.4 4.3,1.6 C 4.3,2.6 3.1,3.0 1.9,3.0 C 3.4,3.1 4.6,3.8 4.4,4.9 C 4.2,6.0 2.3,6.2 0.9,5.8",
        ),
        'C' => g(
            4.6,
            None,
            Low,
            "M 4.3,1.1 C 3.8,0.1 2.4,-0.1 1.4,0.8 C 0.3,1.8 0.1,4.3 1.1,5.4 C 2.0,6.3 3.7,6.0 4.6,5.0",
        ),
        'D' => g(
            4.9,
            None,
            None,
            "M 1.4,0.3 C 1.2,2.2 0.9,4.2 0.7,5.8 C 2.3,6.1 4.6,5.4 4.6,3.0 C 4.6,0.7 2.8,-0.1 0.8,0.4",
        ),
        'E' => g(
            4.5,
            None,
            Low,
            "M 4.2,0.9 C 3.6,-0.1 1.7,-0.1 1.1,1.1 C 0.6,2.1 1.4,2.9 2.7,2.9 C 1.3,3.0 0.2,4.0 0.6,5.2 C 1.0,6.2 3.3,6.1 4.5,5.0",
        ),
        'F' => g(
            4.4,
            None,
            None,
            "M 0.7,0.8 Q 2.6,-0.1 4.4,0.4; M 2.4,0.4 C 2.1,2.2 1.8,4.1 1.5,5.5 C 1.3,6.1 0.6,6.0 0.4,5.4; M 1.0,3.2 Q 2.3,3.0 3.5,3.0",
        ),
        'G' => g(
            4.8,
            None,
            Low,
            "M 4.2,1.0 C 3.6,0.0 2.0,-0.1 1.1,0.9 C 0.1,2.0 0.1,4.6 1.2,5.6 C 2.2,6.4 3.7,5.7 4.0,4.0 C 4.1,3.5 3.4,3.4 2.6,3.5 C 3.3,3.5 4.0,3.7 4.0,4.7 C 4.0,5.7 4.3,5.8 4.8,5.0",
        ),
        'H' => g(
            4.9,
            None,
            Low,
            "M 4.2,0.2 C 3.9,2.1 3.7,4.1 3.7,5.5 C 3.8,6.1 4.4,5.7 4.9,5.0; M 1.0,3.2 Q 2.5,2.9 4.0,3.0; M 1.3,0.2 C 1.1,2.1 0.8,4.0 0.6,5.9",
        ),
        'I' => g(
            3.3,
            None,
            None,
            "M 1.0,0.6 Q 2.2,0.0 3.2,0.4 C 2.6,1.9 2.2,3.8 1.9,5.4 C 1.7,6.1 0.8,6.1 0.4,5.4",
        ),
        'J' => g(
            3.8,
            None,
            None,
            "M 1.2,0.6 Q 2.6,0.0 3.7,0.3 C 3.3,2.2 3.0,4.3 2.7,5.7 C 2.4,6.7 1.0,6.6 0.4,5.4",
        ),
        'K' => g(
            4.8,
            None,
            Low,
            "M 4.3,0.3 C 3.3,1.5 2.1,2.7 1.0,3.3 C 2.1,3.6 3.1,4.7 3.7,5.7 C 4.0,6.1 4.4,5.7 4.8,5.0; M 1.2,0.2 C 1.0,2.1 0.8,4.0 0.6,5.9",
        ),
        'L' => g(
            4.5,
            None,
            Low,
            "M 2.3,0.1 C 1.4,0.0 1.2,1.5 1.1,3.2 C 1.0,4.5 0.9,5.5 0.6,5.9 C 1.5,5.9 2.9,6.0 3.8,5.8 C 4.2,5.7 4.4,5.4 4.5,5.0",
        ),
        'M' => g(
            5.8,
            None,
            Low,
            "M 0.3,5.9 C 0.7,4.0 1.2,1.6 1.5,0.2 C 1.9,1.8 2.2,3.6 2.5,4.9 C 3.0,3.4 3.6,1.6 4.1,0.2 C 4.3,2.0 4.5,4.1 4.7,5.5 C 4.8,6.1 5.3,5.7 5.8,5.0",
        ),
        'N' => g(
            5.0,
            None,
            None,
            "M 0.4,5.9 C 0.8,4.0 1.2,1.6 1.5,0.2 C 2.3,2.1 3.1,4.1 3.8,5.8 C 4.2,4.0 4.5,1.8 4.8,0.2",
        ),
        'O' => g(
            4.8,
            None,
            None,
            "M 2.8,0.1 C 1.3,-0.1 0.2,1.6 0.3,3.6 C 0.4,5.3 1.5,6.2 2.8,6.0 C 4.1,5.7 4.7,4.0 4.6,2.1 C 4.5,0.7 3.7,0.2 2.8,0.1",
        ),
        'P' => g(
            4.6,
            None,
            None,
            "M 0.7,5.9 C 0.9,4.0 1.2,1.9 1.5,0.2 C 2.8,-0.1 4.4,0.4 4.4,1.8 C 4.4,3.1 2.9,3.6 1.2,3.4",
        ),
        'Q' => g(
            5.0,
            None,
            None,
            "M 2.8,0.1 C 1.3,-0.1 0.2,1.6 0.3,3.6 C 0.4,5.3 1.5,6.2 2.8,6.0 C 4.1,5.7 4.7,4.0 4.6,2.1 C 4.5,0.7 3.7,0.2 2.8,0.1; M 2.6,4.6 C 3.3,5.1 3.9,6.2 4.9,5.5",
        ),
        'R' => g(
            4.9,
            None,
            Low,
            "M 0.7,5.9 C 0.9,4.0 1.2,1.9 1.5,0.2 C 2.8,-0.1 4.3,0.4 4.3,1.7 C 4.3,2.9 2.9,3.4 1.4,3.3 C 2.5,3.5 3.4,4.7 3.9,5.7 C 4.2,6.1 4.6,5.7 4.9,5.0",
        ),
        'S' => g(
            4.5,
            None,
            None,
            "M 4.1,1.0 C 3.8,0.1 2.4,-0.2 1.5,0.5 C 0.6,1.2 0.8,2.3 2.2,2.9 C 3.7,3.5 4.4,4.5 3.6,5.4 C 2.8,6.2 1.1,6.2 0.4,5.2",
        ),
        'T' => g(
            4.6,
            None,
            None,
            "M 0.4,0.8 Q 2.4,-0.1 4.6,0.4; M 2.5,0.3 C 2.2,2.2 1.9,4.2 1.7,5.6 C 1.6,6.1 1.0,6.1 0.7,5.6",
        ),
        'U' => g(
            4.9,
            None,
            Low,
            "M 0.9,0.3 C 0.7,2.2 0.5,4.5 1.1,5.5 C 1.8,6.3 3.2,5.8 3.7,4.1 C 4.0,2.7 4.2,1.2 4.3,0.2 C 4.1,2.2 3.9,4.4 4.0,5.5 C 4.1,6.1 4.5,5.7 4.9,5.0",
        ),
        'V' => g(
            4.7,
            None,
            None,
            "M 0.5,0.3 C 1.0,2.2 1.5,4.4 2.1,5.9 C 3.0,4.3 3.9,2.1 4.5,0.2",
        ),
        'W' => g(
            5.7,
            None,
            None,
            "M 0.4,0.3 C 0.8,2.3 1.1,4.4 1.5,5.9 C 2.0,4.4 2.5,2.7 2.8,1.5 C 3.2,2.9 3.5,4.5 3.9,5.9 C 4.5,4.3 5.0,2.1 5.4,0.2",
        ),
        'X' => g(
            4.7,
            None,
            Low,
            "M 0.7,0.3 C 1.7,2.0 2.9,4.2 3.7,5.6 C 4.0,6.1 4.4,5.7 4.7,5.0; M 4.3,0.3 C 3.1,2.0 1.8,4.0 0.5,5.9",
        ),
        'Y' => g(
            4.6,
            None,
            None,
            "M 0.6,0.3 C 0.8,2.0 1.2,3.5 2.1,3.5 C 3.0,3.5 3.7,2.0 4.1,0.3 C 3.7,2.5 3.4,5.2 3.0,7.2 C 2.7,8.4 1.5,8.4 1.4,7.4 C 1.3,6.4 2.5,5.6 3.9,5.1",
        ),
        'Z' => g(
            4.7,
            None,
            Low,
            "M 0.7,0.7 Q 2.5,0.0 4.3,0.4 C 3.0,2.1 1.7,4.0 0.5,5.8 Q 2.2,6.0 3.8,5.8 C 4.2,5.7 4.5,5.4 4.7,5.0",
        ),

        // ---- Lowercase a-z ----
        'a' => g(
            3.9,
            None,
            Low,
            "M 3.0,3.2 C 2.6,2.5 1.2,2.4 0.5,3.5 C -0.1,4.5 0.4,6.0 1.6,6.0 C 2.5,6.0 3.0,4.7 3.1,2.9 C 3.0,4.3 2.9,5.4 3.1,5.8 C 3.3,6.1 3.6,5.6 3.9,5.0",
        ),
        'b' => g(
            3.7,
            Low,
            High,
            "M 0.0,5.0 C 0.8,3.7 1.9,1.3 1.7,0.3 C 1.5,-0.1 0.7,0.1 0.6,1.1 C 0.5,2.6 0.4,4.6 0.6,5.4 C 0.9,6.2 2.3,6.2 2.9,5.3 C 3.5,4.5 3.4,3.1 2.6,2.9 C 2.1,2.8 2.4,3.4 3.7,3.1",
        ),
        'c' => g(
            3.4,
            None,
            Low,
            "M 2.9,3.2 C 2.5,2.5 1.2,2.5 0.6,3.5 C 0.0,4.5 0.5,6.0 1.8,6.0 C 2.5,6.0 3.0,5.6 3.4,5.0",
        ),
        'd' => g(
            4.0,
            None,
            Low,
            "M 3.0,3.2 C 2.5,2.5 1.1,2.5 0.5,3.5 C -0.1,4.6 0.4,6.0 1.6,6.0 C 2.6,6.0 3.0,4.4 3.3,0.2 C 3.1,2.4 3.0,4.7 3.1,5.7 C 3.2,6.1 3.7,5.7 4.0,5.0",
        ),
        'e' => g(
            3.4,
            Low,
            Low,
            "M 0.0,5.0 C 1.0,4.7 2.7,4.0 2.7,3.2 C 2.7,2.5 1.5,2.4 0.9,3.3 C 0.2,4.3 0.6,6.0 1.9,6.0 C 2.6,6.0 3.0,5.6 3.4,5.0",
        ),
        'f' => g(
            3.3,
            Low,
            Low,
            "M 0.0,5.0 C 0.8,3.8 2.3,1.3 2.1,0.3 C 1.9,-0.1 1.1,0.1 1.0,1.3 C 0.9,3.2 0.9,6.5 0.9,7.8 C 0.9,8.6 2.0,8.5 2.2,7.5 C 2.3,6.7 1.6,5.8 1.3,5.5 C 1.9,5.4 2.7,5.3 3.3,5.0",
        ),
        'g' => g(
            3.9,
            None,
            Low,
            "M 3.0,3.2 C 2.5,2.5 1.1,2.5 0.5,3.5 C -0.1,4.6 0.4,6.0 1.6,6.0 C 2.5,6.0 2.9,4.7 3.0,2.9 C 2.9,4.7 2.8,7.0 2.5,7.9 C 2.2,8.6 1.0,8.6 0.9,7.8 C 0.8,6.9 2.3,5.8 3.9,5.0",
        ),
        'h' => g(
            3.9,
            Low,
            Low,
            "M 0.0,5.0 C 0.7,3.7 1.8,1.3 1.6,0.3 C 1.4,-0.1 0.6,0.1 0.5,1.2 C 0.4,2.8 0.5,4.6 0.6,5.9 C 0.9,4.2 1.5,2.7 2.3,2.7 C 3.0,2.7 2.9,4.4 2.9,5.5 C 2.9,6.1 3.5,5.7 3.9,5.0",
        ),
        'i' => g(
            2.3,
            Low,
            Low,
            "M 0.0,5.0 C 0.5,4.3 1.0,3.4 1.1,2.8 C 1.0,3.9 1.0,5.0 1.1,5.6 C 1.2,6.1 1.8,5.7 2.3,5.0; M 1.1,1.05 L 1.25,1.55",
        ),
        'j' => g(
            2.5,
            Low,
            Low,
            "M 0.0,5.0 C 0.6,4.2 1.2,3.4 1.4,2.8 C 1.4,4.5 1.4,6.8 1.2,7.9 C 1.0,8.6 -0.1,8.5 -0.1,7.7 C 0.0,6.8 1.3,5.8 2.5,5.0; M 1.4,1.05 L 1.55,1.55",
        ),
        'k' => g(
            3.7,
            Low,
            Low,
            "M 0.0,5.0 C 0.7,3.7 1.7,1.3 1.5,0.3 C 1.3,-0.1 0.5,0.1 0.5,1.2 C 0.5,2.8 0.5,4.6 0.6,5.9 C 0.9,4.3 1.6,2.7 2.4,2.7 C 3.1,2.7 3.1,3.7 2.3,4.1 C 1.7,4.4 1.3,4.4 1.5,4.5 C 2.1,4.7 2.5,5.4 2.8,5.8 C 3.1,6.1 3.4,5.6 3.7,5.0",
        ),
        'l' => g(
            2.5,
            Low,
            Low,
            "M 0.0,5.0 C 0.7,3.7 1.9,1.3 1.7,0.3 C 1.5,-0.1 0.7,0.1 0.6,1.2 C 0.5,2.8 0.6,4.7 0.9,5.6 C 1.1,6.1 1.9,5.8 2.5,5.0",
        ),
        'm' => g(
            5.5,
            Low,
            Low,
            "M 0.0,5.0 C 0.3,3.9 0.6,2.7 1.2,2.7 C 1.7,2.7 1.7,4.2 1.6,5.8 C 1.8,4.1 2.2,2.7 2.9,2.7 C 3.4,2.7 3.3,4.2 3.2,5.8 C 3.4,4.1 3.9,2.7 4.5,2.7 C 5.0,2.7 4.8,4.4 4.7,5.5 C 4.7,6.1 5.1,5.7 5.5,5.0",
        ),
        'n' => g(
            4.0,
            Low,
            Low,
            "M 0.0,5.0 C 0.4,3.8 0.7,2.7 1.3,2.7 C 1.8,2.7 1.7,4.2 1.6,5.8 C 1.9,4.1 2.3,2.7 3.0,2.7 C 3.5,2.7 3.3,4.4 3.2,5.5 C 3.2,6.1 3.6,5.7 4.0,5.0",
        ),
        'o' => g(
            3.7,
            None,
            High,
            "M 2.9,3.1 C 2.5,2.5 1.2,2.5 0.6,3.6 C 0.0,4.6 0.6,6.0 1.8,6.0 C 2.9,6.0 3.4,4.5 2.9,3.1 C 2.7,2.8 3.1,3.2 3.7,3.1",
        ),
        'p' => g(
            3.9,
            Low,
            Low,
            "M 0.0,5.0 C 0.5,4.0 0.8,3.1 0.9,2.7 C 0.8,4.5 0.8,6.7 0.7,8.2 C 0.8,6.2 1.0,3.2 2.1,2.7 C 3.1,2.5 3.5,3.8 3.1,4.9 C 2.7,5.9 1.6,6.1 1.2,5.5 C 1.7,6.1 3.1,5.9 3.9,5.0",
        ),
        'q' => g(
            4.0,
            None,
            Low,
            "M 3.0,3.2 C 2.5,2.5 1.1,2.5 0.5,3.5 C -0.1,4.6 0.4,6.0 1.6,6.0 C 2.5,6.0 2.9,4.6 3.0,2.9 C 2.9,4.8 2.8,6.9 2.8,8.1 C 2.8,8.6 3.8,8.3 3.7,7.4 C 3.6,6.6 3.1,6.0 4.0,5.0",
        ),
        'r' => g(
            3.1,
            Low,
            Low,
            "M 0.0,5.0 C 0.6,4.1 1.0,3.1 1.1,2.7 C 1.4,2.5 2.0,2.9 2.4,2.8 C 2.2,3.8 2.0,5.0 2.2,5.6 C 2.4,6.1 2.8,5.6 3.1,5.0",
        ),
        's' => g(
            3.3,
            Low,
            Low,
            "M 0.0,5.0 C 0.7,4.1 1.4,3.1 1.6,2.6 C 2.3,3.3 2.9,4.3 2.5,5.3 C 2.1,6.1 0.9,6.1 0.7,5.5 C 1.3,6.0 2.6,5.8 3.3,5.0",
        ),
        't' => g(
            2.8,
            Low,
            Low,
            "M 0.0,5.0 C 0.6,3.8 1.1,2.0 1.3,0.7 C 1.2,2.2 1.1,4.4 1.3,5.5 C 1.5,6.1 2.3,5.8 2.8,5.0; M 0.4,2.6 Q 1.4,2.45 2.4,2.5",
        ),
        'u' => g(
            3.9,
            Low,
            Low,
            "M 0.0,5.0 C 0.5,4.1 0.8,3.3 0.9,2.8 C 0.7,4.2 0.7,6.0 1.7,6.0 C 2.5,6.0 2.8,4.4 3.0,2.8 C 2.9,4.2 2.8,5.3 3.1,5.8 C 3.3,6.1 3.6,5.6 3.9,5.0",
        ),
        'v' => g(
            3.7,
            Low,
            High,
            "M 0.0,5.0 C 0.4,3.9 0.7,2.7 1.1,2.8 C 1.3,4.2 1.4,6.0 2.0,6.0 C 2.7,6.0 3.1,4.3 3.1,2.9 C 3.1,3.2 3.4,3.2 3.7,3.1",
        ),
        'w' => g(
            5.1,
            Low,
            High,
            "M 0.0,5.0 C 0.4,4.0 0.7,3.1 0.9,2.8 C 0.8,4.3 0.9,6.0 1.7,6.0 C 2.4,6.0 2.7,4.3 2.8,2.9 C 2.7,4.3 2.9,6.0 3.6,6.0 C 4.3,6.0 4.6,4.3 4.6,2.9 C 4.6,3.2 4.8,3.2 5.1,3.1",
        ),
        'x' => g(
            3.9,
            Low,
            Low,
            "M 0.0,5.0 C 0.4,3.7 0.9,2.6 1.5,2.7 C 2.1,2.8 2.4,5.1 3.0,5.9 C 3.3,6.1 3.6,5.6 3.9,5.0; M 3.2,2.7 C 2.4,3.8 1.6,4.9 0.8,5.9",
        ),
        'y' => g(
            3.9,
            Low,
            Low,
            "M 0.0,5.0 C 0.5,4.1 0.8,3.2 0.9,2.8 C 0.7,4.2 0.8,6.0 1.8,6.0 C 2.6,6.0 2.9,4.4 3.0,2.8 C 2.9,4.7 2.8,7.0 2.5,8.0 C 2.2,8.6 1.0,8.6 0.9,7.8 C 0.8,6.9 2.3,5.8 3.9,5.0",
        ),
        'z' => g(
            3.6,
            Low,
            Low,
            "M 0.0,5.0 C 0.4,3.8 0.9,2.7 1.8,2.7 C 2.6,2.7 2.8,3.4 2.1,4.2 C 1.4,4.9 2.7,5.5 2.6,7.1 C 2.5,8.5 1.1,8.6 1.0,7.7 C 0.9,6.8 2.2,5.8 3.6,5.0",
        ),

        // ---- Digits 0-9 ----
        '0' => g(
            4.2,
            None,
            None,
            "M 2.3,0.1 C 0.9,0.1 0.3,1.8 0.4,3.5 C 0.5,5.1 1.2,6.0 2.2,6.0 C 3.3,6.0 3.9,4.4 3.8,2.5 C 3.7,0.9 3.1,0.1 2.3,0.1",
        ),
        '1' => g(3.2, None, None, "M 0.8,1.2 Q 1.7,0.6 2.1,0.1 C 2.0,2.0 1.9,4.0 1.8,5.9; M 0.8,5.9 Q 1.8,5.9 2.8,5.9"),
        '2' => g(
            4.2,
            None,
            None,
            "M 0.7,1.4 C 0.9,0.2 2.4,-0.2 3.3,0.4 C 4.1,1.0 3.9,2.3 2.8,3.3 C 1.8,4.2 0.8,5.0 0.4,5.9 Q 2.1,5.7 3.9,5.9",
        ),
        '3' => g(
            4.2,
            None,
            None,
            "M 0.8,1.1 C 1.2,0.1 2.9,-0.1 3.5,0.8 C 4.0,1.6 3.2,2.7 1.8,2.9 C 3.3,3.0 4.1,3.9 3.6,5.0 C 3.1,6.1 1.2,6.3 0.5,5.3",
        ),
        '4' => g(
            4.3,
            None,
            None,
            "M 3.0,5.9 C 3.0,3.9 3.1,1.9 3.1,0.1 C 2.2,1.5 1.1,2.9 0.3,4.1 Q 2.1,4.0 4.0,4.0",
        ),
        '5' => g(
            4.2,
            None,
            None,
            "M 3.8,0.2 Q 2.5,0.2 1.2,0.3 C 1.0,1.2 0.9,2.1 0.8,2.9 C 1.9,2.3 3.7,2.8 3.7,4.2 C 3.7,5.7 1.9,6.4 0.5,5.4",
        ),
        '6' => g(
            4.2,
            None,
            None,
            "M 3.5,0.7 C 2.8,-0.2 1.3,0.1 0.8,1.5 C 0.2,3.1 0.2,5.3 1.5,5.9 C 2.7,6.3 3.8,5.3 3.6,4.0 C 3.4,2.8 1.7,2.4 0.7,3.6",
        ),
        '7' => g(4.1, None, None, "M 0.5,0.4 Q 2.2,0.2 3.8,0.3 C 2.9,2.1 2.0,4.1 1.4,5.9"),
        '8' => g(
            4.2,
            None,
            None,
            "M 2.3,2.9 C 3.5,2.4 3.7,1.0 2.8,0.3 C 1.9,-0.2 0.8,0.4 0.9,1.5 C 1.0,2.5 2.4,2.8 3.3,3.5 C 4.1,4.2 3.8,5.7 2.5,6.0 C 1.1,6.2 0.2,5.2 0.6,4.1 C 0.9,3.3 1.7,3.0 2.3,2.9",
        ),
        '9' => g(
            4.2,
            None,
            None,
            "M 3.4,2.4 C 2.5,3.5 0.9,3.3 0.6,2.0 C 0.4,0.8 1.6,-0.1 2.7,0.2 C 3.8,0.5 3.9,2.5 3.3,4.2 C 2.8,5.6 1.6,6.2 0.7,5.6",
        ),

        // ---- Punctuation & symbols ----
        ' ' => g(2.8, None, None, ""),
        '.' => g(1.6, None, None, "M 0.7,5.6 L 0.9,5.9"),
        ',' => g(1.8, None, None, "M 0.9,5.5 C 1.0,6.0 0.7,6.7 0.3,7.1"),
        '!' => g(1.8, None, None, "M 1.0,0.3 C 0.9,1.7 0.8,3.1 0.8,4.3; M 0.75,5.6 L 0.85,5.9"),
        '?' => g(
            3.6,
            None,
            None,
            "M 0.6,1.3 C 0.9,0.2 2.4,-0.1 3.1,0.6 C 3.7,1.2 3.4,2.2 2.4,2.8 C 1.8,3.2 1.6,3.7 1.6,4.3; M 1.55,5.6 L 1.65,5.9",
        ),
        '-' => g(2.6, None, None, "M 0.4,3.4 Q 1.3,3.3 2.2,3.3"),
        '+' => g(3.4, None, None, "M 0.4,3.3 Q 1.7,3.2 3.0,3.2; M 1.7,1.7 C 1.7,2.8 1.6,3.9 1.6,4.9"),
        ':' => g(1.6, None, None, "M 0.8,2.4 L 0.9,2.7; M 0.7,5.3 L 0.8,5.6"),
        ';' => g(1.8, None, None, "M 0.9,2.4 L 1.0,2.7; M 0.9,5.2 C 0.9,5.8 0.6,6.5 0.3,6.9"),
        '/' => g(3.2, None, None, "M 0.4,6.0 C 1.2,4.0 2.0,2.0 2.8,0.0"),
        '\\' => g(3.2, None, None, "M 0.4,0.0 C 1.2,2.0 2.0,4.0 2.8,6.0"),
        '\'' => g(1.4, None, None, "M 0.8,0.4 C 0.7,1.0 0.5,1.5 0.3,1.9"),
        '"' => g(2.4, None, None, "M 0.8,0.4 C 0.7,1.0 0.5,1.5 0.3,1.9; M 1.9,0.4 C 1.8,1.0 1.6,1.5 1.4,1.9"),
        '(' => g(2.4, None, None, "M 2.0,0.0 C 0.6,1.6 0.6,4.4 2.0,6.2"),
        ')' => g(2.4, None, None, "M 0.4,0.0 C 1.8,1.6 1.8,4.4 0.4,6.2"),
        '[' => g(2.4, None, None, "M 2.0,0.0 L 0.8,0.0 L 0.8,6.0 L 2.0,6.0"),
        ']' => g(2.4, None, None, "M 0.4,0.0 L 1.6,0.0 L 1.6,6.0 L 0.4,6.0"),
        '=' => g(3.4, None, None, "M 0.4,2.4 Q 1.7,2.3 3.0,2.3; M 0.4,4.2 Q 1.7,4.1 3.0,4.1"),
        '&' => g(
            4.8,
            None,
            None,
            "M 4.4,5.6 C 3.4,4.7 1.6,2.8 1.5,1.4 C 1.4,0.3 2.5,-0.1 3.1,0.5 C 3.7,1.1 3.2,2.2 1.9,3.1 C 0.5,4.0 0.2,5.3 1.1,5.9 C 2.1,6.4 3.5,5.3 4.3,3.8",
        ),
        '$' => g(
            4.5,
            None,
            None,
            "M 4.0,1.0 C 3.7,0.1 2.3,-0.2 1.4,0.5 C 0.5,1.2 0.8,2.3 2.2,2.9 C 3.7,3.5 4.3,4.5 3.5,5.4 C 2.7,6.2 1.1,6.1 0.4,5.2; M 2.3,-0.6 C 2.2,1.8 2.1,4.2 2.0,6.6",
        ),
        '@' => g(
            5.0,
            None,
            None,
            "M 3.4,2.5 C 2.6,1.8 1.5,2.2 1.3,3.2 C 1.1,4.1 1.9,4.6 2.7,4.2 C 3.3,3.8 3.5,2.8 3.4,2.1 C 3.3,3.6 3.5,4.7 4.2,4.4 C 4.9,4.0 4.9,1.8 4.1,0.8 C 3.2,-0.2 1.4,-0.1 0.6,1.2 C -0.2,2.6 0.1,5.0 1.5,5.8 C 2.4,6.3 3.5,6.1 4.3,5.6",
        ),
        '#' => g(
            4.4,
            None,
            None,
            "M 1.6,0.4 L 1.0,5.6; M 3.4,0.4 L 2.8,5.6; M 0.3,2.2 L 4.1,2.2; M 0.1,4.0 L 3.9,4.0",
        ),
        '%' => g(
            4.6,
            None,
            None,
            "M 0.5,5.9 L 4.1,0.2; M 1.1,0.3 C 0.4,0.3 0.3,1.6 1.0,1.7 C 1.7,1.8 1.8,0.4 1.1,0.3; M 3.5,4.3 C 2.8,4.3 2.7,5.6 3.4,5.7 C 4.1,5.8 4.2,4.4 3.5,4.3",
        ),
        '_' => g(4.0, None, None, "M 0.0,6.6 L 4.0,6.6"),
        '*' => g(3.6, None, None, "M 1.8,1.0 L 1.8,4.8; M 0.3,1.9 L 3.3,3.9; M 0.3,3.9 L 3.3,1.9"),
        _ => return Option::None,
    })
}

/// Flattens one mini-SVG path stroke (`M`, `L`, `Q`, `C`, `S`) into grid-space points.
pub(crate) fn parse_stroke(s: &str) -> Vec<[f64; 2]> {
    let tokens: Vec<&str> = s.split_whitespace().collect();
    let mut pts: Vec<[f64; 2]> = Vec::new();
    let mut i = 0usize;
    let mut cur = [0.0f64; 2];
    let mut last_c2: Option<[f64; 2]> = None;

    let parse_pt = |tok: &str| -> Option<[f64; 2]> {
        let (a, b) = tok.split_once(',')?;
        Some([a.parse().ok()?, b.parse().ok()?])
    };

    while i < tokens.len() {
        match tokens[i] {
            "M" if i + 1 < tokens.len() => {
                if let Some(p) = parse_pt(tokens[i + 1]) {
                    cur = p;
                    pts.push(p);
                    last_c2 = None;
                }
                i += 2;
            }
            "L" if i + 1 < tokens.len() => {
                if let Some(p) = parse_pt(tokens[i + 1]) {
                    cur = p;
                    pts.push(p);
                    last_c2 = None;
                }
                i += 2;
            }
            "Q" if i + 2 < tokens.len() => {
                if let (Some(c), Some(p)) = (parse_pt(tokens[i + 1]), parse_pt(tokens[i + 2])) {
                    sample_quad(&mut pts, cur, c, p, 10);
                    cur = p;
                    last_c2 = None;
                }
                i += 3;
            }
            "C" if i + 3 < tokens.len() => {
                if let (Some(c1), Some(c2), Some(p)) =
                    (parse_pt(tokens[i + 1]), parse_pt(tokens[i + 2]), parse_pt(tokens[i + 3]))
                {
                    sample_cubic(&mut pts, cur, c1, c2, p, 12);
                    cur = p;
                    last_c2 = Some(c2);
                }
                i += 4;
            }
            "S" if i + 2 < tokens.len() => {
                if let (Some(c2), Some(p)) = (parse_pt(tokens[i + 1]), parse_pt(tokens[i + 2])) {
                    let c1 = match last_c2 {
                        Some(lc) => [2.0 * cur[0] - lc[0], 2.0 * cur[1] - lc[1]],
                        None => cur,
                    };
                    sample_cubic(&mut pts, cur, c1, c2, p, 12);
                    cur = p;
                    last_c2 = Some(c2);
                }
                i += 3;
            }
            _ => i += 1,
        }
    }
    pts
}

fn sample_quad(out: &mut Vec<[f64; 2]>, p0: [f64; 2], c: [f64; 2], p1: [f64; 2], steps: usize) {
    for k in 1..=steps {
        let t = k as f64 / steps as f64;
        let u = 1.0 - t;
        out.push([u * u * p0[0] + 2.0 * u * t * c[0] + t * t * p1[0], u * u * p0[1] + 2.0 * u * t * c[1] + t * t * p1[1]]);
    }
}

fn sample_cubic(
    out: &mut Vec<[f64; 2]>,
    p0: [f64; 2],
    c1: [f64; 2],
    c2: [f64; 2],
    p1: [f64; 2],
    steps: usize,
) {
    for k in 1..=steps {
        let t = k as f64 / steps as f64;
        let u = 1.0 - t;
        let u2 = u * u;
        let t2 = t * t;
        out.push([
            u2 * u * p0[0] + 3.0 * u2 * t * c1[0] + 3.0 * u * t2 * c2[0] + t2 * t * p1[0],
            u2 * u * p0[1] + 3.0 * u2 * t * c1[1] + 3.0 * u * t2 * c2[1] + t2 * t * p1[1],
        ]);
    }
}

fn unit_dir(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let l = (dx * dx + dy * dy).hypot(0.0);
    if l > 1e-9 { [dx / l, dy / l] } else { [1.0, 0.0] }
}

/// Joins `next` onto `run` with a smooth cubic connector when `prev_exit` and `next_entry`
/// can flow continuously. When coming from a `High` exit (`b, o, v, w`) into a `Low`-entry
/// letter whose initial lead-in rises from the baseline, trims the low lead-in so the
/// ligature flows straight across at x-height like real cursive.
fn append_joined(run: &mut Vec<[f64; 2]>, mut next: Vec<[f64; 2]>, prev_exit: Join, next_entry: Join) {
    if next.len() < 2 {
        return;
    }
    if prev_exit == Join::High && next_entry == Join::Low {
        // Trim initial rising low lead-in points (y > 3.6 while rising and moving right).
        let mut trim = 0usize;
        while trim + 2 < next.len()
            && next[trim][1] > 3.6
            && next[trim + 1][1] <= next[trim][1] + 0.02
            && next[trim + 1][0] >= next[trim][0] - 0.02
        {
            trim += 1;
        }
        if trim > 0 {
            next.drain(0..trim);
        }
    }
    let p0 = *run.last().unwrap();
    let p3 = next[0];
    let dx = p3[0] - p0[0];
    let dy = p3[1] - p0[1];
    let d = (dx * dx + dy * dy).sqrt();
    if d > 0.05 {
        let t0 = if run.len() >= 2 { unit_dir(run[run.len() - 2], p0) } else { [1.0, 0.0] };
        let t3 = unit_dir(p3, next[1]);
        let h = (d * 0.36).min(0.9);
        let c1 = [p0[0] + t0[0] * h, p0[1] + t0[1] * h];
        let c2 = [p3[0] - t3[0] * h, p3[1] - t3[1] * h];
        sample_cubic(run, p0, c1, c2, p3, 6);
        run.extend_from_slice(&next[1..]);
    } else {
        run.extend_from_slice(&next[1..]);
    }
}

/// Lays out `text` in flowing single-stroke neon script, returning polylines in document units.
#[allow(clippy::too_many_arguments)]
pub fn layout(
    text: &str,
    x: f64,
    y: f64,
    size: f64,
    spacing: f64,
    leading: f64,
    align: &str,
    slant: f64,
) -> Vec<Vec<[f64; 2]>> {
    let u = size / 6.0;
    let gap = spacing * 6.0;
    let allow_join = spacing <= 0.15;
    let mut out = Vec::new();

    for (li, line) in text.split('\n').enumerate() {
        let glyphs: Vec<Glyph> = line
            .chars()
            .map(|c| glyph(c).unwrap_or_else(|| glyph('?').unwrap()))
            .collect();
        let width: f64 =
            glyphs.iter().map(|g| g.adv).sum::<f64>() + gap * glyphs.len().saturating_sub(1) as f64;
        let x0 = match align {
            "center" => x - width * u / 2.0,
            "right" => x - width * u,
            _ => x,
        };
        let base = y + li as f64 * size * leading;
        let to_doc = |p: [f64; 2]| -> [f64; 2] { [x0 + (p[0] + slant * (6.0 - p[1])) * u, base + (p[1] - 6.0) * u] };

        let mut pen = 0.0;
        let mut active: Option<Vec<[f64; 2]>> = None;
        let mut prev_exit = Join::Break;
        let mut accents: Vec<Vec<[f64; 2]>> = Vec::new();

        for g in &glyphs {
            let mut stroke_iter = g.strokes.split(';').filter(|s| !s.trim().is_empty());
            if let Some(first_raw) = stroke_iter.next() {
                let mut primary: Vec<[f64; 2]> =
                    parse_stroke(first_raw).into_iter().map(|p| [p[0] + pen, p[1]]).collect();
                if primary.len() >= 2 {
                    let can_join = allow_join && prev_exit != Join::Break && g.entry != Join::Break;
                    if can_join {
                        if let Some(ref mut run) = active {
                            append_joined(run, primary, prev_exit, g.entry);
                        } else {
                            active = Some(primary);
                        }
                    } else {
                        // Flush previous continuous run and its accents before starting a new one.
                        if let Some(run) = active.take() {
                            out.push(run.into_iter().map(to_doc).collect());
                        }
                        for acc in accents.drain(..) {
                            out.push(acc.into_iter().map(to_doc).collect());
                        }
                        // For word-initial lowercase with a low entry tail, trim the first
                        // little bit of entry lead-in so standalone words start cleanly.
                        if g.entry == Join::Low && primary.len() > 4 {
                            let trim = (primary.len() / 12).clamp(1, 3);
                            primary.drain(0..trim);
                        }
                        active = Some(primary);
                    }
                    prev_exit = g.exit;
                } else {
                    // Empty glyph (e.g. space): break continuous run.
                    if let Some(run) = active.take() {
                        out.push(run.into_iter().map(to_doc).collect());
                    }
                    for acc in accents.drain(..) {
                        out.push(acc.into_iter().map(to_doc).collect());
                    }
                    prev_exit = Join::Break;
                }
                for sec_raw in stroke_iter {
                    let sec: Vec<[f64; 2]> =
                        parse_stroke(sec_raw).into_iter().map(|p| [p[0] + pen, p[1]]).collect();
                    if sec.len() >= 2 {
                        accents.push(sec);
                    }
                }
            } else {
                // Space or blank glyph breaks the continuous glass run.
                if let Some(run) = active.take() {
                    out.push(run.into_iter().map(to_doc).collect());
                }
                for acc in accents.drain(..) {
                    out.push(acc.into_iter().map(to_doc).collect());
                }
                prev_exit = Join::Break;
            }
            pen += g.adv + gap;
        }
        if let Some(run) = active.take() {
            out.push(run.into_iter().map(to_doc).collect());
        }
        for acc in accents.drain(..) {
            out.push(acc.into_iter().map(to_doc).collect());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_script_glyph_parses_cleanly() {
        let required = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,!?-+:;/\\'\"()[]=&$@#%_* ";
        for c in required.chars() {
            let gl = glyph(c).unwrap_or_else(|| panic!("missing script glyph {c:?}"));
            if c == ' ' {
                continue;
            }
            let strokes: Vec<_> = gl
                .strokes
                .split(';')
                .filter(|s| !s.trim().is_empty())
                .map(parse_stroke)
                .collect();
            assert!(!strokes.is_empty(), "glyph {c:?} has no strokes");
            for (i, st) in strokes.iter().enumerate() {
                assert!(st.len() >= 2, "glyph {c:?} stroke {i} has {} points", st.len());
                for p in st {
                    assert!(p[0].is_finite() && p[1].is_finite(), "non-finite point in {c:?}");
                }
            }
        }
    }

    #[test]
    fn connected_word_merges_into_continuous_run() {
        // "pen" has low joins p->e->n so it should become a single continuous tube!
        let runs = layout("pen", 0.0, 60.0, 60.0, 0.0, 1.6, "left", 0.16);
        assert_eq!(runs.len(), 1, "expected 'pen' to merge into 1 continuous run, got {}", runs.len());
        // "Coffee": C->o (behind bridge), then o->f->f->e->e merges into 1 run -> 2 total runs!
        let coffee = layout("Coffee", 0.0, 60.0, 60.0, 0.0, 1.6, "left", 0.16);
        assert_eq!(coffee.len(), 2, "expected 'Coffee' to be C + o-f-f-e-e (2 runs), got {}", coffee.len());
        // "Hell": H's right-exiting stroke merges into e-l-l, plus H's bar and left stem -> 3 runs.
        let hell = layout("Hell", 0.0, 60.0, 60.0, 0.0, 1.6, "left", 0.16);
        assert_eq!(hell.len(), 3, "expected 'Hell' to be 3 runs, got {}", hell.len());
        // "Key": K's right-exiting arm/leg merges into e-y, plus K's left stem -> 2 runs.
        let key = layout("Key", 0.0, 60.0, 60.0, 0.0, 1.6, "left", 0.16);
        assert_eq!(key.len(), 2, "expected 'Key' to be 2 runs, got {}", key.len());
        // "Grill": single-stroke G merges into r-i-l-l, plus the dot of i -> 2 runs.
        let grill = layout("Grill", 0.0, 60.0, 60.0, 0.0, 1.6, "left", 0.16);
        assert_eq!(grill.len(), 2, "expected 'Grill' to be 2 runs, got {}", grill.len());
    }
}
