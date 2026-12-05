//! Named printing inks and parsing of the `ink=` argument.
//!
//! The colors are how each ink looks at full strength on bright white stock, chosen
//! by eye for this library. Any other color is accepted too.

use doodla_core::op::{Value, to_color};
use doodla_core::{Color, Error, Result};

/// Spot inks by name, as `0xRRGGBB` at full strength on white stock.
pub const SPOT_INKS: &[(&str, u32)] = &[
    ("black", 0x222124),
    ("blue", 0x2d5cb8),
    ("navy", 0x283b6e),
    ("teal", 0x00838e),
    ("aqua", 0x48c1e2),
    ("green", 0x2b9b57),
    ("yellow", 0xffd43c),
    ("orange", 0xff7326),
    ("red", 0xe23d33),
    ("pink", 0xff4f9c),
    ("purple", 0x6e4d9e),
    ("brown", 0x7c4b33),
    ("gold", 0xc3a14e),
    ("gray", 0x8f9197),
    ("white", 0xf7f5ef),
];

/// Process (CMYK) inks: cyan, magenta, yellow, black.
pub const PROCESS_INKS: [(&str, u32); 4] =
    [("cyan", 0x00a3e2), ("magenta", 0xe4097f), ("process_yellow", 0xfde700), ("process_black", 0x1c1c1c)];

/// Ink names an automatic separation may choose from (no white, gray or process inks).
pub const AUTO_PALETTE: &[&str] =
    &["black", "blue", "navy", "teal", "aqua", "green", "yellow", "orange", "red", "pink", "purple", "brown"];

fn hex(rgb: u32) -> Color {
    Color::from_u8((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8, 255)
}

/// The named ink, if `name` is one. "fluorescent pink" (and the like) name the
/// bright spot inks a risograph prints with: pink, orange and yellow.
pub fn named(name: &str) -> Option<Color> {
    let key = name.trim().to_ascii_lowercase().replace([' ', '-'], "_");
    let key = key.strip_prefix("fluorescent_").or_else(|| key.strip_prefix("fluoro_")).unwrap_or(&key);
    SPOT_INKS.iter().chain(PROCESS_INKS.iter()).find(|(n, _)| *n == key).map(|&(_, v)| hex(v))
}

/// Every ink name, for error messages.
pub fn names() -> Vec<&'static str> {
    SPOT_INKS.iter().chain(PROCESS_INKS.iter()).map(|(n, _)| *n).collect()
}

/// The four process inks in printing order (C, M, Y, K).
pub fn process_inks() -> [Color; 4] {
    PROCESS_INKS.map(|(_, v)| hex(v))
}

/// One color argument: an ink name first, then anything [`to_color`] accepts.
pub fn color(v: &Value) -> Result<Color> {
    if let Value::Str(s) = v {
        if let Some(c) = named(s) {
            return Ok(c);
        }
        return to_color(v).map_err(|_| {
            let all = names();
            let hint = doodla_core::op::did_you_mean(&s.trim().to_ascii_lowercase(), all.iter().copied());
            Error::value(format!(
                "'{s}' is not an ink name or a color.{hint} Inks: {}; or any color name or '#hex'.",
                all.join(", ")
            ))
        });
    }
    to_color(v)
}

/// What the `ink=` argument asks for.
#[derive(Clone, Debug, PartialEq)]
pub enum InkArg {
    /// The process's own default (and automatic separation of color art).
    Auto,
    /// Separate into cyan, magenta, yellow and black.
    Cmyk,
    /// One ink.
    One(Color),
    /// Separate into these inks.
    Many(Vec<Color>),
}

/// Parses `ink=`: `"auto"`, `"cmyk"`, an ink name or color, or a list of them.
pub fn parse(v: &Value) -> Result<InkArg> {
    match v {
        Value::None => Ok(InkArg::Auto),
        Value::Str(s) if s.trim().eq_ignore_ascii_case("auto") => Ok(InkArg::Auto),
        Value::Str(s) if s.trim().eq_ignore_ascii_case("cmyk") => Ok(InkArg::Cmyk),
        Value::List(items) if !items.is_empty() && items.iter().all(|i| i.as_f64().is_some()) => {
            Ok(InkArg::One(to_color(v)?))
        }
        Value::List(items) => {
            if items.is_empty() {
                return Err(Error::value("ink: the list of inks is empty"));
            }
            let inks = items.iter().map(color).collect::<Result<Vec<_>>>()?;
            Ok(if inks.len() == 1 { InkArg::One(inks[0]) } else { InkArg::Many(inks) })
        }
        v => color(v).map(InkArg::One).map_err(|e| Error::new(e.kind, format!("ink: {}", e.message))),
    }
}

/// `#rrggbb` for a color.
pub fn to_hex(c: Color) -> String {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", b(c.r), b(c.g), b(c.b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_every_form() {
        assert_eq!(parse(&Value::Str("auto".into())).unwrap(), InkArg::Auto);
        assert_eq!(parse(&Value::Str("CMYK".into())).unwrap(), InkArg::Cmyk);
        assert_eq!(parse(&Value::Str("pink".into())).unwrap(), InkArg::One(named("pink").unwrap()));
        assert!(matches!(parse(&Value::Str("#ff0000".into())).unwrap(), InkArg::One(_)));
        let rgb = Value::List(vec![Value::Int(255), Value::Int(0), Value::Int(0)]);
        assert_eq!(parse(&rgb).unwrap(), InkArg::One(Color::rgb(1.0, 0.0, 0.0)));
        let two = Value::List(vec![Value::Str("pink".into()), Value::Str("blue".into())]);
        assert!(matches!(parse(&two).unwrap(), InkArg::Many(v) if v.len() == 2));
        assert!(parse(&Value::Str("pnik".into())).unwrap_err().message.contains("ink:"));
        assert_eq!(to_hex(Color::rgb(1.0, 0.0, 0.5)), "#ff0080");
    }
}
