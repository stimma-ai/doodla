//! OpenType feature settings from text: four-letter tags in HarfBuzz syntax
//! (`"smcp"`, `"-liga"`, `"ss01"`, `"salt=2"`) or friendly names
//! (`"small_caps"`, `"oldstyle_figures"`, `"swash"`, `"no_ligatures"`).

use doodla_core::{Error, Result};
use harfrust::Feature;
use std::str::FromStr;

/// Friendly names and the feature settings they stand for.
pub const FRIENDLY: &[(&str, &[&str])] = &[
    ("small_caps", &["smcp"]),
    ("all_small_caps", &["smcp", "c2sc"]),
    ("caps_to_small_caps", &["c2sc"]),
    ("petite_caps", &["pcap"]),
    ("oldstyle_figures", &["onum"]),
    ("oldstyle", &["onum"]),
    ("lining_figures", &["lnum"]),
    ("lining", &["lnum"]),
    ("tabular_figures", &["tnum"]),
    ("tabular", &["tnum"]),
    ("proportional_figures", &["pnum"]),
    ("slashed_zero", &["zero"]),
    ("fractions", &["frac"]),
    ("ordinals", &["ordn"]),
    ("superscript", &["sups"]),
    ("subscript", &["subs"]),
    ("swash", &["swsh"]),
    ("swashes", &["swsh"]),
    ("contextual_swash", &["cswh"]),
    ("titling", &["titl"]),
    ("case", &["case"]),
    ("case_sensitive_forms", &["case"]),
    ("stylistic_alternates", &["salt"]),
    ("alternates", &["salt"]),
    ("contextual_alternates", &["calt"]),
    ("no_contextual_alternates", &["-calt"]),
    ("discretionary_ligatures", &["dlig"]),
    ("rare_ligatures", &["dlig"]),
    ("historical_ligatures", &["hlig"]),
    ("historical", &["hist"]),
    ("no_ligatures", &["-liga", "-clig"]),
    ("no_kerning", &["-kern"]),
    ("kerning", &["kern"]),
    ("ligatures", &["liga"]),
];

/// Parses feature settings separated by spaces or commas. Each item is a friendly
/// name, `stylistic_set_N` / `ssNN`, or anything HarfBuzz accepts (`"kern"`,
/// `"-liga"`, `"aalt=2"`, `"smcp[3:5]"`).
pub fn parse_features(spec: &str) -> Result<Vec<Feature>> {
    let mut out = Vec::new();
    for item in spec.split([',', ' ', ';']).map(str::trim).filter(|s| !s.is_empty()) {
        let key = item.to_ascii_lowercase().replace('-', "_");
        if let Some((_, tags)) = FRIENDLY.iter().find(|(n, _)| *n == key) {
            for t in *tags {
                out.push(Feature::from_str(t).map_err(|_| Error::runtime("bad built-in feature"))?);
            }
            continue;
        }
        if let Some(n) = key.strip_prefix("stylistic_set_").or_else(|| key.strip_prefix("set_")) {
            let n: u32 =
                n.parse().map_err(|_| Error::value(format!("'{item}' needs a set number, e.g. stylistic_set_2")))?;
            if !(1..=20).contains(&n) {
                return Err(Error::value(format!("stylistic sets run from 1 to 20, got {n}")));
            }
            out.push(Feature::from_str(&format!("ss{n:02}")).map_err(|_| Error::runtime("bad stylistic set"))?);
            continue;
        }
        let tag_part = item.trim_start_matches(['+', '-']).split(['=', '[']).next().unwrap_or("");
        if tag_part.len() > 4 || tag_part.is_empty() {
            let names: Vec<&str> = FRIENDLY.iter().map(|(n, _)| *n).collect();
            let hint = crate::fonts::did_you_mean(item, &names);
            return Err(Error::value(format!(
                "unknown OpenType feature '{item}'.{hint} Use a four-letter tag such as 'smcp', 'onum', 'swsh', \
                 'ss01', '-liga', or a name such as {}.",
                names[..8].join(", ")
            )));
        }
        out.push(
            Feature::from_str(item).map_err(|_| Error::value(format!("cannot read the feature setting '{item}'")))?,
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tags_and_names() {
        assert_eq!(parse_features("smcp, -liga ss02").unwrap().len(), 3);
        assert_eq!(parse_features("all_small_caps oldstyle").unwrap().len(), 3);
        assert_eq!(parse_features("stylistic_set_3").unwrap().len(), 1);
        let e = parse_features("smallcaps").unwrap_err();
        assert!(e.message.contains("small_caps"), "{}", e.message);
    }
}
