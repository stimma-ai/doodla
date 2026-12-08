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
];

/// The error message for op `op` called with the old keyword `old`, if it was renamed.
pub fn message(op: &str, old: &str) -> Option<String> {
    let hit = RENAMED.iter().find(|e| e.old == old && e.ops.contains(&op))?;
    let is_name = hit.new.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '=');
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
