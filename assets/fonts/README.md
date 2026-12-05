# Bundled fonts

These fonts are compiled into doodla (`crates/doodla-text`), so text works with no
configuration and nothing is read from disk. Each is licensed under the SIL Open Font
License 1.1; the license travels with each family in its folder (`OFL.txt`). The
files are unmodified copies from the Google Fonts repository (`ofl/<family>/`).

| Role | Family | Files | Variable axes |
|---|---|---|---|
| Sans (the default) | Inter | `inter/` roman and italic | `opsz` 14..32, `wght` 100..900 |
| Text serif | EB Garamond | `ebgaramond/` roman and italic | `wght` 400..800 |
| Display serif | Playfair Display | `playfairdisplay/` roman and italic | `wght` 400..900 |
| Calligraphic script | Great Vibes | `greatvibes/` | none |
| Monospace | JetBrains Mono | `jetbrainsmono/` roman and italic | `wght` 100..800 |
| Fallback: Arabic | Noto Naskh Arabic | `notonaskharabic/` | `wght` 400..700 |
| Fallback: Hebrew | Noto Sans Hebrew | `notosanshebrew/` | `wdth`, `wght` |
| Fallback: Devanagari | Noto Sans Devanagari | `notosansdevanagari/` | `wdth`, `wght` |

Generic names map to these families: `sans` and `default` to Inter, `serif` and
`text` to EB Garamond, `display` to Playfair Display, `script`, `cursive` and
`calligraphy` to Great Vibes, `mono`, `monospace` and `code` to JetBrains Mono.
Characters the chosen font lacks fall back to Inter, then the Noto families, then EB
Garamond and JetBrains Mono.

Inter's `opsz` axis follows the printed size automatically (the size in points at the
document's `inch`), unless `axes={"opsz": ...}` is given.
