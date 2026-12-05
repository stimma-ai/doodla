# Bundled fonts

The five core families (Inter, EB Garamond, Playfair Display, Great Vibes and
JetBrains Mono) are deflate-compressed at build time and compiled into
`crates/doodla-text`, so default text works with zero configuration and no disk
reads. The three Noto fallback script fonts (Arabic, Hebrew and Devanagari) are
optional: they load lazily on demand in the Python frontend when those scripts
are drawn, or can be compiled into the Rust library with the `fallback-fonts`
Cargo feature.

Each font is licensed under the SIL Open Font License 1.1; the license travels
with each family in its folder (`OFL.txt`). The files are unmodified copies
from the Google Fonts repository (`ofl/<family>/`).

| Role | Family | Files | Variable axes | Embedded by default |
|---|---|---|---|---|
| Sans (the default) | Inter | `inter/` roman and italic | `opsz` 14..32, `wght` 100..900 | Yes |
| Text serif | EB Garamond | `ebgaramond/` roman and italic | `wght` 400..800 | Yes |
| Display serif | Playfair Display | `playfairdisplay/` roman and italic | `wght` 400..900 | Yes |
| Calligraphic script | Great Vibes | `greatvibes/` | none | Yes |
| Monospace | JetBrains Mono | `jetbrainsmono/` roman and italic | `wght` 100..800 | Yes |
| Fallback: Arabic | Noto Naskh Arabic | `notonaskharabic/` | `wght` 400..700 | Feature `fallback-fonts` / lazy |
| Fallback: Hebrew | Noto Sans Hebrew | `notosanshebrew/` | `wdth`, `wght` | Feature `fallback-fonts` / lazy |
| Fallback: Devanagari | Noto Sans Devanagari | `notosansdevanagari/` | `wdth`, `wght` | Feature `fallback-fonts` / lazy |

Generic names map to these families: `sans` and `default` to Inter, `serif` and
`text` to EB Garamond, `display` to Playfair Display, `script`, `cursive` and
`calligraphy` to Great Vibes, `mono`, `monospace` and `code` to JetBrains Mono.
Characters the chosen font lacks fall back to Inter, then the Noto families
when registered, then EB Garamond and JetBrains Mono.

Inter's `opsz` axis follows the printed size automatically (the size in points at the
document's `inch`), unless `axes={"opsz": ...}` is given.
