# doodla-fonts-cjk

Chinese, Japanese and Korean fonts for [doodla](https://github.com/stimma-ai/doodla).
Install it next to doodla and CJK text draws with no setup:

```bash
pip install doodla-fonts-cjk      # or: pip install "doodla[cjk]"
```

doodla finds the package on its own and loads the fonts the first time a program
draws Chinese, Japanese or Korean characters. Without it those characters draw as
empty boxes, and the render's `facts["warnings"]` names this package.

## What is inside

| Design | File | Faces | Weights |
|---|---|---|---|
| Sans | `NotoSansCJK-VF.otf.ttc` | Noto Sans CJK SC, TC, HK, JP, KR | 100 to 900 |
| Serif | `NotoSerifCJK-VF.otf.ttc` | Noto Serif CJK SC, TC, HK, JP, KR | 200 to 900 |

Both are the upstream variable font collections, unmodified: Noto Sans CJK 2.004
and Noto Serif CJK 2.003 from the Noto CJK project. Every face covers the full
character set of all five regions; the faces differ in which regional forms of
the shared Chinese characters they draw by default. doodla picks the face from the
`lang=` hint (`ja`, `ko`, `zh-Hans`, `zh-Hant`, `zh-HK`), or from kana or Hangul in
the text, and uses Simplified Chinese otherwise. Serif text (`serif`, `display`, or
any serif font) falls back to the serif collection, everything else to the sans.

The fonts are licensed under the SIL Open Font License 1.1 (`OFL.txt`); the few
lines of Python are MIT (`LICENSE`).

## Building

The fonts are not kept in the repository. Fetch them (pinned to an upstream
commit and checked by SHA-256), then build the wheel:

```bash
python fetch_fonts.py
uv build --wheel
```

The build refuses to run without the fonts. Bump `version` here and in
`src/doodla_fonts_cjk/__init__.py` when the fonts change; a doodla release
publishes this package too and skips a version PyPI already has.
