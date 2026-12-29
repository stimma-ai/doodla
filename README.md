# doodla

A drawing library for agents. A Python program calls p5-style drawing verbs and
gets a picture. On top of that base doodla has real materials (paper, ink, print
processes, foil), a full filter set, and it reports facts about what it drew, so
a language model can write a program, render a preview, look, measure, revise,
and render the final at print resolution.

- **p5 at the base.** A p5 sketch transliterates line by line: the same verbs, the
  same style state, top-left origin, radians, 0 to 255 color. Names work in
  `snake_case` and `camelCase`.
- **Resolution independent.** Programs are written in document units; a 512 px
  preview and a 300 dpi final come from the same code and look the same.
- **Pure and deterministic.** Props, a seed and a time go in; the same pixels come
  out on every machine and thread count.
- **Self-describing.** Every filter, field and material carries a schema, so
  `dd.help("blur")`, argument checking, the API docs and parameter-sweep contact
  sheets all come from one place.
- **Fast.** Rust core, multithreaded, CPU only.

## Example

```python
import doodla as dd

@dd.program(size=("5in", "7in"))
def invite(p, names: str = "Anna & Jon", ink: dd.Color = "#1b1b3a",
           glow: float = dd.prop(12, min=0, max=60, doc="Halo size."), seed: int = 7):
    p.background("#f7f1e6")
    halo = p.layer("halo", blend="screen")
    halo.fill("#ffd9a0")
    halo.ellipse(p.width / 2, 200, 220, 220)
    halo.blur(glow)
    p.fill(ink)
    p.text_size(28)
    p.text_align("center")
    p.text(names, p.width / 2, 210)

img = dd.render(invite, props={"names": "Ada & Lin"}, long_edge=1024)   # preview; dpi=300 to print
img.save("invite.png")                # or .jpg; bits=16 for 16-bit PNG; records the dpi
print(img.facts["layers"]["halo"])    # ink box, margins, coverage, colors, clear space
print(img.facts["text"])              # each text run: where it landed, its color, contrast
print(img.facts["warnings"])          # off-canvas ink, missing letters, unused props
dd.look(img, grid=True).save("look.png")   # the picture with a coordinate grid
```

Installed with `pip install doodla`, the `doodla` command is on your path. In a
checkout, build once first (`./dev build`, see Building below), which installs
the package into the project's environment; then run the command line through it
(`uv run --no-sync doodla ...`) or activate the environment once
(`source .venv/bin/activate`):

```bash
doodla render invite.py -p names="Ada & Lin" --long-edge 1024 -o invite.png --facts facts.json
doodla render invite.py --dpi 300 -o print.png   # print resolution, recorded in the file
doodla render invite.py --dpi 300 --bleed -o shop.png   # plus 0.125in bleed for a print shop
doodla props invite.py                   # the props schema as JSON
doodla look invite.png --region 0,0,200,200
doodla help blur                         # any op's documentation
doodla ops filters                       # every op in a family
```

## Programs

`@dd.program(size, inch=None)` marks a function whose first parameter is the
canvas `p`. Its other keyword parameters, with type annotations and defaults, are
**props** (`str`, `int`, `float`, `bool`, `dd.Color`, `dd.Image`, and lists of
those; `dd.prop(default, min=, max=, choices=, doc=)` adds limits). `seed` and `t`
are always available. `t` is the time in seconds; every animated op (smoke, clouds,
glow, water) reads it unless the call passes its own `t=`. Sizes are numbers in document units or physical strings
(`"5in"`, `"210mm"`, `"a5"`), which set the unit to points.

`dd.render(program, props, long_edge=|width=|height=|dpi=|density=, seed=, t=,
region=, only=)` returns an `Image` with `.save()`, `.numpy()`, `.rgba_bytes()`,
`.facts`, `.layers`, `.timings` and `.dpi`. For frame-by-frame animation,
`dd.render_frames(program, times, props, ..., format="rgba_premul")` yields raw
8-bit RGBA bytes (or `"rgba"`, `"numpy_premul"`, `"numpy"`, `"image"`) while
reusing canvas buffers across frames. Named layers (`p.layer("name", blend=,
opacity=)`) composite in creation order. Errors inside a program point at the
program's own line.

For a print shop, `dd.render(program, dpi=300, bleed=True)` renders past the trim by
0.125 in (or `bleed="3mm"`) on every side. Positions do not move: draw backgrounds
and edge-to-edge art over `p.bleed_box` (`p.background()` already covers it) and
keep text inside `p.safe_box`, 0.125 in inside the trim (`dd.program(..., safe=)`).
`img.facts["print"]` reports text too close to the trim and art that stops at the
trim instead of running into the bleed; `img.trim` is the finished piece in pixels.

`img.facts` measures what was drawn so a layout can be checked without looking:
for every named layer its ink box, margins to each edge, coverage, mean and
dominant colors, which edges it touches and whether it is a full-bleed background;
for every text run its ink box, the color it came out, the color behind it and their
contrast ratio; and `warnings` for ink or text off the canvas, low-contrast text,
characters no font (or no single-stroke letter) has, unused props and layers that
drew nothing. Draw foreground on named layers to get per-layer edge checks.

Everything drawn through the canvas follows its transform (`translate`, `rotate`,
`scale`, `push`/`pop`): shapes, text, and ops that place things such as `pen`,
`brush`, `wash`, `place_photo` or `emboss`. Text is outlined only after
`stroke()` is called, so `fill(color); text(...)` comes out exactly that color. For
handwriting use `p.handwrite(text, x, y, medium="pen")`.

Chinese, Japanese and Korean text needs one optional package of fonts (50 MB,
loaded only when a program draws those characters):

```bash
pip install "doodla[cjk]"      # doodla plus doodla-fonts-cjk
```

`p.text_lang("ja")` (or `lang=` on `text_font` and `text`) picks the regional
forms of Chinese characters; without it kana mean Japanese, Hangul Korean, and
other Chinese characters Simplified Chinese. Without the package those characters
draw as boxes and `facts["warnings"]` says what to install.

The full reference is generated into [docs/api/](docs/api/README.md); the design
contract is [docs/DESIGN.md](docs/DESIGN.md).

## Building

You need `cargo` (the toolchain is pinned in `rust-toolchain.toml`) and
[`uv`](https://docs.astral.sh/uv/).

```bash
./dev build            # release build of the extension into .venv
./dev test             # Rust tests, then pytest
./dev test filters     # one family
./dev lint             # rustfmt check and clippy
./dev sheet filters    # contact sheets under out/sheets/
./dev bench filters    # benchmarks; writes bench/filters.json
./dev docs             # regenerate docs/api/
./dev gallery          # out/gallery/index.html: every sheet and benchmark
uv run --no-sync doodla --help
```

The CJK fonts are not in the repository; fetch them once (90 MB, pinned and
checked by SHA-256) before running the CJK tests and sheet:
`python3 packages/doodla-fonts-cjk/fetch_fonts.py`.

See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) for how to add an op.

## License

MIT. Test photographs under `assets/test/` are public domain; see
[assets/test/SOURCES.md](assets/test/SOURCES.md).
