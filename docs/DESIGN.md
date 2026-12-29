# doodla design

doodla is a drawing library for agents. A Python program calls p5-style drawing
verbs and gets a picture. On top of that base it has real materials (paper, ink,
print processes, foil), a full filter set, and it reports facts about what it drew.

This document is the contract every contributor works from. If the code and this
document disagree, fix one of them in the same change.

## What it is for

- Designed stills at print resolution: stationery, posters, cards, backgrounds,
  borders, textures, type treatments, decorated photos.
- The author is usually a language model. It writes a program, renders a small
  preview, looks, measures, revises, then renders the final.
- Later: the same programs rendered per frame for motion. `t` is in the program
  signature from the start.

Not goals: an interactive paint program, a GPU renderer, 3D, a UI.

## Rules that shape everything

1. **The base layer is p5.** A p5 sketch should transliterate line by line: the
   same verbs, the same style state machine, top-left origin, y down, radians,
   0-255 color by default, `p.width` / `p.height`. Every p5 2D name is accepted
   in both `snake_case` and `camelCase`. Additions follow p5's style: verbs on
   the canvas, options as keywords.
2. **Programs are pure.** Props, input images, a seed and a time go in; pixels
   come out. No network, no clock, no global state, no hidden randomness.
   Same inputs, same pixels, on every machine and every thread count. Files a
   program names (a `.cube` table given to `lut()` by path, a font loaded from
   disk) are inputs too: change the file and the pixels change.
3. **Resolution independent.** All lengths are in document units. The renderer
   multiplies by a density (pixels per unit). A 512 px preview and a 4000 px
   final come from the same program and look the same, only sharper. Never
   switch to a cheaper algorithm at low density; band-limit detail instead
   (drop noise octaves above the pixel frequency, widen antialiasing).
4. **Fast.** A typical program previews in 1 to 2 seconds at 1024 px on the long
   edge. Every op has a benchmark. CPU only, multithreaded, stable Rust,
   portable binaries (runtime SIMD detection is fine, `target-cpu=native` in
   committed config is not).
5. **Self-describing ops.** Every filter, field, material and engine call is
   registered with a schema (see Op registry). The Python surface, argument
   validation, error messages, API docs and parameter-sweep contact sheets are
   all generated from that schema.
6. **From scratch.** Do not copy code, presets, parameter tables or naming
   schemes from any other product. The only borrowed vocabulary is the public
   p5 API. Design parameters from how the real material behaves. Dependencies
   must be permissively licensed (MIT, Apache-2.0, BSD, Zlib, ISC; OFL for
   fonts). No GPL, LGPL or AGPL.
7. **Engine crates stay portable.** No file, network, process or clock access
   outside `doodla-py`. Parallelism goes through `doodla_core::par` so it can
   be swapped out for a single-threaded wasm build later.
8. **American English** in code, docs and messages (`color`, `gray`).
9. **Nothing about where this was built.** No machine names, user names or
   absolute paths in any file, commit message or CI config.

## Pixels and color

- `Layer`: RGBA `f32`, premultiplied alpha, row-major, plus its density and its
  origin in document units. Values are **sRGB-encoded** (the perceptual working
  space), unclamped, so alpha compositing and blend modes match browsers,
  canvas and Photoshop. Transparent output from doodla is composited later by
  exactly those systems, so inside and outside must agree.
- **Light-transport math runs in linear light.** Blur, bloom, glow, lens blur,
  motion blur, relief lighting, resampling and anything else that models light
  converts to linear, does its work, and converts back. `doodla_core::color`
  provides fast batch conversions for this. Each such op takes `linear: bool`
  (default true).
- `Field`: one `f32` channel with its own resolution and extent in document
  units, sampled bilinearly (or bicubically) at any point. Fields are the
  common currency: masks, heights, flow, densities, anything an op can be
  driven by.
- Gradients interpolate in OKLab by default (`space=` selects sRGB, linear or
  OKLCH). `lerp_color` stays p5-compatible (mixed in the current color mode, as p5 does).
- Export: PNG 8-bit (with blue-noise or ordered dither on by default to stop
  banding) and 16-bit; JPEG; raw float to numpy; packed 8-bit RGBA bytes via
  `.rgba_bytes(premultiplied=, dither=)`.

## Units and density

- A canvas is declared in document units: `size=(1000, 1400)`. Strings such as
  `("5in", "7in")` or `"210mm"` are accepted and set the unit to points.
- `inch` is the number of units per inch. It gives materials their physical
  scale (paper fiber, halftone pitch, bristle width). Default when the size is
  plain numbers: the long edge is 10 inches.
- `density` is pixels per unit, chosen at render time (`width=1024`, `dpi=300`,
  or `density=2`). Ops read lengths through `Params::len()`, which returns
  pixels, so no op handles the conversion itself.

## Trim, bleed and safe area

- The document rectangle is the **trim**: where a printed piece is cut.
  `p.trim_box` is `(0, 0, p.width, p.height)`.
- `dd.render(..., bleed=True)` (0.125 in, or a length such as `"3mm"`) renders
  for a print shop: the canvas grows past the trim by the bleed on every side,
  while `p.width`, `p.height` and every position stay the same, so the trim of
  a bleed render matches an ordinary render. `p.background()`, named layers and
  anything drawn past the edges fill the bleed; `p.bleed_box` is the rectangle
  to fill (it equals the trim when there is no bleed). Where the art stops at
  the trim instead, the bleed repeats the trim's edge pixels and the facts say
  so (`facts["print"]["stops_at_trim"]`). `image.trim` is the trim in pixels.
- The **safe area** is the trim shrunk by the safe margin
  (`dd.program(..., safe="0.125in")` by default): `p.safe_box`. For physical
  documents and bleed renders, `facts["print"]` lists text and named layers
  closer to the trim than that, with a warning for each.

## Determinism and randomness

- All randomness comes from seeds. `doodla_core::rng` provides a counter-based
  generator: `rng(seed, stream)` and stateless `hash(seed, x, y, ...)`.
- Results must not depend on thread count or scheduling. Parallel loops write
  disjoint rows or tiles; per-pixel randomness is hashed from coordinates.
- `p.random()` and `p.noise()` are seeded from the program seed (p5:
  `random_seed`, `noise_seed`).

## Op registry

Everything beyond the hand-bound p5 drawing verbs is an **op**.

```rust
pub struct OpSpec {
    pub name: &'static str,        // "blur", "paper", "brush.stroke"
    pub family: &'static str,      // "filters", "paper", "strokes", ...
    pub kind: OpKind,              // Filter, Field, Material, Constructor, Method
    pub doc: &'static str,         // one or two sentences, model-facing
    pub params: &'static [ParamSpec],
    pub run: fn(&mut OpCtx, &Params) -> Result<Value>,
}
pub struct ParamSpec {
    pub name: &'static str,
    pub kind: ParamKind,   // Float, Int, Bool, Enum, Color, Length, Angle, Seed,
                           // Scalar (number or Field), Field, Layer, Points,
                           // Array, Str, Object, Any
    pub default: DefaultValue,         // Required, None, Bool, Int, Float, Str
    pub range: Option<(f64, f64)>,     // hard limits
    pub sweep: Option<(f64, f64)>,     // the useful range, used for sweep sheets
    pub doc: &'static str,
    pub varying: bool,                 // Length/Angle/Float that also accepts a Field
}
```

- `Value` covers numbers, strings, colors, arrays (numpy in Python), `Field`,
  `Layer`, lists, dicts and `Object` (an opaque engine state such as a brush
  or a simulation, with methods registered as `Method` ops named
  `"<object>.<method>"`).
- `OpCtx` gives the target layer (for filters and methods), density, inch,
  canvas extent, the seed, and a scratch-buffer pool.
- Each family crate exposes `pub fn register(reg: &mut Registry)`. `doodla-py`
  calls every crate's `register` once.
- **Handled once, in the dispatcher, for every filter:** `mask=` (a Field or
  Layer alpha limiting where the filter applies), `amount=` (0 to 1 mix with
  the input, number or Field), unknown-argument errors with a did-you-mean
  suggestion, range checks, unit conversion, and releasing the Python GIL
  while the op runs.
- `Scalar` params accept a number or a Field. Ops that can vary the parameter
  per pixel do so; that is how "blur more with distance" is one call.
- From the registry we generate: Python methods with docstrings and
  signatures, `doodla.help(name)`, `docs/api/<family>.md`, and a sweep sheet
  per op (each numeric parameter stepped across its `sweep` range on a
  standard test input).

## Python surface

```python
import doodla as dd

@dd.program(size=("5in", "7in"))
def invite(p, names: str = "Anna & Jon", ink: dd.Color = "#1b1b3a",
           photos: list[dd.Image] = [], seed: int = 7, t: float = 0.0):
    p.background(250)
    p.fill(ink)
    p.text_size(28)
    p.text(names, p.width / 2, 120)

img = dd.render(invite, props={"names": "Ada & Lin"}, width=1024)
img.save("invite.png")
print(img.facts)
```

- `dd.program(size, inch=None)` marks a program. Keyword parameters with type
  annotations and defaults are its **props**. `dd.props(program)` returns the
  schema (name, type, default, optional range and choices via `dd.prop(...)`).
  `seed` and `t` are always available.
- `dd.render(program_or_path, props=None, *, width=None, height=None,
  dpi=None, density=None, seed=None, t=None, region=None, only=None)` returns
  an `Image` with `.save()`, `.numpy()`, `.rgba_bytes()`, `.facts`, `.layers`.
- `dd.render_frames(program_or_path, times, props=None, *, ..., format="rgba_premul",
  dither=False)` yields one frame per time while reusing canvas and named-layer
  buffers across frames.
- `dd.Canvas(w, h, density=1)` for direct imperative use without a program.
- Layers: `g = p.layer("border", blend=, opacity=)` returns a named surface the
  size of the canvas with the full drawing API; named layers composite over the
  canvas in creation order, visible as soon as they exist. `g =
  p.create_graphics(w, h)` is an offscreen surface of its own size that appears
  only where `p.image(g, x, y)` draws it. Filters and materials are methods on
  any layer and on `p`, and return it.
- Command line: `doodla render program.py -p names="Ada & Lin" --width 1024
  -o out.png --facts facts.json`, `doodla props program.py`, `doodla help
  blur`, `doodla sheet <family>`, `doodla bench [family]`, `doodla look
  out.png --grid --region x,y,w,h`.

### Looking and measuring

- `img.facts`: the canvas and per named layer, the ink bounding box,
  coverage, margins, mean and dominant colors, whether ink touches or leaves
  the canvas, and the largest clear rectangle; each text run with where it
  landed and its contrast; timings; and warnings (an unused prop, an empty
  layer or program, missing letters, text outlined by a thick stroke). Other
  measurements are explicit calls: `dd.contrast(layer, behind=...)` and
  `dd.seam_error(tile)`.
- `dd.look(img, grid=True, region=..., only="border")` produces the inspection
  views: coordinate grid overlay in document units, a full-density crop, one
  layer alone on a checkerboard, and `dd.compare(a, b)` side by side.
- Inside a program, geometry can be queried before drawing: text bounds, path
  length and bounds, point at distance along a path.

## Repository layout and ownership

Each family lives in its own crate plus its own Python module, sheet and tests,
so pieces of work never edit the same file. Shared files (`Cargo.toml`
workspace list, the `register` call list) are wired for every crate up front.

| Crate | Owns |
|---|---|
| `doodla-core` | `Layer`, `Field`, color, compositing and blend modes, rng and basic noise, shared kernels (Gaussian and box blur, resampling, normals from height), `par`, the op registry, image encode/decode |
| `doodla-vector` | Paths, coverage rasterization, fills, strokes, dashes, gradients, patterns, clipping, transforms, and the p5 canvas state machine |
| `doodla-text` | Fonts, shaping, layout, outlines, text on a path, text as a field |
| `doodla-fields` | Field generators and field math, structure helpers (motif along a path, symmetry, scatter, tiling), facts and measurement |
| `doodla-filters` | Blur, sharpen, noise, color and tone, alpha, convolution |
| `doodla-effects` | Distort, stylize, light, layer styles |
| `doodla-paper` | Paper stock, fibers, deckled edges, folds and creases |
| `doodla-relief` | Emboss, deboss, foil, holo foil, wax seals, and shaded materials (chrome, plastic, enamel, clay, gel, inflate, spot gloss) |
| `doodla-strokes` | Ink, dry media and wash strokes |
| `doodla-print` | Letterpress, riso, halftone, screenprint |
| `doodla-imagekit` | Sticker outline, torn edge, shadows, palette from image, duotone |
| `doodla-smoke` | Smoke, steam and billows from sources, clouds, and fog with light shafts, at any time t |
| `doodla-fluid` | A liquid sheet: drops, splatters, pours, brushes and fills that flow, soak in and dry with stain and rings |
| `doodla-glow` | Emitted light: beams, laser beams, light trails, neon tubes, nixie tubes, seven-segment, LED matrix and flip-dot displays, single-stroke lettering |
| `doodla-marble` | Paper marbling on a bath of floating inks with combing, and marble stone |
| `doodla-growth` | Branching growth (trees, roots, vines, lightning, cracks, frost), reaction-diffusion and fractals |
| `doodla-engrave` | Engraving, woodcut, pen and ink, stipple, line screens and guilloche |
| `doodla-glass` | Glass over a picture: reeded, frosted and textured panes, glass shapes and panels, magnifiers, water, wet glass, heat haze |
| `doodla-stitch` | Stitching: cloth, embroidery, cross-stitch, applique and seams |
| `doodla-mosaic` | Mosaic tesserae (stone, smalti, gold, ceramic, pebble) and stained glass |
| `doodla-ornament` | Ornamental geometry: interlace, knotwork, Islamic star patterns, rosettes, borders and frames |
| `doodla-wear` | Wear and aging on any layer: scuffs, creases, stains, fading, foxing, sun bleaching, edge wear |
| `doodla-topo` | Topographic maps: terrain, contours with labels, hypsometric tints, hillshade |
| `bubbles` (Python only, `python/doodla/families/bubbles.py`) | Speech and thought bubbles: bodies, tails and text fitting, built on `Path` geometry |
| `doodla-py` | The Python extension: bindings for the canvas and the generic op dispatcher |

```
crates/<crate>/            Rust
python/doodla/             Python package (program, render, CLI, look, sheets, bench)
python/doodla/families/    one module per family for anything hand-written
sheets/<family>.py         showcase contact sheet: the range of what it can do
tests/<family>/            pytest golden tests, small images
bench/<family>.json        latest benchmark numbers, committed
docs/api/                  generated reference
assets/fonts/              open-licensed fonts for defaults, tests and sheets
packages/doodla-fonts-cjk/ optional data package: the CJK fonts, fetched at build time
```

## Quality bar

- **Contact sheets are the product of every piece of work.** Each family has a
  showcase sheet (`doodla sheet <family>`, written to `out/sheets/`) that
  shows the range of what it can do, labeled, at a size where texture is
  visible. A material that does not look like the real thing at a glance is
  not done.
- **Benchmarks.** `doodla bench <family>` times every op at 1024 x 1024 and
  2048 x 2048 plus the family's showcase programs, prints a table and writes
  `bench/<family>.json`. Targets at 1024 x 1024: simple filters under 30 ms,
  heavy filters under 150 ms, materials under 500 ms.
- **Tests.** Rust unit tests for math; pytest golden tests rendering small
  images compared with a tolerance (`DOODLA_BLESS=1` re-records).
  Determinism test: render twice with different thread counts, compare bytes.
- **Preview fidelity test.** For each material, render at low and high
  density, downsample the high one, and compare.

## Working in this repo

- `./dev build` builds the extension in release mode; `./dev test [family]`,
  `./dev sheet <family>`, `./dev bench <family>`, `./dev docs`.
- Work on a branch in your own checkout. To land: rebase on `origin/main`,
  run your family's tests, then push to `main`. Land small and often.
- Only touch files your piece owns. If you need something from another crate
  that does not exist yet, add it inside your own crate and leave a
  `// TODO(consolidate)` note.
