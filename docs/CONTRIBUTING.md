# Contributing to doodla

Read `docs/DESIGN.md` first; it is the contract. Work only inside the crate,
Python module, sheet and tests your family owns.

## Setup and everyday commands

You need `cargo` (the toolchain is pinned in `rust-toolchain.toml`) and `uv`.

```bash
./dev build              # release build of the extension into .venv (uv + maturin)
./dev test               # cargo tests for every crate, then pytest
./dev test filters       # one family: cargo test -p doodla-filters, pytest tests/filters
./dev fmt                # cargo fmt
./dev lint               # format check and clippy with warnings as errors
uv run --no-sync python -c "import doodla as dd; dd.help('blur')"
```

## How to add an op

An op is a `const OpSpec` and a function, added in your crate's `register`. Nothing
else: the Python method or function, its signature and docstring, argument checking
with did-you-mean errors, unit conversion (`"2mm"`, `"0.5in"`, `"3px"`), `mask=` and
`amount=`, and releasing the GIL are all generated or handled by the dispatcher.

```rust
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Reach, Registry, Value};

pub fn register(reg: &mut Registry) {
    reg.add(VIGNETTE);
    reg.set_reach("vignette", Reach::Local);
}

pub const VIGNETTE: OpSpec = OpSpec {
    name: "vignette",                 // snake_case; camelCase is generated
    family: "effects",
    kind: OpKind::Filter,             // Filter, Field, Material, Constructor, Method
    doc: "Darkens the layer toward its edges.",
    params: &[
        ParamSpec::float("strength", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("How dark the corners get."),
        ParamSpec::length("falloff", 200.0).varying().range(0.0, 1e6).doc("Width of the fade, in document units."),
        ParamSpec::color("color", "black").doc("Color the edges fade to."),
    ],
    run: vignette,
};

fn vignette(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let strength = p.f("strength") as f32;
    let falloff = p.len_scalar("falloff");   // pixels; a number or a Field
    let color = p.color("color");
    let layer = ctx.layer()?;
    doodla_core::par::rows_mut(&mut layer.data, layer.width * 4, |y, row| {
        // ... write this row only; no allocation per pixel ...
    });
    Ok(Value::None)                   // filters change the layer in place
}
```

The parameter constructors are `float`, `int`, `bool`, `choice(name, &[...], default)`,
`color`, `length`, `angle`, `seed`, `scalar`, `field`, `layer`, `str`, and
`ParamSpec::new(name, kind, default)` for the rest. Chain `.range(lo, hi)` (hard
limits), `.sweep(lo, hi)` (the useful range, for sweep sheets), `.varying()` (also
accept a Field), `.required()`, `.optional()` and `.doc("...")`.

Reading parameters in the function:

| Accessor | Gives |
|---|---|
| `p.f`, `p.i`, `p.b`, `p.s` | number, whole number, bool, text or enum choice |
| `p.len(name)` | a length in **pixels** (never convert units yourself) |
| `p.len_scalar(name)`, `p.scalar(name)` | a `Scalar`: `.constant()`, `.at(x, y)`, `.on_grid_of(layer)` |
| `p.angle`, `p.color`, `p.seed` | radians, `Color`, seed (defaults to the program seed) |
| `p.field`, `p.layer` | optional `Arc<Field>`, `Arc<Layer>` |

What the function sees in `ctx`: `ctx.layer()?` (filters and materials),
`ctx.object()?` (methods), `ctx.new_field()` (a zero field on the target grid, for
field ops), `density`, `inch`, `extent` (the target layer or region rectangle),
`canvas` (the full document rectangle), `seed`, and `scratch` (reusable buffers).

Rules that keep ops fast, deterministic and resolution independent:

- Loop with `doodla_core::par` (`rows_mut`, `rows_mut_init`, `bands_mut`,
  `strips_mut_init`); never use rayon or threads directly. Each piece writes its own
  rows or strips.
- Randomness only from `doodla_core::rng` (`rng(seed, stream)`, `hash2(seed, x, y)`),
  hashed from coordinates for per-pixel noise.
- Read lengths through `p.len`; band-limit detail below the pixel size instead of
  switching algorithms (see `doodla_core::noise::octaves_for`).
- Use `ctx.extent` for the pixels you iterate over, and `ctx.canvas` for defaults that
  belong to the whole document (a ramp's center and default radius, the tile period for
  `tile=True`, the area that scatter/pack/Voronoi cover). Outside a region render,
  `ctx.canvas` equals `ctx.extent`; during `render(..., region=...)`, `render.py` passes
  the full document rectangle via `_canvas` so region renders match the full render.
- Declare how far the op reads around each pixel, right after `reg.add(...)`, so
  `render(..., region=...)` can draw just enough margin and still match the full
  render pixel for pixel. Without a declaration a region render of any program that
  calls the op renders the whole document and crops it (correct, but slow):
  - `reg.set_reach("invert", Reach::Local)`: each pixel depends only on the same
    document point (color and tone, and materials or fields computed from document
    coordinates through `ctx.canvas`).
  - `reg.set_reach("blur", Reach::Lengths(&[("radius", 3.5)], 2.0))`: up to 3.5 times
    the `radius` length (in pixels; a Field's largest value) plus 2 pixels.
  - `reg.set_reach("glow", Reach::Fn(glow_reach))`: computed from the bound `Params`, in
    pixels; return `f64::INFINITY` when the result depends on the whole layer (for
    example `edges="wrap"`, or anything normalized over the image).
  The harness test `tests/harness/test_region_matches.py` shows how to check a
  declaration: a region must equal the same crop of a full render.
- Guard derived counts and allocations before allocating or iterating. The dispatcher
  already rejects `NaN` and `±Inf` on every numeric parameter (and `amount=`, `_size`,
  `_canvas`, `_density`, `_inch`) with an error naming the op and parameter, so ops do
  not need to repeat those checks. When a valid parameter can still derive an absurd
  count (for example `(width / pitch).ceil()` or a cell grid), call the helpers on
  `ctx` (or `doodla_core::op::check_*` with `MAX_PIXELS` / `MAX_BYTES`):
  - `ctx.check_count("lines", n, 1_000_000)?`
  - `ctx.check_count_f64("points", (w / pitch).ceil(), 1_000_000)?`
  - `ctx.check_grid("cells", gx, gy, doodla_core::op::MAX_PIXELS)?`
  - `ctx.check_alloc("scratch", n, size_of::<f32>(), doodla_core::op::MAX_BYTES)?`
- Light-like ops take `linear: bool` (default true) and wrap their work in
  `color::to_linear_premul` / `color::to_srgb_premul`.
- Reuse core kernels (`blur`, `resample`, `normals`, `blend`) before writing your own.
  If something you need belongs in core and is missing, add it in your crate with a
  `// TODO(consolidate)` note.
- Every public item gets a short doc comment. American English.

The real examples to copy are `blur` in `crates/doodla-filters/src/lib.rs` and
`noise` in `crates/doodla-fields/src/lib.rs`.

## How to add a family test

Rust unit tests for math live next to the code (`#[cfg(test)] mod tests`). Call your
op through a registry, the same way Python does:

```rust
let mut reg = Registry::new();
register(&mut reg);
let args = vec![("radius".to_string(), Value::Float(3.0))];
reg.call("blur", Target::Layer(&mut layer), args, Env::default())?;
```

Python tests live in `tests/<family>/test_*.py` and run with `./dev test <family>`:

```python
import numpy as np
import doodla as dd

def test_blur_softens_an_edge():
    a = np.zeros((64, 64, 4), np.float32)
    a[..., 3] = 1
    a[:, 32:, :3] = 1
    layer = dd.Layer.from_numpy(a)
    layer.blur(radius=3, edges="extend")
    px = layer.numpy()
    assert 0.5 < px[10, 31, 0] < 0.8
```

Keep test images small (64 to 256 px). Rendered images for looking go in `out/`,
which git ignores.
