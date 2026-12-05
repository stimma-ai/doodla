"""Showcase for the harness: standard inputs, inspection views, and export."""

import numpy as np
from _common import dd, grid, inputs

TITLE = "harness: standard inputs, looking, export"


def _paste(surface, layer):
    """Composites a whole-document layer onto a surface that may cover only a
    region of the document (its origin is not at zero then)."""
    ox, oy = surface.extent[:2]
    d = surface.density
    dd._native.composite(surface, layer, "normal", 1.0, -round(ox * d), -round(oy * d))


@dd.program(size=(1000, 1000))
def layered(p, radius: float = 18.0, seed: int = 3):
    """Named layers composited in order, built from standard inputs and a field."""
    _paste(p, inputs.scene(round(p.width * p.density), p.width))
    n = dd.noise(scale=180, octaves=4).numpy()
    glow = p.layer("glow", blend="screen", opacity=0.9)
    rgba = np.zeros(n.shape + (4,), np.float32)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 1.0, 0.55, 0.2
    rgba[..., 3] = np.clip((n - 0.55) * 4, 0, 1)
    dd._native.composite(glow, dd.Layer.from_numpy(rgba, density=p.density))
    glow.blur(radius)
    stamp = p.layer("stamp")
    _paste(stamp, inputs.shapes(round(p.width * p.density), p.width))


def _dither_demo(px: int = 256):
    """A very shallow dark ramp saved at 8 bits, plain and blue-noise dithered,
    contrast-stretched so the steps show."""
    import tempfile
    from pathlib import Path

    from PIL import Image

    a = np.zeros((px, px, 4), np.float32)
    a[..., 3] = 1
    a[..., :3] = (0.08 + np.linspace(0, 6 / 255, px, dtype=np.float32))[None, :, None]
    layer = dd.Layer.from_numpy(a)
    out = []
    with tempfile.TemporaryDirectory() as d:
        for dither in (False, True):
            path = Path(d) / f"{dither}.png"
            layer.save(str(path), dither=dither)
            x = np.asarray(Image.open(path)).astype(np.float32)[..., :3]
            x = (x - x.min()) / max(1.0, x.max() - x.min())
            out.append(Image.fromarray((x * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.NEAREST))
    return out


def sheet():
    px = 512
    cells, labels = [], []
    for name, layer in inputs.standard(px).items():
        cells.append(layer)
        labels.append(f"input: {name}")
    img = dd.render(layered, width=px)
    cells += [img, dd.look(img, grid=True), dd.look(img, grid=False, facts=True),
              dd.look(img, region=(120, 560, 260, 200), grid=True),
              dd.look(img, region=(120, 560, 260, 200), density=2, grid=True),
              dd.look(img, only="glow", grid=False), dd.look(img, only="stamp", grid=False)]
    labels += ["render: three layers", "look: grid in document units", "look: facts (ink boxes, clear space)",
               "look: region, preview pixels", "look: region re-rendered at density 2",
               "look: only='glow'", "look: only='stamp'"]
    blurred = inputs.photo("pearl-earring", px).blur(6)
    cells.append(dd.compare(inputs.photo("pearl-earring", px), blurred, labels=("photo", "blur(6)")))
    labels.append("compare: a, b, difference")
    plain, dith = _dither_demo()
    cells += [plain, dith]
    labels += ["8-bit export, no dither (stretched)", "8-bit export, blue-noise dither (stretched)"]
    return grid(cells, labels, cols=5, cell=px, title=TITLE,
                notes=f"facts for 'stamp': {img.facts['layers']['stamp'].get('ink_box')} ink box, "
                      f"{img.facts['layers']['stamp'].get('coverage')} coverage")


PROGRAMS = {"layered": layered}
