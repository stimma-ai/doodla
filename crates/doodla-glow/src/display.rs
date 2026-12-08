//! Specialty displays: vintage Nixie cold-cathode tubes and electromagnetic flip-dot boards.

use crate::beam::{GLOW, LINEAR, SEED, WHITEN, color3, finish, finish_args, glow_reach};
use crate::input;
use crate::light::{self, LightBuf, Prim, lin, scale3};
use crate::script_font::parse_stroke;
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
use doodla_core::op::{MAX_PIXELS, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Value};
use doodla_core::{Error, Layer, Result, par, rng};

const REGION: ParamSpec = ParamSpec::new("region", ParamKind::Any, doodla_core::op::DefaultValue::None)
    .doc("(x, y, width, height) the board fills; default the whole document.");

// ---------------------------------------------------------------------------
// nixie

/// Classic vintage cold-cathode wire numerals (4 x 6 grid, y down) modeled after
/// IN-18 / IN-14 Nixie cathodes: rounded open bends, curved stems, and crisp loops.
fn nixie_digit_strokes(c: char) -> Option<&'static str> {
    Some(match c {
        '0' => {
            "M 2.0,0.2 C 0.5,0.2 0.2,1.8 0.2,3.0 C 0.2,4.4 0.5,5.8 2.0,5.8 C 3.5,5.8 3.8,4.4 3.8,3.0 C 3.8,1.8 3.5,0.2 2.0,0.2"
        }
        '1' => "M 1.0,1.2 Q 1.8,0.8 2.1,0.2 L 2.1,5.8",
        '2' => "M 0.4,1.6 C 0.5,0.2 2.0,0.0 2.9,0.4 C 3.8,0.8 3.8,2.1 2.9,3.0 C 1.9,4.0 0.7,4.9 0.3,5.8 L 3.8,5.8",
        '3' => {
            "M 0.5,0.3 L 3.6,0.3 L 1.8,2.5 C 3.1,2.4 3.9,3.3 3.7,4.6 C 3.5,5.7 2.2,6.0 1.2,5.7 C 0.6,5.5 0.3,5.1 0.2,4.7"
        }
        '4' => "M 3.0,5.8 L 3.0,0.2 C 2.0,1.6 1.0,2.9 0.2,4.1 L 3.9,4.1",
        '5' => {
            "M 3.6,0.2 L 0.8,0.2 L 0.6,2.6 C 1.6,2.1 3.7,2.4 3.7,4.1 C 3.7,5.6 2.1,6.0 1.0,5.7 C 0.5,5.5 0.3,5.1 0.2,4.8"
        }
        '6' => {
            "M 3.3,0.4 C 2.3,-0.1 0.8,0.6 0.4,2.3 C 0.1,3.9 0.4,5.8 2.0,5.8 C 3.4,5.8 3.8,4.7 3.7,3.7 C 3.5,2.5 2.0,2.2 0.6,3.2"
        }
        '7' => "M 0.3,0.2 L 3.8,0.2 C 2.9,1.8 1.9,3.9 1.4,5.8",
        '8' => {
            "M 2.0,2.8 C 3.3,2.5 3.6,1.3 3.1,0.6 C 2.6,0.0 1.4,0.0 0.9,0.6 C 0.4,1.3 0.7,2.5 2.0,2.8 C 3.5,3.1 4.0,4.3 3.4,5.2 C 2.9,6.0 1.1,6.0 0.6,5.2 C 0.0,4.3 0.5,3.1 2.0,2.8"
        }
        '9' => {
            "M 3.4,2.8 C 2.1,3.7 0.6,3.4 0.4,2.2 C 0.2,1.1 0.9,0.2 2.0,0.2 C 3.5,0.2 3.8,2.0 3.6,3.7 C 3.3,5.3 1.9,6.1 0.7,5.6"
        }
        '-' => "M 0.6,3.0 L 3.4,3.0",
        '.' => "M 1.9,5.3 L 2.1,5.7",
        _ => return None,
    })
}

/// One Nixie tube cell in a row.
#[derive(Clone, Copy)]
enum NixieCell {
    Digit(char),
    Colon,
    Space,
}

/// Vintage Nixie cold-cathode display tubes.
pub const NIXIE: OpSpec = OpSpec {
    name: "nixie",
    family: "glow",
    kind: OpKind::Material,
    doc: "Vintage Nixie cold-cathode tubes in glass envelopes: warm orange wire digits behind a fine \
          honeycomb anode mesh, with stacked unlit cathodes, glass rim reflections and dark pin sockets. \
          Without x, y and size the row of tubes is fitted to the document and centered.\n\n\
          Examples:\n\
          p.background(8, 6, 5); p.nixie(\"23:59\")  # a clock filling the document\n\
          p.nixie(\"042\", x=500, y=200, height=300, align=\"center\")",
    params: &[
        ParamSpec::str("text", "").required().doc("Characters to display: 0-9, ':', '.', '-', and spaces."),
        ParamSpec::length("x", 0.0).optional().range(-1e9, 1e9).geo(doodla_core::op::Geo::X).doc(
            "Horizontal anchor: left edge, center or right edge according to align; default the document's center.",
        ),
        ParamSpec::length("y", 0.0)
            .optional()
            .range(-1e9, 1e9)
            .geo(doodla_core::op::Geo::Y)
            .doc("Top edge of the glass tubes; default centered."),
        ParamSpec::length("height", 220.0)
            .optional()
            .range(1e-3, 1e9)
            .sweep(60.0, 400.0)
            .doc("Height of a tube from exhaust tip to socket base; default as large as fits the document."),
        ParamSpec::choice("align", &["left", "center", "right"], "left").doc("Horizontal alignment around x."),
        ParamSpec::float("spacing", 0.12).range(0.0, 2.0).doc("Gap between tubes, as a fraction of the tube height."),
        ParamSpec::color("color", "#ff5a14").doc("Warm cathode discharge color."),
        ParamSpec::float("brightness", 1.35)
            .range(0.0, 50.0)
            .sweep(0.2, 3.0)
            .doc("Brightness of the glowing wire cathode."),
        ParamSpec::float("mesh", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Visibility of the fine honeycomb anode mesh in front of the digits."),
        ParamSpec::float("ghosts", 0.55)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Visibility of stacked unlit wire cathodes inside each tube."),
        ParamSpec::float("glass", 0.85)
            .range(0.0, 2.0)
            .sweep(0.0, 1.5)
            .doc("Strength of the glass cylinder, dome highlights and ceramic socket."),
        GLOW,
        ParamSpec::length("glow_radius", 34.0).range(0.0, 1e6).sweep(4.0, 100.0).doc("Reach of the halo."),
        WHITEN,
        LINEAR,
    ],
    run: nixie,
};

/// Coverage in `[0, 1]` of the fine honeycomb anode mesh wire at `(px, py)` with cell pitch `pitch`.
#[inline]
fn hex_mesh_cov(px: f32, py: f32, pitch: f32) -> f32 {
    const SQRT3: f32 = 1.732_050_8;
    const INV_SQRT3: f32 = 0.577_350_26;
    const HALF_SQRT3: f32 = 0.866_025_4;
    let inv = 1.0 / pitch.max(2.0);
    let x = px * inv;
    let y = py * inv;
    // Two offset rectangular lattices forming the hexagonal centers (flat-to-flat distance = 1).
    let ax = x - (x + 0.5).floor();
    let ay = y - (y * INV_SQRT3 + 0.5).floor() * SQRT3;
    let bx = (x - 0.5) - x.floor();
    let by = (y - HALF_SQRT3) - (y * INV_SQRT3).floor() * SQRT3;
    let (hx, hy) = if ax * ax + ay * ay < bx * bx + by * by { (ax.abs(), ay.abs()) } else { (bx.abs(), by.abs()) };
    // Exact distance to regular hexagon border (apothem = 0.5), zero sqrts!
    let d_px = (0.5 - hx.max(0.5 * hx + HALF_SQRT3 * hy)) * pitch;
    let half_wire = (pitch * 0.085).clamp(0.35, 1.3);
    (half_wire + 0.5 - d_px).clamp(0.0, 1.0)
}

/// Rasterizes thin wire segments into a local `bw x bh` coverage mask anchored at `(bx0, by0)`.
/// Only touches each segment's tight bounding box.
fn rasterize_wires(
    segs: &[([f32; 2], [f32; 2])],
    bx0: usize,
    by0: usize,
    bw: usize,
    bh: usize,
    wire_r: f32,
) -> Vec<f32> {
    let mut mask = vec![0.0f32; bw * bh];
    let reach = wire_r + 1.0;
    let reach2 = reach * reach;
    for &(a, b) in segs {
        let sx0 = ((a[0].min(b[0]) - reach).floor() as isize - bx0 as isize).max(0) as usize;
        let sx1 = (((a[0].max(b[0]) + reach).ceil() as isize - bx0 as isize).max(0) as usize).min(bw);
        let sy0 = ((a[1].min(b[1]) - reach).floor() as isize - by0 as isize).max(0) as usize;
        let sy1 = (((a[1].max(b[1]) + reach).ceil() as isize - by0 as isize).max(0) as usize).min(bh);
        if sx0 >= sx1 || sy0 >= sy1 {
            continue;
        }
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dy * dy;
        let inv_l2 = if l2 > 1e-8 { 1.0 / l2 } else { 0.0 };
        for ly in sy0..sy1 {
            let py = (by0 + ly) as f32 + 0.5;
            let ry_dy = (py - a[1]) * dy;
            let row = &mut mask[ly * bw..(ly + 1) * bw];
            for lx in sx0..sx1 {
                let px = (bx0 + lx) as f32 + 0.5;
                let t = (((px - a[0]) * dx + ry_dy) * inv_l2).clamp(0.0, 1.0);
                let vx = px - (a[0] + dx * t);
                let vy = py - (a[1] + dy * t);
                let d2 = vx * vx + vy * vy;
                if d2 < reach2 {
                    let cov = (wire_r + 0.5 - d2.sqrt()).clamp(0.0, 1.0);
                    if cov > row[lx] {
                        row[lx] = cov;
                    }
                }
            }
        }
    }
    mask
}

/// Converts a Nixie digit's strokes into pixel-space segments inside `[dx0..dx0+dw, dy0..dy0+dh]`.
fn digit_pixel_segs(c: char, dx0: f32, dy0: f32, dw: f32, dh: f32) -> Vec<([f32; 2], [f32; 2])> {
    let mut segs = Vec::new();
    let Some(raw) = nixie_digit_strokes(c) else {
        return segs;
    };
    let map = |p: [f64; 2]| [dx0 + (p[0] as f32 / 4.0) * dw, dy0 + (p[1] as f32 / 6.0) * dh];
    for st in raw.split(';') {
        let pts = parse_stroke(st);
        if pts.len() < 2 {
            continue;
        }
        // Keep every sharp corner (L vertices) verbatim; only thin gentle consecutive curve chords.
        let mut prev = map(pts[0]);
        let mut i = 1usize;
        while i < pts.len() {
            let cur = map(pts[i]);
            if i + 1 < pts.len() {
                let nxt = map(pts[i + 1]);
                let (ax, ay) = (cur[0] - prev[0], cur[1] - prev[1]);
                let (bx, by) = (nxt[0] - cur[0], nxt[1] - cur[1]);
                let la = ax.hypot(ay);
                let lb = bx.hypot(by);
                if la > 1e-4 && lb > 1e-4 && (ax * bx + ay * by) / (la * lb) > 0.94 && la + lb < dw * 0.45 {
                    // Smooth curve pair: skip `cur` and bridge straight to `nxt`.
                    segs.push((prev, nxt));
                    prev = nxt;
                    i += 2;
                    continue;
                }
            }
            if (cur[0] - prev[0]).hypot(cur[1] - prev[1]) > 1e-4 {
                segs.push((prev, cur));
                prev = cur;
            }
            i += 1;
        }
    }
    segs
}

/// Blends straight linear `src` with opacity `op` over an sRGB premultiplied layer pixel.
#[inline]
fn composite_over(px: &mut [f32], src: [f32; 3], op: f32) {
    crate::led::paint(px, src, op);
}

fn nixie(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let fin = finish_args(ctx, p, 0.0)?;
    let text = p.s("text");
    let cells: Vec<NixieCell> = text
        .chars()
        .map(|c| match c {
            ':' => NixieCell::Colon,
            ' ' => NixieCell::Space,
            _ => NixieCell::Digit(c),
        })
        .collect();
    if cells.len() > 2_000 {
        return Err(Error::value("nixie: text is too long"));
    }
    // Widths in tube heights: a digit tube, a colon tube, a gap.
    let unit = |c: NixieCell| match c {
        NixieCell::Digit(_) => 0.56,
        NixieCell::Colon => 0.28,
        NixieCell::Space => 0.34,
    };
    let spacing_f = p.f("spacing");
    let units: f64 = cells.iter().map(|&c| unit(c)).sum::<f64>() + spacing_f * cells.len().saturating_sub(1) as f64;
    let canvas = ctx.canvas;
    let size_doc = if p.is_set("height") {
        p.f("height")
    } else {
        (0.86 * canvas.w / units.max(0.1)).min(0.8 * canvas.h).max(1e-3)
    };
    let placed = p.is_set("x");
    let x_doc = if placed { p.f("x") } else { canvas.x + 0.5 * canvas.w };
    let y_doc = if p.is_set("y") { p.f("y") } else { canvas.y + 0.5 * (canvas.h - size_doc) };
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let size = (size_doc * layer.density) as f32;
    let spacing = spacing_f as f32 * size;
    let cell_w = |c: NixieCell| unit(c) as f32 * size;
    let total_w: f32 = cells.iter().map(|&c| cell_w(c)).sum::<f32>() + spacing * cells.len().saturating_sub(1) as f32;
    let d = layer.density as f32;
    let ax = (x_doc - layer.origin.0) as f32 * d;
    let y0_doc = (y_doc - layer.origin.1) as f32 * d;
    let x_start = match if placed { p.s("align") } else { "center" } {
        "center" => ax - 0.5 * total_w,
        "right" => ax - total_w,
        _ => ax,
    };

    let color = color3(p.color("color"), fin.linear);
    // Deep red-orange discharge sheath hugging the cathode wire.
    let sheath_color = [color[0] * 1.05, color[1] * 0.42, color[2] * 0.25];
    let bright = p.f("brightness") as f32;
    let mesh_str = p.f("mesh") as f32;
    let ghosts_str = p.f("ghosts") as f32;
    let glass_str = p.f("glass") as f32;

    let mut buf = LightBuf::try_like(layer, "nixie")?;
    let mut prims: Vec<Prim> = Vec::new();
    let mut cur_x = x_start;

    // Precompute tube geometry + ghost segments + emission primitives for each cell.
    struct TubeGeom {
        cx: f32,
        tw: f32,
        y_top: f32,
        y_bot: f32,
        is_colon: bool,
        ghost_segs: Vec<([f32; 2], [f32; 2])>,
    }
    let mut tubes: Vec<TubeGeom> = Vec::with_capacity(cells.len());

    let core_sigma = (size * 0.0135).max(0.7);
    let sheath_sigma = (size * 0.036).max(1.6);
    let dot_sigma = (size * 0.025).max(1.0);
    let dot_sheath_sigma = (size * 0.055).max(2.0);
    let core_rgb = scale3(color, bright * 1.45);
    let sheath_rgb = scale3(sheath_color, bright * 0.34);
    let dot_area = 2.0 * std::f32::consts::PI * dot_sigma * dot_sigma;
    let dot_sheath_area = 2.0 * std::f32::consts::PI * dot_sheath_sigma * dot_sheath_sigma;

    for &cell in &cells {
        let cw = cell_w(cell);
        match cell {
            NixieCell::Space => {}
            NixieCell::Colon => {
                let cx = cur_x + 0.5 * cw;
                let y_mid = y0_doc + 0.46 * size;
                let dy = 0.13 * size;
                if bright > 0.0 {
                    for sy in [y_mid - dy, y_mid + dy] {
                        prims.push(Prim::Dot {
                            c: [cx, sy],
                            e: scale3(color, bright * 1.65 * dot_area),
                            sigma: dot_sigma,
                        });
                        prims.push(Prim::Dot {
                            c: [cx, sy],
                            e: scale3(sheath_color, bright * 0.42 * dot_sheath_area),
                            sigma: dot_sheath_sigma,
                        });
                    }
                }
                tubes.push(TubeGeom {
                    cx,
                    tw: cw,
                    y_top: y0_doc + 0.08 * size,
                    y_bot: y0_doc + size,
                    is_colon: true,
                    ghost_segs: Vec::new(),
                });
            }
            NixieCell::Digit(ch) => {
                let cx = cur_x + 0.5 * cw;
                // Digit occupies the central chamber of the glass cylinder.
                let dw = cw * 0.56;
                let dh = size * 0.50;
                let dx0 = cx - 0.5 * dw;
                let dy0 = y0_doc + 0.21 * size;
                let active_segs = digit_pixel_segs(ch, dx0, dy0, dw, dh);
                if bright > 0.0 {
                    for &(a, b) in &active_segs {
                        prims.push(Prim::line(a, b, core_rgb, core_rgb, core_sigma, core_sigma));
                        prims.push(Prim::line(a, b, sheath_rgb, sheath_rgb, sheath_sigma, sheath_sigma));
                    }
                }
                let mut ghost_segs = Vec::new();
                if ghosts_str > 0.0 {
                    // Stack 3 classic background cathode shapes (skipping the currently lit digit).
                    let mut count = 0usize;
                    for &gch in &['8', '3', '0', '5'] {
                        if gch == ch || count >= 3 {
                            continue;
                        }
                        let ox = (count as f32 - 1.0) * 0.015 * size;
                        let oy = (count as f32 - 1.0) * 0.010 * size;
                        ghost_segs.extend(digit_pixel_segs(gch, dx0 + ox, dy0 + oy, dw, dh));
                        count += 1;
                    }
                }
                tubes.push(TubeGeom { cx, tw: cw, y_top: y0_doc, y_bot: y0_doc + size, is_colon: false, ghost_segs });
            }
        }
        cur_x += cw + spacing;
    }

    // Deposit all glowing wire cathodes in parallel into LightBuf.
    light::splat(&mut buf, &prims);

    // Paint glass envelopes, ceramic sockets, ghost wire cathodes, and apply the front honeycomb anode mesh
    // inside each tube's bounding box.
    let mesh_pitch = (size * 0.052).max(4.5);
    let wire_r = (size * 0.0105).max(0.75);

    for tube in &tubes {
        let half_w = 0.5 * tube.tw;
        let bx0 = (tube.cx - half_w - 3.0).floor().max(0.0) as usize;
        let bx1 = ((tube.cx + half_w + 3.0).ceil().max(0.0) as usize).min(w);
        let by0 = (tube.y_top - 3.0).floor().max(0.0) as usize;
        let by1 = ((tube.y_bot + 3.0).ceil().max(0.0) as usize).min(h);
        if bx0 >= bx1 || by0 >= by1 {
            continue;
        }
        let bw = bx1 - bx0;
        let bh = by1 - by0;
        let ghost_mask = if ghosts_str > 0.0 && !tube.ghost_segs.is_empty() {
            Some(rasterize_wires(&tube.ghost_segs, bx0, by0, bw, bh, wire_r))
        } else {
            None
        };
        buf.expand_bounds(bx0, by0, bx1, by1);
        let th = tube.y_bot - tube.y_top;
        // Vertical proportions of the tube (fraction of `th`):
        // 0.00..0.06: blown glass exhaust tip
        // 0.05..0.82: glass envelope (rounded dome top 0.05..0.22, straight cylinder 0.22..0.82)
        // 0.80..0.94: dark ribbed bakelite/ceramic socket + metallic ring
        // 0.94..1.00: bottom contact pins
        let y_dome_top = tube.y_top + 0.05 * th;
        let y_shoulder = tube.y_top + 0.21 * th;
        let y_sock_top = tube.y_top + 0.81 * th;
        let y_pins_top = tube.y_top + 0.94 * th;
        let dome_rx = half_w;
        let dome_ry = (y_shoulder - y_dome_top).max(1.0);
        let tip_rx = half_w * 0.17;
        let tip_ry = (0.065 * th).max(1.0);
        let y_tip_base = y_dome_top + 0.015 * th;
        let sock_hw = half_w * 1.03;

        let stride = w * 4;
        let lay_slice = &mut layer.data[by0 * stride..by1 * stride];
        let emit_ptr = buf.data[by0 * stride..by1 * stride].as_mut_ptr() as usize;
        let ghost_ref = ghost_mask.as_deref();

        par::rows_mut(lay_slice, stride, |ry_rel, lrow| {
            let y = by0 + ry_rel;
            let py = y as f32 + 0.5;
            // SAFETY: each row index `ry_rel` is disjoint across parallel workers.
            let erow = unsafe { std::slice::from_raw_parts_mut((emit_ptr as *mut f32).add(ry_rel * stride), stride) };
            let grow = ghost_ref.map(|m| &m[ry_rel * bw..(ry_rel + 1) * bw]);

            for x in bx0..bx1 {
                let px = x as f32 + 0.5;
                let dx = px - tube.cx;
                let adx = dx.abs();
                let o = x * 4;

                // 1. Contact pins at bottom (below ceramic socket).
                if glass_str > 0.0 && py >= y_pins_top && py <= tube.y_bot {
                    let n_pins = if tube.is_colon { 2 } else { 5 };
                    let pin_span = sock_hw * 1.35;
                    let pin_hw = (half_w * 0.055).max(0.8);
                    let mut pin_cov = 0.0f32;
                    for pi in 0..n_pins {
                        let frac = if n_pins == 1 { 0.0 } else { pi as f32 / (n_pins - 1) as f32 - 0.5 };
                        let pcx = tube.cx + frac * pin_span;
                        let pd = (px - pcx).abs();
                        let c = (pin_hw + 0.5 - pd).clamp(0.0, 1.0);
                        if c > pin_cov {
                            pin_cov = c;
                        }
                    }
                    let tip_fade = ((tube.y_bot - py) / (0.015 * th).max(1.0)).clamp(0.0, 1.0);
                    pin_cov *= tip_fade;
                    if pin_cov > 0.0 {
                        let shade = 0.45 + 0.4 * (1.0 - (dx / sock_hw).abs().min(1.0));
                        let metal = [0.065 * shade * glass_str, 0.055 * shade * glass_str, 0.042 * shade * glass_str];
                        composite_over(&mut lrow[o..o + 4], metal, pin_cov);
                    }
                    continue;
                }

                // 2. Ceramic/bakelite socket base + metallic collar.
                if glass_str > 0.0 && py >= y_sock_top && py < y_pins_top {
                    let cov = (sock_hw + 0.5 - adx).clamp(0.0, 1.0)
                        * ((py - y_sock_top + 0.5).clamp(0.0, 1.0))
                        * ((y_pins_top - py + 0.5).clamp(0.0, 1.0));
                    if cov > 0.0 {
                        let u = (dx / sock_hw).clamp(-1.0, 1.0);
                        let z = (1.0 - u * u).max(0.0).sqrt();
                        // Cylindrical shading from top-left light.
                        let ndl = (-0.42 * u + 0.85 * z).max(0.0);
                        let spec = ((-0.32 * u + 0.94 * z).max(0.0)).powf(24.0);
                        let v_sock = (py - y_sock_top) / (y_pins_top - y_sock_top).max(1.0);
                        let is_collar = v_sock < 0.22;
                        let is_band = (v_sock - 0.55).abs() < 0.08;
                        let base = if is_collar {
                            // Brushed metallic collar ring catching warm orange light from above.
                            let warm = bright.min(1.8) * (1.0 - v_sock / 0.22) * 0.08;
                            [
                                (0.045 * ndl + 0.09 * spec + warm * color[0]) * glass_str,
                                (0.043 * ndl + 0.09 * spec + warm * color[1]) * glass_str,
                                (0.046 * ndl + 0.09 * spec + warm * color[2]) * glass_str,
                            ]
                        } else {
                            let rib = if is_band { 0.65 } else { 1.0 };
                            [
                                (0.011 + 0.022 * ndl * rib + 0.018 * spec) * glass_str,
                                (0.010 + 0.019 * ndl * rib + 0.015 * spec) * glass_str,
                                (0.010 + 0.018 * ndl * rib + 0.014 * spec) * glass_str,
                            ]
                        };
                        composite_over(&mut lrow[o..o + 4], base, cov);
                        // Socket blocks emission behind it.
                        let keep = 1.0 - cov;
                        erow[o] *= keep;
                        erow[o + 1] *= keep;
                        erow[o + 2] *= keep;
                    }
                    continue;
                }

                // 3. Glass envelope (cylinder + rounded dome + exhaust pip).
                let env_sdf = if py < y_shoulder {
                    // Rounded dome top (ellipse) unioned with small exhaust pip at top center.
                    let ex = dx / dome_rx;
                    let ey = (py - y_shoulder) / dome_ry;
                    let d_dome = ((ex * ex + ey * ey).sqrt() - 1.0) * dome_rx.min(dome_ry);
                    let tx = dx / tip_rx;
                    let ty = (py - y_tip_base) / tip_ry;
                    let d_tip =
                        if py <= y_tip_base { ((tx * tx + ty * ty).sqrt() - 1.0) * tip_rx.min(tip_ry) } else { 1e6 };
                    d_dome.min(d_tip)
                } else if py <= y_sock_top {
                    adx - half_w
                } else {
                    1e6
                };

                let env_cov = (0.5 - env_sdf).clamp(0.0, 1.0);
                if env_cov <= 0.0 {
                    continue;
                }

                // Normalized radial coordinate across the glass cylinder.
                let r_norm = (dx / half_w).clamp(-1.0, 1.0);
                let ar = r_norm.abs();
                let z = (1.0 - ar * ar).max(0.0).sqrt();

                // Interior chamber starts inside the glass wall.
                let inner_cov = (-env_sdf - half_w * 0.075).clamp(0.0, 1.0);

                // Dark vacuum chamber.
                let mut col = [0.007, 0.005, 0.005];
                let mut op = 0.78 * glass_str.clamp(0.0, 1.0);

                // Warm proximity derived directly from the already-splatted cathode sheath energy.
                let em = erow[o].max(erow[o + 1]).max(erow[o + 2]);
                let warm_prox = (em * 0.9 + 0.12 * bright.min(1.5)).min(1.6) * if bright > 0.0 { 1.0 } else { 0.0 };

                // Vertical cathode support posts inside the lower interior.
                if inner_cov > 0.0 && py > y_shoulder + 0.1 * th && !tube.is_colon {
                    for &side in &[-0.68f32, 0.68f32] {
                        let pd = (dx - side * half_w).abs();
                        let post_cov = (wire_r * 1.1 + 0.5 - pd).clamp(0.0, 1.0) * inner_cov;
                        if post_cov > 0.0 {
                            col[0] += 0.016 * post_cov;
                            col[1] += 0.012 * post_cov;
                            col[2] += 0.011 * post_cov;
                        }
                    }
                }

                // Unlit stacked ghost wire cathodes inside the chamber (pre-rasterized).
                if inner_cov > 0.0 {
                    if let Some(gr) = grow {
                        let gcov = gr[x - bx0] * inner_cov * ghosts_str;
                        if gcov > 0.0 {
                            // Dark steel wire catching warm orange reflection from the active cathode.
                            let glint = 0.022 + 0.12 * warm_prox;
                            col[0] += gcov * (0.015 + glint * (0.35 + 0.65 * color[0]));
                            col[1] += gcov * (0.013 + glint * (0.25 + 0.75 * color[1]));
                            col[2] += gcov * (0.014 + glint * (0.20 + 0.80 * color[2]));
                        }
                    }
                }

                // Subtle ionized internal chamber scatter (warm orange inside the glass).
                if inner_cov > 0.0 && warm_prox > 0.0 {
                    let scatter = 0.024 * warm_prox * inner_cov;
                    col[0] += scatter * color[0];
                    col[1] += scatter * color[1] * 0.55;
                    col[2] += scatter * color[2] * 0.35;
                }

                // Honeycomb anode mesh in front of the cathodes.
                if inner_cov > 0.0 && mesh_str > 0.0 && py > y_dome_top + 0.09 * th && py < y_sock_top - 0.04 * th {
                    let mc = hex_mesh_cov(px - tube.cx, py - tube.y_top, mesh_pitch) * inner_cov * mesh_str;
                    if mc > 0.0 {
                        // Mesh partially occludes the glowing cathode behind it.
                        let att = 1.0 - 0.44 * mc;
                        erow[o] *= att;
                        erow[o + 1] *= att;
                        erow[o + 2] *= att;
                        // Fine dark mesh wire with subtle warm bounce near the lit cathode.
                        let wire_glint = 0.014 + 0.055 * warm_prox;
                        col[0] = col[0] * (1.0 - 0.35 * mc) + mc * (0.010 + wire_glint * color[0]);
                        col[1] = col[1] * (1.0 - 0.35 * mc) + mc * (0.010 + wire_glint * color[1]);
                        col[2] = col[2] * (1.0 - 0.35 * mc) + mc * (0.011 + wire_glint * color[2]);
                    }
                }

                // Cylindrical glass envelope reflections: clear blown-glass streaks + Fresnel rim.
                if glass_str > 0.0 {
                    let rim = ar.powf(5.0);
                    let left_streak = (-((r_norm + 0.75) / 0.11).powi(2)).exp();
                    let right_streak = (-((r_norm - 0.80) / 0.08).powi(2)).exp() * 0.55;
                    let vert_fade = ((py - y_dome_top) / (0.15 * th).max(1.0)).clamp(0.0, 1.0)
                        * ((y_sock_top - py) / (0.08 * th).max(1.0)).clamp(0.0, 1.0);
                    let dome_hl = if py < y_shoulder + 0.08 * th {
                        let hx = (r_norm + 0.44) / 0.26;
                        let hy = (py - (y_dome_top + 0.10 * th)) / (0.072 * th).max(1.0);
                        (-(hx * hx + hy * hy)).exp() * 0.16
                    } else {
                        0.0
                    };
                    let sheen = (left_streak * 0.14 + right_streak * 0.10) * vert_fade + rim * 0.11 + dome_hl;
                    let warm_rim = rim * 0.10 * warm_prox;
                    col[0] += (sheen * 0.92 + warm_rim * color[0]) * glass_str;
                    col[1] += (sheen * 0.95 + warm_rim * color[1]) * glass_str;
                    col[2] += (sheen * 1.00 + warm_rim * color[2]) * glass_str;
                    op = (op + 0.14 * rim * glass_str + 0.05 * (1.0 - z)).clamp(0.0, 1.0);
                }

                composite_over(&mut lrow[o..o + 4], col, env_cov * op);
            }
        });
    }

    finish(layer, buf, &fin);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// flip_dot

/// Source sampled by `flip_dot`: a `Field` of flip amount 0..1 or a `Layer` of colors.
enum FlipSource {
    Field(std::sync::Arc<doodla_core::Field>),
    Layer(std::sync::Arc<Layer>),
}

impl FlipSource {
    /// Returns `(flip_amount 0..1, linear front RGB)` at document point `(x, y)`.
    fn sample(&self, x: f64, y: f64, front: [f32; 3]) -> (f32, [f32; 3]) {
        match self {
            FlipSource::Field(f) => {
                if f.width == 0 || f.height == 0 {
                    return (0.0, front);
                }
                let v = f.sample(x, y);
                (if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }, front)
            }
            FlipSource::Layer(l) => {
                if l.width == 0 || l.height == 0 {
                    return (0.0, front);
                }
                let gx = ((x - l.origin.0) * l.density - 0.5).clamp(0.0, (l.width - 1) as f64);
                let gy = ((y - l.origin.1) * l.density - 0.5).clamp(0.0, (l.height - 1) as f64);
                let p = l.pixel(gx.round() as usize, gy.round() as usize);
                let a = if p[3].is_finite() { p[3].clamp(0.0, 1.0) } else { 0.0 };
                if a <= 0.0 {
                    return (0.0, front);
                }
                let rgb = [0, 1, 2].map(|k| {
                    let c = p[k] / a;
                    srgb_to_linear_fast(if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 })
                });
                let peak = rgb[0].max(rgb[1]).max(rgb[2]).clamp(0.0, 1.0) * a;
                (peak, rgb)
            }
        }
    }
}

/// An electromagnetic flip-dot mechanical display board.
pub const FLIP_DOT: OpSpec = OpSpec {
    name: "flip_dot",
    family: "glow",
    kind: OpKind::Material,
    doc: "An electromagnetic flip-dot display board: matte two-sided circular discs pivoting on diagonal \
          hinges inside recessed pockets. A Field flips discs between back_color and color; a Layer shows \
          its colors on the flipped faces. Use levels=0 for smooth mid-flip motion.\n\n\
          Examples:\n\
          p.background(0); p.flip_dot(dd.text_field(\"DEPARTURES\", 500, 560, font_size=160, align=\"center\"), pitch=16)\n\
          p.flip_dot(photo, pitch=20, levels=0)  # a picture's colors on the faces, discs part-way through flips",
    params: &[
        ParamSpec::new("source", ParamKind::Any, doodla_core::op::DefaultValue::Required)
            .doc("What to show: a Field of 0..1 flip state, or a Layer of colors."),
        ParamSpec::length("pitch", 18.0).range(1e-3, 1e6).sweep(8.0, 40.0).doc("Distance between dot centers."),
        ParamSpec::color("color", "#d8ff2a").doc("Matte front-face color for a Field source."),
        ParamSpec::color("back_color", "#1a1c20").doc("Matte back-face color when a disc is flipped off."),
        ParamSpec::color("board", "#0b0c0e").doc("Chassis frame color between pockets; none to leave the layer."),
        ParamSpec::float("diameter_fraction", 0.80)
            .range(0.2, 0.96)
            .sweep(0.5, 0.92)
            .doc("Disc diameter as a fraction of the pitch."),
        ParamSpec::int("levels", 2)
            .range(0.0, 256.0)
            .doc("Quantization levels (2 snaps discs fully on or off; 0 allows smooth mid-flip angles)."),
        ParamSpec::angle("angle", std::f64::consts::FRAC_PI_4)
            .sweep(0.0, std::f64::consts::FRAC_PI_2)
            .doc("Hinge axis angle in radians (or e.g. '45deg' for classic diagonal transit flip-dots)."),
        ParamSpec::float("jitter", 0.25)
            .range(0.0, 1.0)
            .sweep(0.0, 0.6)
            .doc("Mechanical variation in rest angle and wear from disc to disc."),
        SEED,
        REGION,
    ],
    run: flip_dot,
};

fn flip_dot(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let source = match p.get("source") {
        Value::Field(f) => FlipSource::Field(f.clone()),
        Value::Layer(l) => FlipSource::Layer(l.clone()),
        v => return Err(Error::type_(format!("flip_dot: source expects a Field or a Layer, got {}", v.type_name()))),
    };
    let region = input::rect(p.get("region"), "flip_dot: region")?;
    let canvas = ctx.canvas;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let [rx, ry, rw, rh] = input::rect_px(region, canvas, layer);
    let pitch_d = p.len("pitch");
    let nxf = (rw / pitch_d).floor().max(1.0);
    let nyf = (rh / pitch_d).floor().max(1.0);
    // Discs finer than a few pixels cannot be drawn one by one: each pixel shows the
    // mean of its cell instead.
    let fine = pitch_d < 3.0;
    let (nx, ny) = if fine {
        (
            doodla_core::op::check_count_f64("flip_dot", "dots across", nxf, usize::MAX >> 16)?,
            doodla_core::op::check_count_f64("flip_dot", "dots down", nyf, usize::MAX >> 16)?,
        )
    } else {
        let nx = doodla_core::op::check_count_f64("flip_dot", "dots across", nxf, MAX_PIXELS)?;
        let ny = doodla_core::op::check_count_f64("flip_dot", "dots down", nyf, MAX_PIXELS)?;
        doodla_core::op::check_grid("flip_dot", "dots", nx, ny, MAX_PIXELS)?;
        (nx, ny)
    };
    let pitch = pitch_d as f32;
    let ox = (rx + (rw - nxf * pitch_d) * 0.5) as f32;
    let oy = (ry + (rh - nyf * pitch_d) * 0.5) as f32;
    let front_col = lin(p.color("color"));
    let back_col = lin(p.color("back_color"));
    let board_a = if p.is_set("board") { p.color("board").a.clamp(0.0, 1.0) } else { 0.0 };
    let board = p.is_set("board").then(|| lin(doodla_core::Color { a: 1.0, ..p.color("board") }));
    let levels = p.i("levels").max(0) as f32;
    let jitter = p.f("jitter") as f32;
    let seed = p.seed("seed");
    let size_frac = p.f("diameter_fraction") as f32;

    let (d, org) = (layer.density, layer.origin);

    // Precompute per-dot state: (flip_angle_rad, shade_jitter, front_rgb).
    #[derive(Clone, Copy)]
    struct DotState {
        theta: f32,
        wear: f32,
        rgb: [f32; 3],
    }

    let src = &source;
    let dot_state = |i: usize, j: usize| -> DotState {
        let mut amt = 0.0f32;
        let mut rgb = [0.0f32; 3];
        for (sx, sy) in [(0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7)] {
            let x = org.0 + ((ox + (i as f32 + sx) * pitch) as f64) / d;
            let y = org.1 + ((oy + (j as f32 + sy) * pitch) as f64) / d;
            let (a, c) = src.sample(x, y, front_col);
            amt += 0.25 * a;
            rgb[0] += 0.25 * c[0];
            rgb[1] += 0.25 * c[1];
            rgb[2] += 0.25 * c[2];
        }
        if levels >= 2.0 {
            let steps = levels - 1.0;
            amt = (amt * steps).round() / steps;
        }
        let u1 = rng::unit_f32(rng::hash3(seed ^ 0xF11D, i as i64, j as i64, 1));
        let u2 = rng::unit_f32(rng::hash3(seed ^ 0xF11D, i as i64, j as i64, 2));
        // Real flip-dots rest slightly cocked (~10 deg + jitter) against their mechanical stops.
        let stop_tilt = 0.14 + jitter * 0.24 * u1;
        let theta = stop_tilt + amt * (std::f32::consts::PI - 2.0 * stop_tilt);
        let wear = 1.0 + (u2 - 0.5) * 0.14 * jitter;
        DotState { theta, wear, rgb }
    };
    let dots: Vec<DotState> = if fine {
        Vec::new()
    } else {
        par::map(ny, |j| (0..nx).map(|i| dot_state(i, j)).collect::<Vec<_>>()).into_iter().flatten().collect()
    };

    let x0 = rx.floor().clamp(0.0, w as f64) as usize;
    let x1 = (rx + rw).ceil().clamp(0.0, w as f64) as usize;
    let y0 = ry.floor().clamp(0.0, h as f64) as usize;
    let y1 = (ry + rh).ceil().clamp(0.0, h as f64) as usize;
    if x0 >= x1 || y0 >= y1 {
        return Ok(Value::None);
    }

    let r_disc = 0.5 * pitch * size_frac;
    let r_pocket = 0.5 * pitch * (size_frac + 0.085).min(0.97);
    let r_bevel = (r_pocket + (pitch * 0.045).max(0.8)).min(0.5 * pitch);
    let inv_pitch = 1.0 / pitch;
    let inv_rd = 1.0 / r_disc.max(1e-6);

    let ang = p.angle("angle") as f32;
    let (ca, sa) = (ang.cos(), ang.sin());
    // Hinge axis H = (ca, sa); perpendicular axis P = (-sa, ca).
    // Overhead-left directional light (normalized).
    const L: [f32; 3] = [-0.36, -0.54, 0.76];
    let board_base = board.unwrap_or([0.008, 0.009, 0.011]);
    let cavity_col = scale3(board_base, 0.32);

    let stride = w * 4;
    let lay_slice = &mut layer.data[y0 * stride..y1 * stride];
    let dots_ref = &dots;
    // Writes the board (or what shows through it) into a pixel.
    let put = |px: &mut [f32], c: [f32; 3], cov: f32| {
        if board.is_some() && board_a >= 1.0 {
            for k in 0..3 {
                px[k] = linear_to_srgb_fast(c[k].clamp(0.0, 1.0));
            }
            px[3] = 1.0;
        } else {
            let a = if board.is_some() { cov + board_a * (1.0 - cov) } else { cov };
            composite_over(px, c, a);
        }
    };
    // How much of the front face shows (0 back, 1 front), blending through edge-on so a
    // flipping disc never jumps, and the matching rest offset along the hinge normal.
    let face = |st: &DotState| -> (f32, f32) {
        let ct = st.theta.cos();
        let e = (0.5 - 0.5 * (ct / 0.12)).clamp(0.0, 1.0);
        (e * e * (3.0 - 2.0 * e), -0.035 * (ct / 0.12).clamp(-1.0, 1.0))
    };
    // The lit color of a disc's visible faces at normalized disc point (un, vn).
    let disc_rgb = |st: &DotState, wf: f32, un: f32, vn: f32, er: f32| -> [f32; 3] {
        let ct = st.theta.cos();
        let st_sin = st.theta.sin();
        let edge_t = ((er - 0.86) / 0.14).clamp(0.0, 1.0);
        let edge_lit = ((-un * L[0] - vn * L[1]).max(0.0)) * edge_t * 0.06;
        let edge_dark = 1.0 - 0.14 * edge_t * edge_t;
        // When near 90 deg (edge-on mid-flip), the metal rim glints.
        let edge_on = (1.0 - (ct.abs() / 0.18).min(1.0)).max(0.0);
        let mut out = [0.0f32; 3];
        for (side, wgt) in [(1.0f32, wf), (-1.0f32, 1.0 - wf)] {
            if wgt <= 0.0 {
                continue;
            }
            let face_rgb = if side > 0.0 { st.rgb } else { back_col };
            // Front face normal tilts along +P when resting at theta ~ pi - stop_tilt,
            // back face tilts along -P when theta ~ stop_tilt.
            let n_p = side * st_sin;
            let ndl = (n_p * (-sa) * L[0] + n_p * ca * L[1] + ct.abs() * L[2]).max(0.0);
            let shade = (0.24 + 0.88 * ndl) * st.wear * edge_dark;
            for k in 0..3 {
                out[k] += wgt * face_rgb[k] * shade;
            }
        }
        [out[0] + edge_lit + edge_on * 0.14, out[1] + edge_lit + edge_on * 0.14, out[2] + edge_lit + edge_on * 0.13]
    };

    if fine {
        let area = |r: f32| (std::f32::consts::PI * r * r / (pitch * pitch)).min(1.0);
        let pocket = area(r_pocket);
        par::rows_mut(lay_slice, stride, |ry_rel, lrow| {
            let py = (y0 + ry_rel) as f32 + 0.5;
            let fj = ((py - oy) * inv_pitch).floor();
            for x in x0..x1 {
                let fi = ((x as f32 + 0.5 - ox) * inv_pitch).floor();
                let o = x * 4;
                if fj < 0.0 || fi < 0.0 || fj >= nyf as f32 || fi >= nxf as f32 {
                    if let Some(b) = board {
                        put(&mut lrow[o..o + 4], b, 0.0);
                    }
                    continue;
                }
                let st = dot_state(fi as usize, fj as usize);
                let (wf, _) = face(&st);
                let fill = area(r_disc) * st.theta.cos().abs().max(0.09);
                let dc = disc_rgb(&st, wf, 0.0, 0.0, 0.0);
                let c = [0, 1, 2].map(|k| {
                    let bg = board_base[k] * (1.0 - pocket) + cavity_col[k] * pocket;
                    bg * (1.0 - fill) + dc[k] * fill
                });
                put(&mut lrow[o..o + 4], c, if board.is_some() { 1.0 } else { pocket });
            }
        });
        return Ok(Value::None);
    }

    par::rows_mut(lay_slice, stride, |ry_rel, lrow| {
        let y = y0 + ry_rel;
        let py = y as f32 + 0.5;
        let fj = (py - oy) * inv_pitch;
        let in_grid_y = fj >= 0.0 && (fj as usize) < ny;
        let j = if in_grid_y { fj as usize } else { 0 };
        let cy = oy + (j as f32 + 0.5) * pitch;
        let dy = py - cy;

        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let o = x * 4;
            let fi = (px - ox) * inv_pitch;
            if !in_grid_y || fi < 0.0 || (fi as usize) >= nx {
                if let Some(b) = board {
                    put(&mut lrow[o..o + 4], b, 0.0);
                }
                continue;
            }
            let i = fi as usize;
            let cx = ox + (i as f32 + 0.5) * pitch;
            let dx = px - cx;
            let r = (dx * dx + dy * dy).sqrt();

            // Outer flat board outside the pocket bevel.
            if r > r_bevel + 0.5 {
                if let Some(b) = board {
                    put(&mut lrow[o..o + 4], b, 0.0);
                }
                continue;
            }

            // Pocket & bevel shading.
            let pocket_cov = (r_pocket + 0.5 - r).clamp(0.0, 1.0);
            let bevel_cov = (r_bevel + 0.5 - r).clamp(0.0, 1.0);
            // Inner bevel ring faces inward: normal points toward (-dx/r, -dy/r, 0.5).
            let mut bg = board_base;
            if bevel_cov > 0.0 && pocket_cov < 1.0 {
                let inv_r = if r > 1e-5 { 1.0 / r } else { 0.0 };
                let ndl_bev = ((-dx * inv_r) * L[0] + (-dy * inv_r) * L[1] + 0.5 * L[2]).max(0.0);
                let rim_l = 0.006 + 0.026 * ndl_bev;
                let t = bevel_cov * (1.0 - pocket_cov);
                for k in 0..3 {
                    bg[k] = board_base[k] * (1.0 - t) + (board_base[k] + rim_l) * t;
                }
            }
            if pocket_cov > 0.0 {
                for k in 0..3 {
                    bg[k] = bg[k] * (1.0 - pocket_cov) + cavity_col[k] * pocket_cov;
                }
            }

            // Project pixel into hinge coordinates (u along hinge, v perpendicular to hinge).
            let u = dx * ca + dy * sa;
            let v = -dx * sa + dy * ca;

            // Tiny metallic hinge pins at the two ends of the hinge axis.
            let pin_cov = if u.abs() > r_disc * 0.86 && u.abs() < r_pocket + 0.6 && v.abs() < r_disc * 0.13 + 0.5 {
                (r_disc * 0.12 + 0.5 - v.abs()).clamp(0.0, 1.0) * (r_pocket + 0.5 - u.abs()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if pin_cov > 0.0 {
                let pin_c = [0.032, 0.034, 0.038];
                for k in 0..3 {
                    bg[k] = bg[k] * (1.0 - pin_cov) + pin_c[k] * pin_cov;
                }
            }

            // Disc geometry & shading.
            let st = dots_ref[j * nx + i];
            let ct = st.theta.cos();
            let st_sin = st.theta.sin();
            let (wf, shift) = face(&st);
            let cos_eff = ct.abs().max(0.09);
            // Slight mechanical offset along hinge perpendicular as the disc rests against one stop.
            let v_shift = shift * r_disc;
            let vn = (v - v_shift) / (r_disc * cos_eff);
            let un = u * inv_rd;
            let er = (un * un + vn * vn).sqrt();
            // Approximate pixel-space SDF to the foreshortened ellipse for clean antialiasing.
            let scale_px = r_disc * (cos_eff + (1.0 - cos_eff) * (un * un / (un * un + vn * vn + 1e-6)));
            let disc_cov = (0.5 - (er - 1.0) * scale_px).clamp(0.0, 1.0);

            // Soft crescent shadow cast by the tilted disc onto the pocket floor.
            if disc_cov < 1.0 && pocket_cov > 0.0 {
                let sv = (v - v_shift - 0.12 * r_disc * st_sin) / (r_disc * (cos_eff + 0.12).min(1.0));
                let su = (u - 0.08 * r_disc) * inv_rd;
                let sr = (su * su + sv * sv).sqrt();
                let sh = (1.0 - ((sr - 0.85) / 0.35).clamp(0.0, 1.0)) * 0.65 * pocket_cov;
                let k = 1.0 - sh;
                bg[0] *= k;
                bg[1] *= k;
                bg[2] *= k;
            }

            let mut final_c = bg;
            if disc_cov > 0.0 {
                let mut dc = disc_rgb(&st, wf, un, vn, er);
                // Subtle matte top-left gradient across the slightly cupped disc surface.
                let cup = 1.0 - 0.05 * (dx * inv_rd * 0.6 + dy * inv_rd * 0.8);
                for k in 0..3 {
                    dc[k] *= cup;
                    final_c[k] = bg[k] * (1.0 - disc_cov) + dc[k] * disc_cov;
                }
            }
            put(&mut lrow[o..o + 4], final_c, bevel_cov.max(disc_cov));
        }
    });

    Ok(Value::None)
}

/// Declares how far each op of this module reads around a pixel.
pub(crate) fn set_reach(reg: &mut Registry) {
    reg.set_reach("nixie", Reach::Fn(glow_reach));
    reg.set_reach("flip_dot", Reach::Local);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::register;
    use doodla_core::op::{Env, Registry, Target};
    use doodla_core::{Color, Field};
    use std::sync::Arc;

    fn call(op: &str, l: &mut Layer, args: Vec<(&str, Value)>) {
        let mut reg = Registry::new();
        register(&mut reg);
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        reg.call(op, Target::Layer(l), args, Env::default()).unwrap();
    }

    #[test]
    fn nixie_lights_warm_orange_and_every_digit_parses() {
        for c in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '-', '.'] {
            let segs = digit_pixel_segs(c, 0.0, 0.0, 40.0, 60.0);
            assert!(!segs.is_empty(), "nixie digit {c:?} produced no segments");
        }
        // Verify sharp L corners on 3 and 5 are preserved on their top bars.
        let s3 = digit_pixel_segs('3', 0.0, 0.0, 40.0, 60.0);
        assert!(s3.iter().any(|&(a, b)| a[1] < 5.0 && b[1] < 5.0 && (b[0] - a[0]).abs() > 20.0));
        let s5 = digit_pixel_segs('5', 0.0, 0.0, 40.0, 60.0);
        assert!(s5.iter().any(|&(a, b)| a[1] < 5.0 && b[1] < 5.0 && (b[0] - a[0]).abs() > 20.0));
        let mut l = Layer::filled(260, 180, 1.0, Color::rgb(0.01, 0.01, 0.012));
        call(
            "nixie",
            &mut l,
            vec![
                ("text", Value::Str("42".into())),
                ("x", Value::Float(130.0)),
                ("y", Value::Float(20.0)),
                ("height", Value::Float(140.0)),
                ("align", Value::Str("center".into())),
            ],
        );
        // Should have hot orange-red pixels inside the tubes and stay dark at the far corner.
        let mut max_r = 0.0f32;
        let mut orange_px = 0usize;
        for y in 30..140 {
            for x in 40..220 {
                let p = l.pixel(x, y);
                max_r = max_r.max(p[0]);
                if p[0] > 0.5 && p[0] > p[2] + 0.25 {
                    orange_px += 1;
                }
            }
        }
        assert!(max_r > 0.9, "expected bright glowing cathode, max_r={max_r}");
        assert!(orange_px > 200, "expected warm orange glow area, got {orange_px} px");
        let corner = l.pixel(2, 2);
        assert!(corner[0] < 0.15, "corner should stay dark: {corner:?}");
    }

    #[test]
    fn flip_dot_flips_on_and_off_deterministically() {
        let mut data = vec![0.0f32; 200 * 100];
        for y in 0..100 {
            for x in 0..100 {
                data[y * 200 + x] = 1.0;
            }
        }
        let f = Field::from_data(200, 100, doodla_core::Rect::new(0.0, 0.0, 200.0, 100.0), data);
        let mut a = Layer::filled(200, 100, 1.0, Color::BLACK);
        let mut b = Layer::filled(200, 100, 1.0, Color::BLACK);
        for l in [&mut a, &mut b] {
            call(
                "flip_dot",
                l,
                vec![
                    ("source", Value::Field(Arc::new(f.clone()))),
                    ("pitch", Value::Float(16.0)),
                    ("seed", Value::Int(7)),
                ],
            );
        }
        assert_eq!(a.data, b.data, "flip_dot must be deterministic");
        // Left half should have bright yellow-green dots; right half should be dark charcoal.
        let mut left_peak = 0.0f32;
        let mut right_peak = 0.0f32;
        for y in 20..80 {
            for x in 20..80 {
                left_peak = left_peak.max(a.pixel(x, y)[1]);
            }
            for x in 120..180 {
                right_peak = right_peak.max(a.pixel(x, y)[1]);
            }
        }
        assert!(left_peak > 0.7, "left side should show bright flipped discs, peak={left_peak}");
        assert!(right_peak < 0.35, "right side should stay dark charcoal, peak={right_peak}");
    }
}
