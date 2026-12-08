//! The `fluid` family: liquid on a surface. Ink dropped on wet paper, paint poured
//! and tilted, enamel beading into glossy drops, splatters and drips.
//!
//! A [`sim::Sim`] holds a thin layer of liquid with a thickness and carried
//! properties (pigment, viscosity, surface tension, wetting, gloss, solids) on a
//! grid fixed in document units. Liquid is added as drops, flung splatter, pours,
//! brush strokes or filled regions ([`add`]); it flows under gravity and a tilt,
//! levels, pins at its edges, soaks into absorbent paper and evaporates ([`sim`]);
//! and it is drawn wet or dried, with Kubelka-Munk color that deepens with
//! thickness, edge rings, granulation, stain, and glossy relief lit by the relief
//! family ([`render`]).
//!
//! Ops: `fluid` (constructor of a `Fluid` object), its methods `drop`, `splatter`,
//! `pour`, `brush`, `fill`, `run` and `field`, and the `draw_fluid` material.

pub mod add;
pub mod liquid;
mod ops;
pub mod render;
pub mod sim;

pub use liquid::Liquid;
pub use render::{DrawOpts, Drawn, draw};
pub use sim::Sim;

use doodla_core::op::{Reach, Registry};

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in ops::OPS {
        reg.add(op);
        // The sheet and everything done to it live on a grid fixed in document units
        // over the whole document (a region render simulates the same sheet), and
        // read no pixels: local. Drawing depends on whole drops and pools (their
        // dome shape, rings and lighting), so it reads the whole sheet.
        let reach = if matches!(op.name, "draw_fluid" | "fluid_film") { Reach::Fn(whole_sheet) } else { Reach::Local };
        reg.set_reach(op.name, reach);
    }
}

/// Reach of an op whose every pixel can depend on the whole sheet.
fn whole_sheet(_: &doodla_core::op::Params) -> f64 {
    f64::INFINITY
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Target, Value};
    use doodla_core::{Color, Layer, Rect};

    fn env(w: f64) -> Env {
        Env { density: 2.0, inch: 100.0, extent: Rect::new(0.0, 0.0, w, w), canvas: Rect::new(0.0, 0.0, w, w), seed: 3 }
    }

    #[test]
    fn every_op_declares_its_reach() {
        let mut reg = Registry::new();
        register(&mut reg);
        for op in ops::OPS {
            let spec = reg.get(op.name).unwrap();
            assert!(!matches!(reg.reach(spec), Reach::Unknown), "{} has no reach", op.name);
        }
    }

    #[test]
    fn registers_and_draws_a_drop() {
        let mut reg = Registry::new();
        register(&mut reg);
        let f = reg.call("fluid", Target::None, vec![], env(100.0)).unwrap();
        let Value::Object(obj) = f else { panic!("not an object") };
        let args = vec![("center".to_string(), Value::List(vec![Value::Float(50.0), Value::Float(50.0)]))];
        reg.call("fluid.drop", Target::Object(&obj), args, env(100.0)).unwrap();
        reg.call("fluid.run", Target::Object(&obj), vec![("duration".into(), Value::Float(1.0))], env(100.0)).unwrap();
        let mut layer = Layer::filled(200, 200, 2.0, Color::WHITE);
        let out = reg
            .call("draw_fluid", Target::Layer(&mut layer), vec![("fluid".into(), Value::Object(obj))], env(100.0))
            .unwrap();
        assert!(matches!(out, Value::None));
        let c = layer.pixel(100, 100);
        assert!(c[0] < 0.6, "the drop is dark: {c:?}");
        let far = layer.pixel(10, 10);
        assert!(far[0] > 0.99, "paper stays white: {far:?}");
    }
}
