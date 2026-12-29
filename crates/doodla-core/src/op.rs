//! The op registry: self-describing ops, argument binding, and the one dispatcher.
//!
//! An op is a plain function plus a const [`OpSpec`]. Frontends (the Python
//! extension, later a CLI or wasm) turn their arguments into [`Value`]s and call
//! [`Registry::call`], which validates and converts every argument, applies `mask=`
//! and `amount=` for filters, and runs the op.
//!
//! ```
//! use doodla_core::op::*;
//!
//! const BRIGHTEN: OpSpec = OpSpec {
//!     name: "brighten",
//!     family: "example",
//!     kind: OpKind::Filter,
//!     doc: "Adds light to every pixel.",
//!     params: &[ParamSpec::float("by", 0.1).range(-1.0, 1.0).sweep(0.0, 0.5).doc("How much to add.")],
//!     run: brighten,
//! };
//!
//! fn brighten(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
//!     let by = p.f("by") as f32;
//!     let layer = ctx.layer()?;
//!     for px in layer.data.chunks_exact_mut(4) {
//!         let a = px[3];
//!         for c in &mut px[..3] {
//!             *c += by * a;
//!         }
//!     }
//!     Ok(Value::None)
//! }
//!
//! let mut reg = Registry::new();
//! reg.add(BRIGHTEN);
//! ```

use crate::color::{Color, ColorMode};
use crate::error::{Error, Result};
use crate::field::Field;
use crate::layer::{Layer, Rect};
use crate::simd::MulAdd;
use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// What an op does with its target and what it returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    /// Changes a layer in place. Gets `mask=` and `amount=` from the dispatcher.
    Filter,
    /// Makes a [`Field`] on the canvas grid.
    Field,
    /// Renders a material onto a layer in place. Gets `mask=` and `amount=` too.
    Material,
    /// Makes a new value (a layer or an object).
    Constructor,
    /// A method on an [`Object`], named `"<object>.<method>"`.
    Method,
}

impl OpKind {
    /// Lowercase name for docs and frontends.
    pub fn name(self) -> &'static str {
        match self {
            OpKind::Filter => "filter",
            OpKind::Field => "field",
            OpKind::Material => "material",
            OpKind::Constructor => "constructor",
            OpKind::Method => "method",
        }
    }

    /// Whether the op changes a target layer (and so takes `mask=` and `amount=`).
    pub fn edits_layer(self) -> bool {
        matches!(self, OpKind::Filter | OpKind::Material)
    }
}

/// The type of a parameter, which decides how arguments are checked and converted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamKind {
    /// A number.
    Float,
    /// A whole number.
    Int,
    /// True or false.
    Bool,
    /// One of a fixed set of names.
    Enum(&'static [&'static str]),
    /// A color: name, hex string, gray number, or 1 to 4 numbers (0..255).
    Color,
    /// A length in document units; also accepts strings with units (`"2mm"`, `"0.1in"`,
    /// `"12pt"`, `"3px"`). Read in pixels with [`Params::len`].
    Length,
    /// An angle in radians; also accepts `"45deg"` and `"0.25turn"`.
    Angle,
    /// A random seed; defaults to the program seed.
    Seed,
    /// A number or a [`Field`] giving a value per point.
    Scalar,
    /// A [`Field`].
    Field,
    /// A [`Layer`].
    Layer,
    /// A list of `(x, y)` points in document units.
    Points,
    /// One `(x, y)` position; each coordinate is a length (number or string with units).
    /// Read in pixels with [`Params::point`].
    Point,
    /// A rectangle `(x, y, width, height)` of lengths, or `(width, height)` at the origin.
    /// Read in pixels with [`Params::rect`].
    Rect,
    /// A float array (numpy in Python).
    Array,
    /// Free text.
    Str,
    /// An opaque engine object.
    Object,
    /// Anything; the op checks it.
    Any,
}

impl ParamKind {
    /// Lowercase name for docs and frontends.
    pub fn name(&self) -> &'static str {
        match self {
            ParamKind::Float => "float",
            ParamKind::Int => "int",
            ParamKind::Bool => "bool",
            ParamKind::Enum(_) => "enum",
            ParamKind::Color => "color",
            ParamKind::Length => "length",
            ParamKind::Angle => "angle",
            ParamKind::Seed => "seed",
            ParamKind::Scalar => "scalar",
            ParamKind::Field => "field",
            ParamKind::Layer => "layer",
            ParamKind::Points => "points",
            ParamKind::Point => "point",
            ParamKind::Rect => "rect",
            ParamKind::Array => "array",
            ParamKind::Str => "str",
            ParamKind::Object => "object",
            ParamKind::Any => "any",
        }
    }
}

/// A parameter's default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DefaultValue {
    /// The caller must pass it.
    Required,
    /// Optional with no value (for seeds: use the program seed).
    None,
    /// A boolean.
    Bool(bool),
    /// A whole number.
    Int(i64),
    /// A number (lengths in document units, angles in radians).
    Float(f64),
    /// Text (enum choices and colors too).
    Str(&'static str),
}

/// What a parameter means geometrically, so a canvas can carry its current transform
/// (`translate`, `rotate`, `scale`, `push`/`pop`) into ops called on it.
///
/// An op with at least one placement parameter ([`Geo::Points`], [`Geo::X`] and
/// [`Geo::Y`]) is drawn through the canvas transform: its points and positions are
/// mapped by the matrix, its orientation angles ([`Geo::Angle`]) turn with it, and
/// every `Length` parameter not marked [`Geo::Fixed`] is multiplied by the
/// transform's scale. Ops without placement parameters (full-layer filters) ignore
/// the transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geo {
    /// No geometric meaning (the default).
    None,
    /// Points, polylines, paths or shapes in document units: anything holding `(x, y)`
    /// coordinates. Layers and Fields in this parameter are not transformed.
    Points,
    /// The x of a position; paired with the parameter marked [`Geo::Y`].
    X,
    /// The y of a position; paired with the parameter marked [`Geo::X`].
    Y,
    /// A whole `(x, y)` position ([`ParamKind::Point`]).
    Point,
    /// A rectangle `(x, y, width, height)` ([`ParamKind::Rect`]): its corner moves with
    /// the transform and its size scales.
    Rect,
    /// An orientation angle on the page, turned by the transform's rotation.
    Angle,
    /// A length that keeps its size under the transform's scale.
    Fixed,
}

/// One parameter of an op. Build with the `const` constructors and chain the
/// modifiers: `ParamSpec::length("radius", 4.0).range(0.0, 500.0).doc("...")`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamSpec {
    /// Name in `snake_case`; `camelCase` spellings are accepted too.
    pub name: &'static str,
    /// Type.
    pub kind: ParamKind,
    /// Default.
    pub default: DefaultValue,
    /// Hard limits; values outside are an error.
    pub range: Option<(f64, f64)>,
    /// The useful range, stepped across by sweep sheets.
    pub sweep: Option<(f64, f64)>,
    /// One sentence, model-facing.
    pub doc: &'static str,
    /// For `Length`, `Angle` and `Float`: a [`Field`] is accepted too, giving a value
    /// per point. Read with [`Params::scalar`] or [`Params::len_scalar`].
    pub varying: bool,
    /// Geometric meaning, for drawing through a canvas transform (see [`Geo`]).
    pub geo: Geo,
}

impl ParamSpec {
    /// A parameter of any kind.
    pub const fn new(name: &'static str, kind: ParamKind, default: DefaultValue) -> Self {
        Self { name, kind, default, range: None, sweep: None, doc: "", varying: false, geo: Geo::None }
    }
    /// A number.
    pub const fn float(name: &'static str, default: f64) -> Self {
        Self::new(name, ParamKind::Float, DefaultValue::Float(default))
    }
    /// A whole number.
    pub const fn int(name: &'static str, default: i64) -> Self {
        Self::new(name, ParamKind::Int, DefaultValue::Int(default))
    }
    /// A boolean.
    pub const fn bool(name: &'static str, default: bool) -> Self {
        Self::new(name, ParamKind::Bool, DefaultValue::Bool(default))
    }
    /// One of `choices`.
    pub const fn choice(name: &'static str, choices: &'static [&'static str], default: &'static str) -> Self {
        Self::new(name, ParamKind::Enum(choices), DefaultValue::Str(default))
    }
    /// A color, default given as a name or hex string.
    pub const fn color(name: &'static str, default: &'static str) -> Self {
        Self::new(name, ParamKind::Color, DefaultValue::Str(default))
    }
    /// A length in document units.
    pub const fn length(name: &'static str, default: f64) -> Self {
        Self::new(name, ParamKind::Length, DefaultValue::Float(default))
    }
    /// An angle in radians.
    pub const fn angle(name: &'static str, default: f64) -> Self {
        Self::new(name, ParamKind::Angle, DefaultValue::Float(default))
    }
    /// A seed defaulting to the program seed.
    pub const fn seed(name: &'static str) -> Self {
        Self::new(name, ParamKind::Seed, DefaultValue::None)
    }
    /// A number or a field.
    pub const fn scalar(name: &'static str, default: f64) -> Self {
        Self::new(name, ParamKind::Scalar, DefaultValue::Float(default)).varying()
    }
    /// An optional field.
    pub const fn field(name: &'static str) -> Self {
        Self::new(name, ParamKind::Field, DefaultValue::None)
    }
    /// An optional layer.
    pub const fn layer(name: &'static str) -> Self {
        Self::new(name, ParamKind::Layer, DefaultValue::None)
    }
    /// An optional `(x, y)` position that follows the canvas transform.
    pub const fn point(name: &'static str) -> Self {
        Self::new(name, ParamKind::Point, DefaultValue::None).geo(Geo::Point)
    }
    /// An optional `(x, y, width, height)` rectangle that follows the canvas transform.
    pub const fn rect(name: &'static str) -> Self {
        Self::new(name, ParamKind::Rect, DefaultValue::None).geo(Geo::Rect)
    }
    /// Free text.
    pub const fn str(name: &'static str, default: &'static str) -> Self {
        Self::new(name, ParamKind::Str, DefaultValue::Str(default))
    }
    /// Makes the parameter required.
    pub const fn required(self) -> Self {
        Self { default: DefaultValue::Required, ..self }
    }
    /// Makes the parameter optional with no default value.
    pub const fn optional(self) -> Self {
        Self { default: DefaultValue::None, ..self }
    }
    /// Sets hard limits.
    pub const fn range(self, lo: f64, hi: f64) -> Self {
        Self { range: Some((lo, hi)), ..self }
    }
    /// Sets the useful range for sweep sheets.
    pub const fn sweep(self, lo: f64, hi: f64) -> Self {
        Self { sweep: Some((lo, hi)), ..self }
    }
    /// Sets the doc sentence.
    pub const fn doc(self, doc: &'static str) -> Self {
        Self { doc, ..self }
    }
    /// Accepts a [`Field`] as well as a number.
    pub const fn varying(self) -> Self {
        Self { varying: true, ..self }
    }
    /// Sets the geometric meaning (see [`Geo`]).
    pub const fn geo(self, geo: Geo) -> Self {
        Self { geo, ..self }
    }
    /// Points, paths or shapes that follow the canvas transform ([`Geo::Points`]).
    pub const fn placed(self) -> Self {
        self.geo(Geo::Points)
    }
}

/// An op's full description and its function.
#[derive(Clone, Copy, Debug)]
pub struct OpSpec {
    /// Name in `snake_case`, e.g. `"blur"` or `"brush.stroke"`.
    pub name: &'static str,
    /// Family (crate) it belongs to, e.g. `"filters"`.
    pub family: &'static str,
    /// What it does with its target.
    pub kind: OpKind,
    /// One or two sentences, model-facing.
    pub doc: &'static str,
    /// Parameters, in signature order.
    pub params: &'static [ParamSpec],
    /// The implementation.
    pub run: fn(&mut OpCtx, &Params) -> Result<Value>,
}

impl OpSpec {
    /// The parameter called `name`, if any.
    pub fn param(&self, name: &str) -> Option<&ParamSpec> {
        self.params.iter().find(|p| p.name == name)
    }
}

/// How far from a pixel an op reads to produce it, in pixels. Region renders use it to
/// size the margin they draw around the requested rectangle, so a region matches the
/// same area of a full render. Declare it with [`Registry::set_reach`] next to
/// [`Registry::add`].
#[derive(Clone, Copy, Debug)]
pub enum Reach {
    /// Not declared. A region render of a program that calls the op renders the whole
    /// document and crops it, which is always correct but slower.
    Unknown,
    /// Each output pixel depends only on inputs at the same document point: color and
    /// tone changes, and materials or fields computed from document coordinates.
    Local,
    /// The sum of `factor * value` over the listed length parameters (in pixels, using
    /// the largest value when a parameter is a Field), plus a fixed number of pixels.
    Lengths(&'static [(&'static str, f64)], f64),
    /// Computed from the bound arguments, in pixels. Return `f64::INFINITY` when the
    /// result depends on the whole layer (for example `edges="wrap"`).
    Fn(fn(&Params) -> f64),
}

impl Reach {
    /// The reach in pixels for these arguments; infinite when unknown.
    pub fn pixels(&self, p: &Params) -> f64 {
        let r = match self {
            Reach::Unknown => f64::INFINITY,
            Reach::Local => 0.0,
            Reach::Lengths(list, px) => {
                let mut sum = *px;
                for (name, k) in list.iter() {
                    let v = match p.get(name) {
                        Value::None => p.value(name).as_f64().map_or(0.0, |x| (x * p.density).abs()),
                        Value::Field(_) => {
                            let (lo, hi) = p.len_scalar(name).bounds();
                            lo.abs().max(hi.abs())
                        }
                        _ => p.len(name).abs(),
                    };
                    sum += k.abs() * v;
                }
                sum
            }
            Reach::Fn(f) => f(p),
        };
        if r.is_nan() { f64::INFINITY } else { r.max(0.0) }
    }
}

/// A float array with a shape (numpy arrays in Python).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Array {
    /// Dimensions, outermost first.
    pub shape: Vec<usize>,
    /// Values, row-major.
    pub data: Vec<f32>,
}

/// An opaque engine state (a brush, a simulation) shared between calls.
#[derive(Clone)]
pub struct Object {
    /// The object's type, which prefixes its method ops (`"brush"` for `"brush.stroke"`).
    pub type_name: &'static str,
    /// The state; methods downcast it.
    pub state: Arc<Mutex<Box<dyn Any + Send>>>,
}

impl Object {
    /// Wraps a state value.
    pub fn new<T: Any + Send>(type_name: &'static str, state: T) -> Self {
        Self { type_name, state: Arc::new(Mutex::new(Box::new(state))) }
    }

    /// Runs `f` with the state downcast to `T`.
    pub fn with<T: Any + Send, R>(&self, f: impl FnOnce(&mut T) -> R) -> Result<R> {
        let mut g = self.state.lock().map_err(|_| Error::runtime("object state is poisoned"))?;
        let t = g.downcast_mut::<T>().ok_or_else(|| Error::type_(format!("object is not a {}", self.type_name)))?;
        Ok(f(t))
    }
}

impl std::fmt::Debug for Object {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Object({})", self.type_name)
    }
}

/// Any argument or result.
#[derive(Clone, Debug, Default)]
pub enum Value {
    /// No value.
    #[default]
    None,
    /// Boolean.
    Bool(bool),
    /// Whole number.
    Int(i64),
    /// Number.
    Float(f64),
    /// Text.
    Str(String),
    /// Color.
    Color(Color),
    /// Float array.
    Array(Array),
    /// Field.
    Field(Arc<Field>),
    /// Layer.
    Layer(Arc<Layer>),
    /// Points in document units.
    Points(Vec<[f64; 2]>),
    /// List.
    List(Vec<Value>),
    /// String-keyed map, in order.
    Dict(Vec<(String, Value)>),
    /// Engine object.
    Object(Object),
}

impl Value {
    /// A short description of the value's type for error messages.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::None => "None",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::Color(_) => "color",
            Value::Array(_) => "array",
            Value::Field(_) => "Field",
            Value::Layer(_) => "Layer",
            Value::Points(_) => "points",
            Value::List(_) => "list",
            Value::Dict(_) => "dict",
            Value::Object(_) => "object",
        }
    }

    /// The value as a number, if it is one.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(v) => Some(*v),
            Value::Int(v) => Some(*v as f64),
            _ => None,
        }
    }
}

/// A number, or a field giving a number per document point.
#[derive(Clone, Debug)]
pub enum Scalar {
    /// The same everywhere.
    Const(f64),
    /// `field.sample(x, y) * scale`.
    Field {
        /// The field.
        field: Arc<Field>,
        /// Multiplier (for lengths, the density).
        scale: f64,
    },
}

impl Scalar {
    /// The value at a document position.
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f64 {
        match self {
            Scalar::Const(v) => *v,
            Scalar::Field { field, scale } => field.sample(x, y) as f64 * scale,
        }
    }

    /// The value when it is constant.
    pub fn constant(&self) -> Option<f64> {
        match self {
            Scalar::Const(v) => Some(*v),
            Scalar::Field { .. } => None,
        }
    }

    /// Smallest and largest value anywhere.
    pub fn bounds(&self) -> (f64, f64) {
        match self {
            Scalar::Const(v) => (*v, *v),
            Scalar::Field { field, scale } => {
                let (lo, hi) = field.min_max();
                let (a, b) = (lo as f64 * scale, hi as f64 * scale);
                (a.min(b), a.max(b))
            }
        }
    }

    /// The values sampled at every pixel center of `layer`.
    pub fn on_grid_of(&self, layer: &Layer) -> Vec<f32> {
        match self {
            Scalar::Const(v) => vec![*v as f32; layer.width * layer.height],
            Scalar::Field { field, scale } => {
                let mut g = field.on_grid_of(layer).data;
                g.iter_mut().for_each(|v| *v = (*v as f64 * scale) as f32);
                g
            }
        }
    }
}

/// Bound, validated arguments for one call, read by name.
///
/// Accessors panic if the op asks for a parameter it did not declare, or with the
/// wrong accessor for its kind: that is a bug in the op, caught by its first test.
#[derive(Clone, Debug)]
pub struct Params {
    op: &'static str,
    params: &'static [ParamSpec],
    values: Vec<Value>,
    density: f64,
    seed: u64,
    inch: f64,
}

impl Params {
    #[inline]
    fn idx(&self, name: &str) -> usize {
        self.params
            .iter()
            .position(|p| p.name == name)
            .unwrap_or_else(|| panic!("op '{}' read undeclared parameter '{name}'", self.op))
    }

    /// The raw bound value.
    pub fn get(&self, name: &str) -> &Value {
        &self.values[self.idx(name)]
    }

    /// The bound value, or the declared default when the caller passed an explicit
    /// `None` (ops that give `None` a meaning, like "no fill", check
    /// [`Params::is_set`] first). Typed accessors read through this, so `None` for a
    /// parameter with a default never reaches them.
    fn value(&self, name: &str) -> std::borrow::Cow<'_, Value> {
        let i = self.idx(name);
        match &self.values[i] {
            Value::None => match default_value(&self.params[i]) {
                Ok(v) => std::borrow::Cow::Owned(v),
                Err(_) => std::borrow::Cow::Borrowed(&self.values[i]),
            },
            v => std::borrow::Cow::Borrowed(v),
        }
    }

    /// Whether the parameter has a value (optional parameters may be `None`).
    pub fn is_set(&self, name: &str) -> bool {
        !matches!(self.get(name), Value::None)
    }

    /// A number (`Float`, `Int`, `Scalar` given as a number, `Length` in document units).
    pub fn f(&self, name: &str) -> f64 {
        self.value(name).as_f64().unwrap_or_else(|| panic!("{}: '{name}' is not a number", self.op))
    }

    /// A whole number.
    pub fn i(&self, name: &str) -> i64 {
        match self.value(name).as_ref() {
            Value::Int(v) => *v,
            Value::Float(v) => *v as i64,
            v => panic!("{}: '{name}' is {}, not an int", self.op, v.type_name()),
        }
    }

    /// A boolean.
    pub fn b(&self, name: &str) -> bool {
        match self.value(name).as_ref() {
            Value::Bool(v) => *v,
            v => panic!("{}: '{name}' is {}, not a bool", self.op, v.type_name()),
        }
    }

    /// Text or an enum choice.
    pub fn s(&self, name: &str) -> &str {
        let i = self.idx(name);
        match (&self.values[i], self.params[i].default) {
            (Value::Str(v), _) => v,
            (Value::None, DefaultValue::Str(d)) => d,
            (v, _) => panic!("{}: '{name}' is {}, not a str", self.op, v.type_name()),
        }
    }

    /// A color.
    pub fn color(&self, name: &str) -> Color {
        match self.value(name).as_ref() {
            Value::Color(c) => *c,
            v => panic!("{}: '{name}' is {}, not a color", self.op, v.type_name()),
        }
    }

    /// A length in **pixels** (document units times density).
    pub fn len(&self, name: &str) -> f64 {
        self.f(name) * self.density
    }

    /// An angle in radians.
    pub fn angle(&self, name: &str) -> f64 {
        self.f(name)
    }

    /// A seed: the argument, or the program seed when none was given.
    pub fn seed(&self, name: &str) -> u64 {
        match self.get(name) {
            Value::Int(v) => *v as u64,
            _ => self.seed,
        }
    }

    /// A number, or `default` when the parameter is unset (`None`).
    pub fn f_or(&self, name: &str, default: f64) -> f64 {
        match self.get(name) {
            Value::None => default,
            v => v.as_f64().unwrap_or(default),
        }
    }

    /// A [`ParamKind::Point`] in **pixels** (document units times density), or `None`
    /// when it was not given.
    pub fn point(&self, name: &str) -> Option<[f64; 2]> {
        self.point_doc(name).map(|[x, y]| [x * self.density, y * self.density])
    }

    /// A [`ParamKind::Point`] in document units, or `None` when it was not given.
    pub fn point_doc(&self, name: &str) -> Option<[f64; 2]> {
        match self.get(name) {
            Value::List(v) if v.len() == 2 => Some([v[0].as_f64()?, v[1].as_f64()?]),
            _ => None,
        }
    }

    /// A [`ParamKind::Rect`] `[x, y, width, height]` in **pixels**, or `None`.
    pub fn rect(&self, name: &str) -> Option<[f64; 4]> {
        self.rect_doc(name).map(|r| r.map(|v| v * self.density))
    }

    /// A [`ParamKind::Rect`] `[x, y, width, height]` in document units, or `None`.
    pub fn rect_doc(&self, name: &str) -> Option<[f64; 4]> {
        match self.get(name) {
            Value::List(v) if v.len() == 4 => Some([v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?, v[3].as_f64()?]),
            _ => None,
        }
    }

    /// A number or a field, in the parameter's own units.
    pub fn scalar(&self, name: &str) -> Scalar {
        match self.value(name).as_ref() {
            Value::Field(f) => Scalar::Field { field: f.clone(), scale: 1.0 },
            v => Scalar::Const(v.as_f64().unwrap_or_else(|| panic!("{}: '{name}' is not a scalar", self.op))),
        }
    }

    /// A length that may vary per point, in **pixels**.
    pub fn len_scalar(&self, name: &str) -> Scalar {
        match self.scalar(name) {
            Scalar::Const(v) => Scalar::Const(v * self.density),
            Scalar::Field { field, scale } => Scalar::Field { field, scale: scale * self.density },
        }
    }

    /// An optional field.
    pub fn field(&self, name: &str) -> Option<&Arc<Field>> {
        match self.get(name) {
            Value::Field(f) => Some(f),
            _ => None,
        }
    }

    /// An optional layer.
    pub fn layer(&self, name: &str) -> Option<&Arc<Layer>> {
        match self.get(name) {
            Value::Layer(l) => Some(l),
            _ => None,
        }
    }

    /// Pixels per document unit for this call.
    pub fn density(&self) -> f64 {
        self.density
    }

    /// Document units per inch for this call (for reach of lengths that default to a physical size).
    pub fn inch(&self) -> f64 {
        self.inch
    }
}

/// A pool of reusable `f32` buffers for ops that need temporaries.
#[derive(Default)]
pub struct Scratch {
    pool: Mutex<Vec<Vec<f32>>>,
}

impl Scratch {
    /// A zeroed buffer of `len` values.
    pub fn take(&self, len: usize) -> Vec<f32> {
        let mut v = self.pool.lock().ok().and_then(|mut p| p.pop()).unwrap_or_default();
        v.clear();
        v.resize(len, 0.0);
        v
    }

    /// Returns a buffer for reuse.
    pub fn give(&self, v: Vec<f32>) {
        if let Ok(mut p) = self.pool.lock() {
            p.push(v);
        }
    }
}

/// Default pixel/cell cap for derived raster allocations (64 megapixels).
pub const MAX_PIXELS: usize = 64 * 1024 * 1024;

/// Default single-allocation byte cap (1 GiB).
pub const MAX_BYTES: usize = 1024 * 1024 * 1024;

/// Checks that a derived count does not exceed `limit`, returning a clear error naming
/// the op and what was counted.
#[inline]
pub fn check_count(op: &str, what: &str, count: usize, limit: usize) -> Result<usize> {
    if count > limit {
        return Err(Error::value(format!("{op}: {what} ({count}) exceeds the limit of {limit}")));
    }
    Ok(count)
}

/// Checks that a derived floating-point count (such as `(width / pitch).ceil()`) is
/// finite, non-negative, and within `limit` before converting to `usize`.
#[inline]
pub fn check_count_f64(op: &str, what: &str, count: f64, limit: usize) -> Result<usize> {
    if !count.is_finite() || count < 0.0 {
        return Err(Error::value(format!("{op}: {what} must be a non-negative finite number, got {count}")));
    }
    if count > limit as f64 {
        return Err(Error::value(format!("{op}: {what} ({count:.0}) exceeds the limit of {limit}")));
    }
    Ok(count as usize)
}

/// Checks that a derived `w x h` grid does not overflow or exceed `max_cells`.
#[inline]
pub fn check_grid(op: &str, what: &str, w: usize, h: usize, max_cells: usize) -> Result<usize> {
    match w.checked_mul(h) {
        Some(total) if total <= max_cells => Ok(total),
        _ => Err(Error::value(format!("{op}: {what} ({w} x {h}) exceeds the limit of {max_cells}"))),
    }
}

/// Checks that `count` items of `elem_bytes` bytes each do not overflow or exceed `max_bytes`.
#[inline]
pub fn check_alloc(op: &str, what: &str, count: usize, elem_bytes: usize, max_bytes: usize) -> Result<usize> {
    match count.checked_mul(elem_bytes) {
        Some(bytes) if bytes <= max_bytes => Ok(bytes),
        _ => Err(Error::value(format!("{op}: {what} allocation exceeds the limit of {max_bytes} bytes"))),
    }
}

/// The surroundings of a call: units, canvas and seed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Env {
    /// Pixels per document unit.
    pub density: f64,
    /// Document units per inch.
    pub inch: f64,
    /// The active target or region rectangle in document units.
    pub extent: Rect,
    /// The full document rectangle in document units. Defaults to [`Env::extent`] when empty.
    pub canvas: Rect,
    /// The program seed.
    pub seed: u64,
}

impl Default for Env {
    fn default() -> Self {
        Self {
            density: 1.0,
            inch: 96.0,
            extent: Rect::new(0.0, 0.0, 0.0, 0.0),
            canvas: Rect::new(0.0, 0.0, 0.0, 0.0),
            seed: 0,
        }
    }
}

/// What an op runs on.
pub enum Target<'a> {
    /// Nothing (fields and constructors).
    None,
    /// A layer changed in place (filters and materials).
    Layer(&'a mut Layer),
    /// An object (methods).
    Object(&'a Object),
}

/// What an op's function sees besides its parameters.
pub struct OpCtx<'a> {
    /// Name of the running op (for error messages and guard helpers).
    pub op: &'static str,
    /// The target layer, for filters and materials.
    pub target: Option<&'a mut Layer>,
    /// The object, for methods.
    pub object: Option<&'a Object>,
    /// Pixels per document unit.
    pub density: f64,
    /// Document units per inch.
    pub inch: f64,
    /// The target layer (or region) rectangle in document units.
    pub extent: Rect,
    /// The full document rectangle in document units (same as `extent` outside region renders).
    pub canvas: Rect,
    /// The program seed.
    pub seed: u64,
    /// Reusable buffers.
    pub scratch: &'a Scratch,
}

impl OpCtx<'_> {
    /// The target layer, or an error if the op was called without one.
    pub fn layer(&mut self) -> Result<&mut Layer> {
        self.target.as_deref_mut().ok_or_else(|| Error::type_("this op needs a layer to work on"))
    }

    /// The object, or an error if the op was called without one.
    pub fn object(&self) -> Result<&Object> {
        self.object.ok_or_else(|| Error::type_("this op needs an object to work on"))
    }

    /// The target pixel grid size.
    pub fn grid(&self) -> (usize, usize) {
        (
            (self.extent.w * self.density).round().max(1.0) as usize,
            (self.extent.h * self.density).round().max(1.0) as usize,
        )
    }

    /// A zero field on the target pixel grid.
    pub fn new_field(&self) -> Field {
        let (w, h) = self.grid();
        Field::new(w, h, self.extent)
    }

    /// Checks that a derived count is within `limit`, naming the running op on error.
    #[inline]
    pub fn check_count(&self, what: &str, count: usize, limit: usize) -> Result<usize> {
        check_count(self.op, what, count, limit)
    }

    /// Checks that a derived floating-point count is finite, non-negative, and within `limit`.
    #[inline]
    pub fn check_count_f64(&self, what: &str, count: f64, limit: usize) -> Result<usize> {
        check_count_f64(self.op, what, count, limit)
    }

    /// Checks that a derived `w x h` grid does not overflow or exceed `max_cells`.
    #[inline]
    pub fn check_grid(&self, what: &str, w: usize, h: usize, max_cells: usize) -> Result<usize> {
        check_grid(self.op, what, w, h, max_cells)
    }

    /// Checks that `count` items of `elem_bytes` bytes each do not overflow or exceed `max_bytes`.
    #[inline]
    pub fn check_alloc(&self, what: &str, count: usize, elem_bytes: usize, max_bytes: usize) -> Result<usize> {
        check_alloc(self.op, what, count, elem_bytes, max_bytes)
    }
}

/// Every op, by name.
#[derive(Default)]
pub struct Registry {
    ops: Vec<OpSpec>,
    index: HashMap<&'static str, usize>,
    reach: HashMap<&'static str, Reach>,
}

impl Registry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an op. Panics on a duplicate name or a malformed spec, so mistakes fail
    /// the first test that builds the registry (and the extension's import).
    pub fn add(&mut self, spec: OpSpec) {
        if let Some(&i) = self.index.get(spec.name) {
            let first = self.ops[i].family;
            panic!(
                "op '{}' is registered twice: by family '{first}' and by family '{}'; op names must be unique",
                spec.name, spec.family
            );
        }
        for p in spec.params {
            assert!(
                p.name != "mask" && p.name != "amount" || !spec.kind.edits_layer(),
                "op '{}': 'mask' and 'amount' are added by the dispatcher",
                spec.name
            );
            if let (ParamKind::Enum(choices), DefaultValue::Str(d)) = (p.kind, p.default) {
                assert!(choices.contains(&d), "op '{}': default '{d}' is not a choice of '{}'", spec.name, p.name);
            }
        }
        self.index.insert(spec.name, self.ops.len());
        self.ops.push(spec);
    }

    /// Declares how far op `name` reads around each pixel (see [`Reach`]). Ops without
    /// a declaration are [`Reach::Unknown`]. Panics if the op is not registered or a
    /// listed parameter is not a length.
    pub fn set_reach(&mut self, name: &str, reach: Reach) {
        let Some(&i) = self.index.get(name) else { panic!("set_reach: there is no op named '{name}'") };
        let spec = self.ops[i];
        if let Reach::Lengths(list, _) = reach {
            for (p, _) in list.iter() {
                let ok = spec.param(p).is_some_and(|ps| ps.kind == ParamKind::Length);
                assert!(ok, "set_reach: op '{}' has no length parameter '{p}'", spec.name);
            }
        }
        self.reach.insert(spec.name, reach);
    }

    /// The declared reach of an op.
    pub fn reach(&self, spec: &OpSpec) -> Reach {
        self.reach.get(spec.name).copied().unwrap_or(Reach::Unknown)
    }

    /// Every op in registration order.
    pub fn ops(&self) -> &[OpSpec] {
        &self.ops
    }

    /// Looks up an op by `snake_case` or `camelCase` name.
    pub fn get(&self, name: &str) -> Result<&OpSpec> {
        let key = snake_case_cow(name);
        self.index.get(key.as_ref()).map(|&i| &self.ops[i]).ok_or_else(|| {
            let hint = did_you_mean(&key, self.ops.iter().map(|o| o.name));
            Error::lookup(format!("there is no op named '{name}'.{hint}"))
        })
    }

    /// Validates `args` against the op's spec, runs it on `target`, and applies
    /// `mask=` and `amount=` for filters and materials.
    pub fn call(&self, name: &str, target: Target<'_>, args: Vec<(String, Value)>, env: Env) -> Result<Value> {
        let spec = self.get(name)?;
        self.call_spec(spec, target, args, env)
    }

    /// Like [`Registry::call`], skipping the name lookup when the caller already holds the [`OpSpec`].
    pub fn call_spec(&self, spec: &OpSpec, target: Target<'_>, args: Vec<(String, Value)>, env: Env) -> Result<Value> {
        self.call_tracked(spec, target, args, env, None)
    }

    /// Like [`Registry::call_spec`], also adding the call's reach (see [`Reach`]), in
    /// document units, to `reach` once the arguments are bound.
    pub fn call_tracked(
        &self,
        spec: &OpSpec,
        target: Target<'_>,
        args: Vec<(String, Value)>,
        env: Env,
        reach: Option<&mut f64>,
    ) -> Result<Value> {
        let mut env = env;
        if let Target::Layer(l) = &target {
            env.density = l.density;
            env.extent = l.extent();
        }
        if env.canvas.w <= 0.0 || env.canvas.h <= 0.0 {
            env.canvas = env.extent;
        }
        validate_env(spec, &env)?;
        let mut args = args;
        let (mask, amount) = if spec.kind.edits_layer() { take_mix_args(spec, &mut args)? } else { (None, None) };
        let params = bind(spec, args, &env)?;
        if let Some(r) = reach {
            *r += self.reach(spec).pixels(&params) / env.density;
        }
        let scratch = Scratch::default();
        let mut ctx = OpCtx {
            op: spec.name,
            target: None,
            object: None,
            density: env.density,
            inch: env.inch,
            extent: env.extent,
            canvas: env.canvas,
            seed: env.seed,
            scratch: &scratch,
        };
        match target {
            Target::Layer(layer) => {
                if !spec.kind.edits_layer() {
                    ctx.target = Some(layer);
                    return (spec.run)(&mut ctx, &params);
                }
                let original = (mask.is_some() || amount.is_some()).then(|| clone_layer_parallel(layer));
                let preserves_dirty = matches!(spec.name, "text" | "drop_shadow" | "outer_glow" | "neon")
                    && mask.is_none()
                    && amount.is_none();
                if !preserves_dirty {
                    layer.mark_all_dirty();
                }
                ctx.target = Some(&mut *layer);
                let out = (spec.run)(&mut ctx, &params)?;
                if let Some(orig) = original {
                    let orig =
                        if orig.width != layer.width || orig.height != layer.height || orig.origin != layer.origin {
                            on_grid_of(&orig, layer)
                        } else {
                            orig
                        };
                    apply_mix(layer, &orig, mask.as_ref(), amount.as_ref());
                    layer.mark_all_dirty();
                }
                Ok(out)
            }
            Target::Object(o) => {
                ctx.object = Some(o);
                (spec.run)(&mut ctx, &params)
            }
            Target::None => {
                if spec.kind.edits_layer() {
                    return Err(Error::type_(format!(
                        "{}() is a {} and must be called on a layer",
                        spec.name,
                        spec.kind.name()
                    )));
                }
                (spec.run)(&mut ctx, &params)
            }
        }
    }
}

fn validate_env(spec: &OpSpec, env: &Env) -> Result<()> {
    if !env.density.is_finite() || env.density <= 0.0 {
        return Err(Error::value(format!(
            "{}: _density must be a positive finite number, got {}",
            spec.name, env.density
        )));
    }
    if !env.inch.is_finite() || env.inch <= 0.0 {
        return Err(Error::value(format!("{}: _inch must be a positive finite number, got {}", spec.name, env.inch)));
    }
    if !rect_finite(env.extent) {
        return Err(Error::value(format!("{}: canvas extent must contain only finite numbers", spec.name)));
    }
    if !rect_finite(env.canvas) {
        return Err(Error::value(format!("{}: _canvas must contain only finite numbers", spec.name)));
    }
    if matches!(spec.kind, OpKind::Field) && env.extent.w > 0.0 && env.extent.h > 0.0 {
        let gw = (env.extent.w * env.density).round().max(1.0);
        let gh = (env.extent.h * env.density).round().max(1.0);
        let w = check_count_f64(spec.name, "grid width", gw, MAX_PIXELS)?;
        let h = check_count_f64(spec.name, "grid height", gh, MAX_PIXELS)?;
        check_grid(spec.name, "grid", w, h, MAX_PIXELS)?;
    }
    Ok(())
}

#[inline]
fn rect_finite(r: Rect) -> bool {
    r.x.is_finite() && r.y.is_finite() && r.w.is_finite() && r.h.is_finite()
}

/// Parallel copy of a layer's pixels (avoids single-threaded page faults on large layers).
fn clone_layer_parallel(layer: &Layer) -> Layer {
    let mut data = vec![0.0f32; layer.data.len()];
    let row_len = layer.width * 4;
    if row_len > 0 && layer.height > 0 {
        crate::par::rows_zip_mut(&mut data, row_len, &layer.data, row_len, |_, dst, src| {
            dst.copy_from_slice(src);
        });
    }
    let mut out = Layer::from_data(layer.width, layer.height, layer.density, data);
    out.origin = layer.origin;
    out
}

/// `src` placed on `like`'s pixel grid (same density; whole-pixel offset from the
/// origins), transparent where it does not reach. Ops that grow or crop the layer
/// (frames, shadows) mix with the original this way.
fn on_grid_of(src: &Layer, like: &Layer) -> Layer {
    let mut out = like.blank_like();
    let dx = ((src.origin.0 - like.origin.0) * like.density).round() as i64;
    let dy = ((src.origin.1 - like.origin.1) * like.density).round() as i64;
    crate::blend::composite(&mut out, src, &crate::blend::Composite { offset: (dx, dy), ..Default::default() });
    out
}

enum MixMask {
    Field(Arc<Field>),
    Layer(Arc<Layer>),
}

/// Applies `mask=` and/or `amount=` without allocating an intermediate weight buffer
/// or cloning a mask that already matches the layer's grid.
fn apply_mix(layer: &mut Layer, orig: &Layer, mask: Option<&MixMask>, amount: Option<&Scalar>) {
    match (mask, amount) {
        (None, None) => {}
        (None, Some(Scalar::Const(a))) => {
            crate::blend::mix_layer_const(layer, orig, *a as f32);
        }
        (None, Some(Scalar::Field { field, scale })) => {
            crate::blend::mix_layer_mask(layer, orig, field, *scale as f32);
        }
        (Some(MixMask::Field(m)), None) => {
            crate::blend::mix_layer_mask(layer, orig, m, 1.0);
        }
        (Some(MixMask::Field(m)), Some(Scalar::Const(a))) => {
            crate::blend::mix_layer_mask(layer, orig, m, *a as f32);
        }
        (Some(MixMask::Field(m)), Some(Scalar::Field { field, scale })) => {
            let m = m.on_grid_of_cow(layer);
            let a = field.on_grid_of_cow(layer);
            let s = *scale as f32;
            let w = layer.width;
            crate::par::rows_zip_mut(&mut layer.data, w * 4, &orig.data, w * 4, |y, out, orig_row| {
                let mrow = &m.data[y * w..(y + 1) * w];
                let arow = &a.data[y * w..(y + 1) * w];
                for x in 0..w {
                    let t = (arow[x] * s * mrow[x].clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let o = x * 4;
                    for c in 0..4 {
                        out[o + c] = (out[o + c] - orig_row[o + c]).madd(t, orig_row[o + c]);
                    }
                }
            });
        }
        (Some(MixMask::Layer(ml)), amt) => {
            let same_grid = ml.width == layer.width && ml.height == layer.height && ml.extent() == layer.extent();
            if same_grid {
                match amt {
                    None | Some(Scalar::Const(_)) => {
                        let a = match amt {
                            Some(Scalar::Const(v)) => (*v as f32).clamp(0.0, 1.0),
                            _ => 1.0,
                        };
                        let w = layer.width;
                        crate::par::rows_zip_mut(&mut layer.data, w * 4, &orig.data, w * 4, |y, out, orig_row| {
                            let mrow = ml.row(y);
                            for x in 0..w {
                                let o = x * 4;
                                let t = mrow[o + 3].clamp(0.0, 1.0) * a;
                                for c in 0..4 {
                                    out[o + c] = (out[o + c] - orig_row[o + c]).madd(t, orig_row[o + c]);
                                }
                            }
                        });
                    }
                    Some(Scalar::Field { field, scale }) => {
                        let a = field.on_grid_of_cow(layer);
                        let s = *scale as f32;
                        let w = layer.width;
                        crate::par::rows_zip_mut(&mut layer.data, w * 4, &orig.data, w * 4, |y, out, orig_row| {
                            let mrow = ml.row(y);
                            let arow = &a.data[y * w..(y + 1) * w];
                            for x in 0..w {
                                let o = x * 4;
                                let t = (arow[x] * s * mrow[o + 3].clamp(0.0, 1.0)).clamp(0.0, 1.0);
                                for c in 0..4 {
                                    out[o + c] = (out[o + c] - orig_row[o + c]).madd(t, orig_row[o + c]);
                                }
                            }
                        });
                    }
                }
            } else {
                let alpha = Arc::new(layer_coverage_on_grid_of(ml, layer));
                apply_mix(layer, orig, Some(&MixMask::Field(alpha)), amt);
            }
        }
    }
}

/// The alpha of `mask` sampled at `target`'s pixel centers: bilinear inside the mask
/// layer's extent and zero outside it, since a layer covers only its own placement.
fn layer_coverage_on_grid_of(mask: &Layer, target: &Layer) -> Field {
    let alpha = Field::from_alpha(mask);
    let e = mask.extent();
    let mut out = Field::new(target.width, target.height, target.extent());
    let w = target.width;
    if w > 0 && target.height > 0 {
        crate::par::rows_mut(&mut out.data, w, |y, row| {
            for (x, v) in row.iter_mut().enumerate() {
                let (dx, dy) = target.pixel_center(x, y);
                let inside = dx >= e.x && dx < e.x + e.w && dy >= e.y && dy < e.y + e.h;
                *v = if inside { alpha.sample(dx, dy) } else { 0.0 };
            }
        });
    }
    out
}

/// Removes `mask` and `amount` from the arguments and converts them.
fn take_mix_args(spec: &OpSpec, args: &mut Vec<(String, Value)>) -> Result<(Option<MixMask>, Option<Scalar>)> {
    let mut mask = None;
    let mut amount = None;
    let mut i = 0;
    while i < args.len() {
        let key = snake_case_cow(&args[i].0);
        if key == "mask" || key == "amount" {
            let is_mask = key == "mask";
            let (_, v) = args.remove(i);
            if is_mask {
                mask = match v {
                    Value::None => None,
                    Value::Field(f) => {
                        check_field(&f, true).map_err(|m| Error::value(format!("{}: mask: {m}", spec.name)))?;
                        Some(MixMask::Field(f))
                    }
                    Value::Layer(l) => {
                        check_layer(&l).map_err(|m| Error::value(format!("{}: mask: {m}", spec.name)))?;
                        Some(MixMask::Layer(l))
                    }
                    v => {
                        return Err(Error::type_(format!(
                            "{}: mask expects a Field or a Layer, got {}",
                            spec.name,
                            v.type_name()
                        )));
                    }
                };
            } else {
                amount = match v {
                    Value::None => None,
                    Value::Field(f) => {
                        check_field(&f, true).map_err(|m| Error::value(format!("{}: amount: {m}", spec.name)))?;
                        Some(Scalar::Field { field: f, scale: 1.0 })
                    }
                    v => match v.as_f64() {
                        Some(a) if !a.is_finite() => {
                            return Err(Error::value(format!(
                                "{}: amount must be a finite number, got {a}",
                                spec.name
                            )));
                        }
                        Some(a) if (0.0..=1.0).contains(&a) => (a < 1.0).then_some(Scalar::Const(a)),
                        Some(a) => {
                            return Err(Error::value(format!(
                                "{}: amount must be between 0 and 1, got {a}",
                                spec.name
                            )));
                        }
                        None => {
                            return Err(Error::type_(format!(
                                "{}: amount expects a number or a Field, got {}",
                                spec.name,
                                v.type_name()
                            )));
                        }
                    },
                };
            }
        } else {
            i += 1;
        }
    }
    Ok((mask, amount))
}

/// Validates and converts arguments against a spec. Exposed for frontends that want
/// to check arguments without running the op.
pub fn bind(spec: &OpSpec, args: Vec<(String, Value)>, env: &Env) -> Result<Params> {
    let n = spec.params.len();
    let mut out: Vec<Value> = vec![Value::None; n];
    let mut provided = 0u64;
    let mut provided_wide: Vec<bool> = if n > 64 { vec![false; n] } else { Vec::new() };

    for (raw, v) in args {
        let key = snake_case_cow(&raw);
        let Some(i) = spec.params.iter().position(|p| p.name == key.as_ref()) else {
            if let Some(msg) = crate::renamed::message(spec.name, &key) {
                return Err(Error::type_(msg));
            }
            let mut names: Vec<&str> = spec.params.iter().map(|p| p.name).collect();
            if spec.kind.edits_layer() {
                names.extend(["mask", "amount"]);
            }
            let hint = did_you_mean(&key, names.iter().copied());
            return Err(Error::type_(format!(
                "{}() got an unexpected argument '{raw}'.{hint} Its parameters are: {}.",
                spec.name,
                names.join(", ")
            )));
        };
        let already = if n <= 64 { (provided & (1u64 << i)) != 0 } else { provided_wide[i] };
        if already {
            return Err(Error::type_(format!(
                "{}() got multiple values for argument '{}'",
                spec.name, spec.params[i].name
            )));
        }
        if n <= 64 {
            provided |= 1u64 << i;
        } else {
            provided_wide[i] = true;
        }
        out[i] = convert(spec, &spec.params[i], v, env)?;
    }

    for (i, p) in spec.params.iter().enumerate() {
        let is_set = if n <= 64 { (provided & (1u64 << i)) != 0 } else { provided_wide[i] };
        if !is_set {
            if p.default == DefaultValue::Required {
                return Err(Error::type_(format!("{}() is missing the required argument '{}'", spec.name, p.name)));
            }
            out[i] = default_value(p)?;
        }
    }

    Ok(Params { op: spec.name, params: spec.params, values: out, density: env.density, seed: env.seed, inch: env.inch })
}

/// The value a parameter takes when it is not given.
fn default_value(p: &ParamSpec) -> Result<Value> {
    Ok(match p.default {
        DefaultValue::Required | DefaultValue::None => Value::None,
        DefaultValue::Bool(b) => Value::Bool(b),
        DefaultValue::Int(v) => Value::Int(v),
        DefaultValue::Float(f) => Value::Float(f),
        DefaultValue::Str(s) => match p.kind {
            ParamKind::Color => Value::Color(Color::parse(s)?),
            _ => Value::Str(s.to_string()),
        },
    })
}

fn check_value_finite(v: &Value) -> std::result::Result<(), f64> {
    match v {
        Value::Float(x) => {
            if !x.is_finite() {
                return Err(*x);
            }
        }
        Value::Color(c) => {
            for ch in [c.r, c.g, c.b, c.a] {
                if !ch.is_finite() {
                    return Err(ch as f64);
                }
            }
        }
        Value::Points(pts) => {
            for &[x, y] in pts {
                if !x.is_finite() {
                    return Err(x);
                }
                if !y.is_finite() {
                    return Err(y);
                }
            }
        }
        Value::Array(a) => {
            for &x in &a.data {
                if !x.is_finite() {
                    return Err(x as f64);
                }
            }
        }
        Value::List(items) => {
            for it in items {
                check_value_finite(it)?;
            }
        }
        Value::Dict(pairs) => {
            for (_, val) in pairs {
                check_value_finite(val)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn convert(spec: &OpSpec, p: &ParamSpec, v: Value, env: &Env) -> Result<Value> {
    let who = || format!("{}: {}", spec.name, p.name);
    let wrong = |want: &str, v: &Value| Error::type_(format!("{} expects {want}, got {}", who(), v.type_name()));
    if matches!(v, Value::None) {
        return match p.default {
            DefaultValue::Required => Err(Error::type_(format!("{} is required", who()))),
            _ => Ok(Value::None),
        };
    }
    if let Value::Layer(l) = &v {
        check_layer(l).map_err(|m| Error::value(format!("{}: {m}", who())))?;
    }
    if p.varying || p.kind == ParamKind::Scalar {
        if let Value::Field(f) = v {
            return Ok(Value::Field(f));
        }
    }
    let checked = |x: f64| -> Result<f64> {
        if !x.is_finite() {
            return Err(Error::value(format!("{} must be a finite number, got {x}", who())));
        }
        if let Some((lo, hi)) = p.range {
            if x < lo || x > hi {
                return Err(Error::value(format!("{} must be between {lo} and {hi}, got {x}", who())));
            }
        }
        Ok(x)
    };
    Ok(match p.kind {
        ParamKind::Float | ParamKind::Scalar => {
            Value::Float(checked(v.as_f64().ok_or_else(|| wrong("a number", &v))?)?)
        }
        ParamKind::Int => match v {
            Value::Int(i) => {
                checked(i as f64)?;
                Value::Int(i)
            }
            Value::Float(f) if !f.is_finite() => {
                return Err(Error::value(format!("{} must be a finite number, got {f}", who())));
            }
            Value::Float(f) if f.fract() == 0.0 => {
                if f < i64::MIN as f64 || f >= 9_223_372_036_854_775_808.0 {
                    return Err(Error::value(format!("{} is out of integer range, got {f}", who())));
                }
                Value::Int(checked(f)? as i64)
            }
            v => return Err(wrong("a whole number", &v)),
        },
        ParamKind::Bool => match v {
            Value::Bool(b) => Value::Bool(b),
            v => return Err(wrong("True or False", &v)),
        },
        ParamKind::Seed => match v {
            Value::Int(i) => Value::Int(i),
            Value::Float(f) if !f.is_finite() => {
                return Err(Error::value(format!("{} must be a finite number, got {f}", who())));
            }
            v => return Err(wrong("a whole number", &v)),
        },
        ParamKind::Enum(choices) => match v {
            Value::Str(s) => {
                let key = snake_case_cow(&s);
                let normalized: std::borrow::Cow<'_, str> =
                    if key.contains('-') { std::borrow::Cow::Owned(key.replace('-', "_")) } else { key };
                if !choices.contains(&normalized.as_ref()) {
                    let hint = did_you_mean(&normalized, choices.iter().copied());
                    return Err(Error::value(format!(
                        "{} must be one of {}, got '{s}'.{hint}",
                        who(),
                        choices.join(", ")
                    )));
                }
                Value::Str(normalized.into_owned())
            }
            v => return Err(wrong(&format!("one of {}", choices.join(", ")), &v)),
        },
        ParamKind::Str => match v {
            Value::Str(s) => Value::Str(s),
            v => return Err(wrong("text", &v)),
        },
        ParamKind::Color => {
            Value::Color(to_color(&v).map_err(|e| Error::new(e.kind, format!("{}: {}", who(), e.message)))?)
        }
        ParamKind::Length => {
            let x = match &v {
                Value::Str(s) => parse_length(s, env).map_err(|m| Error::value(format!("{}: {m}", who())))?,
                v => v.as_f64().ok_or_else(|| wrong("a length (number or string like '2mm')", v))?,
            };
            let x = checked(x)?;
            if !(x * env.density).is_finite() {
                return Err(Error::value(format!("{} overflows when converted to pixels, got {x}", who())));
            }
            Value::Float(x)
        }
        ParamKind::Angle => {
            let x = match &v {
                Value::Str(s) => parse_angle(s).map_err(|m| Error::value(format!("{}: {m}", who())))?,
                v => v.as_f64().ok_or_else(|| wrong("an angle in radians (or a string like '45deg')", v))?,
            };
            Value::Float(checked(x)?)
        }
        ParamKind::Field => match v {
            Value::Field(f) => Value::Field(f),
            v => return Err(wrong("a Field", &v)),
        },
        ParamKind::Layer => match v {
            Value::Layer(l) => Value::Layer(l),
            v => return Err(wrong("a Layer", &v)),
        },
        ParamKind::Points => match v {
            Value::Points(p) => {
                for &[x, y] in &p {
                    if !x.is_finite() || !y.is_finite() {
                        return Err(Error::value(format!("{} must contain only finite coordinates", who())));
                    }
                }
                Value::Points(p)
            }
            Value::Array(a) if a.shape.len() == 2 && a.shape[1] == 2 => {
                if let Some(&bad) = a.data.iter().find(|v| !v.is_finite()) {
                    return Err(Error::value(format!("{} must contain only finite numbers, got {bad}", who())));
                }
                Value::Points(a.data.chunks_exact(2).map(|c| [c[0] as f64, c[1] as f64]).collect())
            }
            Value::List(items) => Value::Points(
                items
                    .iter()
                    .map(|it| match it {
                        Value::List(xy) if xy.len() == 2 => match (xy[0].as_f64(), xy[1].as_f64()) {
                            (Some(x), Some(y)) => {
                                if !x.is_finite() || !y.is_finite() {
                                    Err(Error::value(format!("{} must contain only finite coordinates", who())))
                                } else {
                                    Ok([x, y])
                                }
                            }
                            _ => Err(wrong("a list of (x, y) points", it)),
                        },
                        _ => Err(wrong("a list of (x, y) points", it)),
                    })
                    .collect::<Result<_>>()?,
            ),
            v => return Err(wrong("a list of (x, y) points", &v)),
        },
        ParamKind::Point | ParamKind::Rect => {
            let n = if p.kind == ParamKind::Point { 2 } else { 4 };
            let want = if n == 2 { "an (x, y) pair" } else { "an (x, y, width, height) rectangle" };
            let items: Vec<Value> = match &v {
                Value::List(items) if items.len() == n => items.clone(),
                // A rectangle given as (width, height) starts at the origin.
                Value::List(items) if n == 4 && items.len() == 2 => {
                    [Value::Float(0.0), Value::Float(0.0), items[0].clone(), items[1].clone()].to_vec()
                }
                Value::Array(a) if a.data.len() == n => a.data.iter().map(|&x| Value::Float(x as f64)).collect(),
                Value::Points(pts) if n == 2 && pts.len() == 1 => {
                    vec![Value::Float(pts[0][0]), Value::Float(pts[0][1])]
                }
                Value::Points(pts) if n == 4 && pts.len() == 2 => {
                    pts.iter().flat_map(|q| [Value::Float(q[0]), Value::Float(q[1])]).collect()
                }
                v => return Err(wrong(want, v)),
            };
            let mut out = Vec::with_capacity(n);
            for it in &items {
                let x = match it {
                    Value::Str(s) => parse_length(s, env).map_err(|m| Error::value(format!("{}: {m}", who())))?,
                    it => it.as_f64().ok_or_else(|| wrong(want, &v))?,
                };
                if !x.is_finite() || !(x * env.density).is_finite() {
                    return Err(Error::value(format!("{} must contain only finite numbers, got {x}", who())));
                }
                if let Some((lo, hi)) = p.range {
                    if x < lo || x > hi {
                        return Err(Error::value(format!("{} must be between {lo} and {hi}, got {x}", who())));
                    }
                }
                out.push(Value::Float(x));
            }
            if n == 4 {
                if let (Some(w), Some(h)) = (out[2].as_f64(), out[3].as_f64()) {
                    if w < 0.0 || h < 0.0 {
                        return Err(Error::value(format!(
                            "{} needs a width and height of 0 or more, got ({w}, {h})",
                            who()
                        )));
                    }
                }
            }
            Value::List(out)
        }
        ParamKind::Array => match v {
            Value::Array(a) => {
                if let Some(&bad) = a.data.iter().find(|v| !v.is_finite()) {
                    return Err(Error::value(format!("{} must contain only finite numbers, got {bad}", who())));
                }
                Value::Array(a)
            }
            v => return Err(wrong("an array", &v)),
        },
        ParamKind::Object => match v {
            Value::Object(o) => Value::Object(o),
            v => return Err(wrong("an object", &v)),
        },
        ParamKind::Any => {
            if let Err(bad) = check_value_finite(&v) {
                return Err(Error::value(format!("{} must contain only finite numbers, got {bad}", who())));
            }
            v
        }
    })
}

/// Checks that a Field can be sampled: at least one sample and a finite positive
/// extent, and with `finite`, only finite values (masks and amounts need them; some
/// ops read NaN samples in their own Field parameters as "no data").
pub fn check_field(f: &Field, finite: bool) -> std::result::Result<(), String> {
    if f.width == 0 || f.height == 0 || f.data.len() != f.width * f.height {
        return Err(format!("the Field is empty ({} x {} samples)", f.width, f.height));
    }
    let e = f.extent;
    if !(rect_finite(e) && e.w > 0.0 && e.h > 0.0) {
        return Err("the Field's extent must be finite with a positive size".into());
    }
    if finite {
        if let Some(bad) = f.data.iter().find(|v| !v.is_finite()) {
            return Err(format!("the Field must contain only finite numbers, got {bad}"));
        }
    }
    Ok(())
}

/// Checks that a Layer argument has pixels and a usable density.
pub fn check_layer(l: &Layer) -> std::result::Result<(), String> {
    if l.width == 0 || l.height == 0 {
        return Err(format!("the Layer is empty ({} x {} pixels)", l.width, l.height));
    }
    if !(l.density.is_finite() && l.density > 0.0 && l.origin.0.is_finite() && l.origin.1.is_finite()) {
        return Err("the Layer needs a finite positive density and a finite origin".into());
    }
    Ok(())
}

/// Converts a color argument: a [`Color`], a name or hex string, a gray number, or a
/// list of 1 to 4 numbers in p5's default 0..255 range.
pub fn to_color(v: &Value) -> Result<Color> {
    match v {
        Value::Color(c) => {
            if !c.r.is_finite() || !c.g.is_finite() || !c.b.is_finite() || !c.a.is_finite() {
                return Err(Error::value("must contain only finite numbers"));
            }
            Ok(*c)
        }
        Value::Str(s) => Color::parse(s),
        Value::Int(_) | Value::Float(_) => {
            let x = v.as_f64().unwrap_or(0.0);
            if !x.is_finite() {
                return Err(Error::value(format!("must be a finite number, got {x}")));
            }
            Color::from_p5(&[x], &ColorMode::default())
        }
        Value::List(items) => {
            let nums: Vec<f64> = items
                .iter()
                .map(|it| {
                    let x = it.as_f64().ok_or_else(|| Error::type_("a color list must hold numbers"))?;
                    if !x.is_finite() {
                        return Err(Error::value(format!("must contain only finite numbers, got {x}")));
                    }
                    Ok(x)
                })
                .collect::<Result<_>>()?;
            Color::from_p5(&nums, &ColorMode::default())
        }
        Value::Array(a) => {
            let nums: Vec<f64> = a
                .data
                .iter()
                .map(|&x| {
                    if !x.is_finite() {
                        return Err(Error::value(format!("must contain only finite numbers, got {x}")));
                    }
                    Ok(x as f64)
                })
                .collect::<Result<_>>()?;
            Color::from_p5(&nums, &ColorMode::default())
        }
        v => {
            Err(Error::type_(format!("expects a color (name, '#hex', gray, or (r, g, b[, a])), got {}", v.type_name())))
        }
    }
}

/// Parses a length string into document units: plain numbers are document units;
/// `in`, `mm`, `cm`, `pt` use the document's units per inch; `px` uses the density.
pub fn parse_length(s: &str, env: &Env) -> std::result::Result<f64, String> {
    let t = s.trim();
    let split = t.find(|c: char| c.is_ascii_alphabetic() || c == '%').unwrap_or(t.len());
    let (num, unit) = t.split_at(split);
    let x: f64 = num
        .trim()
        .parse()
        .map_err(|_| format!("'{s}' is not a length; use a number or e.g. '2mm', '0.5in', '12pt', '3px'"))?;
    let k = match unit.trim() {
        "" => 1.0,
        "in" => env.inch,
        "mm" => env.inch / 25.4,
        "cm" => env.inch / 2.54,
        "pt" => env.inch / 72.0,
        "px" => 1.0 / env.density,
        u => return Err(format!("unknown length unit '{u}' in '{s}'; use in, mm, cm, pt or px")),
    };
    Ok(x * k)
}

/// Parses an angle string into radians: `deg`, `rad`, `turn`, or a plain number
/// (radians).
pub fn parse_angle(s: &str) -> std::result::Result<f64, String> {
    let t = s.trim();
    let split = t.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(t.len());
    let (num, unit) = t.split_at(split);
    let x: f64 = num.trim().parse().map_err(|_| format!("'{s}' is not an angle; use radians or e.g. '45deg'"))?;
    Ok(match unit.trim() {
        "" | "rad" => x,
        "deg" => x.to_radians(),
        "turn" => x * std::f64::consts::TAU,
        u => return Err(format!("unknown angle unit '{u}' in '{s}'; use deg, rad or turn")),
    })
}

/// Zero-allocation `snake_case` conversion when the input already has no ASCII uppercase.
#[inline]
fn snake_case_cow(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.bytes().any(|b| b.is_ascii_uppercase()) {
        std::borrow::Cow::Borrowed(s)
    } else {
        std::borrow::Cow::Owned(snake_case(s))
    }
}

/// `camelCase` or `PascalCase` to `snake_case`; `snake_case` passes through.
pub fn snake_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    let mut prev_lower = false;
    for c in s.chars() {
        if c.is_ascii_uppercase() {
            if prev_lower {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
            prev_lower = false;
        } else {
            prev_lower = c.is_ascii_lowercase() || c.is_ascii_digit();
            out.push(c);
        }
    }
    out
}

/// `snake_case` to `camelCase` (dots are kept).
pub fn camel_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut up = false;
    for c in s.chars() {
        if c == '_' {
            up = true;
        } else if up {
            out.push(c.to_ascii_uppercase());
            up = false;
        } else {
            out.push(c);
        }
    }
    out
}

/// `" Did you mean 'x'?"` for the closest candidate within a small edit distance, or
/// an empty string.
pub fn did_you_mean<'a>(word: &str, candidates: impl Iterator<Item = &'a str>) -> String {
    let limit = (word.len() / 3).max(2);
    candidates
        .map(|c| (edit_distance(word, c), c))
        .filter(|(d, _)| *d <= limit)
        .min()
        .map(|(_, c)| format!(" Did you mean '{c}'?"))
        .unwrap_or_default()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.chars().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + (ca != cb) as usize).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADD: OpSpec = OpSpec {
        name: "add_light",
        family: "test",
        kind: OpKind::Filter,
        doc: "Adds light.",
        params: &[
            ParamSpec::float("by", 0.5).range(0.0, 1.0).doc("How much."),
            ParamSpec::length("width", 2.0),
            ParamSpec::choice("mode", &["soft", "hard"], "soft"),
            ParamSpec::color("tint", "white"),
        ],
        run: add_light,
    };

    fn add_light(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
        let by = p.f("by") as f32;
        let w = p.len("width");
        let l = ctx.layer()?;
        l.data.iter_mut().for_each(|v| *v += by);
        Ok(Value::Float(w))
    }

    fn reg() -> Registry {
        let mut r = Registry::new();
        r.add(ADD);
        r
    }

    fn args(a: &[(&str, Value)]) -> Vec<(String, Value)> {
        a.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    #[test]
    fn binds_converts_and_runs() {
        let r = reg();
        let mut l = Layer::new(2, 2, 3.0);
        let env = Env { inch: 100.0, ..Default::default() };
        let out = r
            .call(
                "addLight",
                Target::Layer(&mut l),
                args(&[("by", Value::Float(0.25)), ("width", Value::Str("2.54cm".into()))]),
                env,
            )
            .unwrap();
        // 1 inch = 100 units, times density 3.
        assert!((out.as_f64().unwrap() - 300.0).abs() < 1e-9);
        assert_eq!(l.data[0], 0.25);
    }

    #[test]
    fn errors_name_op_and_param() {
        let r = reg();
        let mut l = Layer::new(2, 2, 1.0);
        let e = r
            .call("add_light", Target::Layer(&mut l), args(&[("bye", Value::Float(0.2))]), Env::default())
            .unwrap_err();
        assert!(e.message.contains("'bye'") && e.message.contains("Did you mean 'by'"), "{}", e.message);
        let e =
            r.call("add_light", Target::Layer(&mut l), args(&[("by", Value::Float(2.0))]), Env::default()).unwrap_err();
        assert!(e.message.contains("add_light: by must be between 0 and 1"), "{}", e.message);
        let e = r
            .call("add_light", Target::Layer(&mut l), args(&[("mode", Value::Str("hrad".into()))]), Env::default())
            .unwrap_err();
        assert!(e.message.contains("Did you mean 'hard'"), "{}", e.message);
        let e = r.call("add_lihgt", Target::Layer(&mut l), vec![], Env::default()).unwrap_err();
        assert!(e.message.contains("Did you mean 'add_light'"), "{}", e.message);
        let e = r
            .call("add_light", Target::Layer(&mut l), args(&[("tint", Value::Str("bleu".into()))]), Env::default())
            .unwrap_err();
        assert!(e.message.contains("add_light: tint") && e.message.contains("blue"), "{}", e.message);
    }

    #[test]
    fn mask_and_amount_are_applied_once() {
        let r = reg();
        let mut l = Layer::new(2, 1, 1.0);
        let mask = Field::from_data(2, 1, l.extent(), vec![1.0, 0.0]);
        r.call(
            "add_light",
            Target::Layer(&mut l),
            args(&[("by", Value::Float(1.0)), ("mask", Value::Field(Arc::new(mask))), ("amount", Value::Float(0.5))]),
            Env::default(),
        )
        .unwrap();
        assert_eq!(l.data[..4], [0.5; 4]);
        assert_eq!(l.data[4..], [0.0; 4]);
    }

    #[test]
    fn names() {
        assert_eq!(snake_case("colorDodge"), "color_dodge");
        assert_eq!(snake_case("already_snake"), "already_snake");
        assert_eq!(camel_case("color_dodge"), "colorDodge");
        assert_eq!(parse_angle("90deg").unwrap(), std::f64::consts::FRAC_PI_2);
    }

    const ALL_KINDS: OpSpec = OpSpec {
        name: "all_kinds",
        family: "test",
        kind: OpKind::Filter,
        doc: "Tests every numeric parameter kind.",
        params: &[
            ParamSpec::float("f", 0.0),
            ParamSpec::scalar("sc", 0.0),
            ParamSpec::int("n", 0),
            ParamSpec::seed("s"),
            ParamSpec::length("len", 1.0),
            ParamSpec::angle("ang", 0.0),
            ParamSpec::color("col", "black"),
            ParamSpec::new("pts", ParamKind::Points, DefaultValue::None),
            ParamSpec::new("arr", ParamKind::Array, DefaultValue::None),
            ParamSpec::new("any", ParamKind::Any, DefaultValue::None),
        ],
        run: |ctx, _| {
            let r = ctx.canvas;
            Ok(Value::List(vec![Value::Float(r.x), Value::Float(r.y), Value::Float(r.w), Value::Float(r.h)]))
        },
    };

    #[test]
    fn rejects_nan_and_inf_on_every_numeric_param() {
        let mut r = Registry::new();
        r.add(ALL_KINDS);
        let mut l = Layer::new(4, 4, 1.0);

        let bad_floats = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for &bad in &bad_floats {
            for param in ["f", "sc", "n", "s", "len", "ang", "amount"] {
                let err = r
                    .call("all_kinds", Target::Layer(&mut l), args(&[(param, Value::Float(bad))]), Env::default())
                    .unwrap_err();
                assert!(
                    err.message.contains("all_kinds") && err.message.contains(param),
                    "missing op/param in error for {param}={bad}: {}",
                    err.message
                );
            }
            // Color as gray float, list, or Color
            let err = r
                .call("all_kinds", Target::Layer(&mut l), args(&[("col", Value::Float(bad))]), Env::default())
                .unwrap_err();
            assert!(err.message.contains("all_kinds") && err.message.contains("col"), "{}", err.message);
            let err = r
                .call(
                    "all_kinds",
                    Target::Layer(&mut l),
                    args(&[("col", Value::List(vec![Value::Float(100.0), Value::Float(bad), Value::Float(0.0)]))]),
                    Env::default(),
                )
                .unwrap_err();
            assert!(err.message.contains("all_kinds") && err.message.contains("col"), "{}", err.message);
            let err = r
                .call(
                    "all_kinds",
                    Target::Layer(&mut l),
                    args(&[("col", Value::Color(Color::rgba(bad as f32, 0.0, 0.0, 1.0)))]),
                    Env::default(),
                )
                .unwrap_err();
            assert!(err.message.contains("all_kinds") && err.message.contains("col"), "{}", err.message);
            // Points (Points, Array, List)
            let err = r
                .call(
                    "all_kinds",
                    Target::Layer(&mut l),
                    args(&[("pts", Value::Points(vec![[0.0, bad]]))]),
                    Env::default(),
                )
                .unwrap_err();
            assert!(err.message.contains("all_kinds") && err.message.contains("pts"), "{}", err.message);
            let err = r
                .call(
                    "all_kinds",
                    Target::Layer(&mut l),
                    args(&[("pts", Value::Array(Array { shape: vec![1, 2], data: vec![bad as f32, 0.0] }))]),
                    Env::default(),
                )
                .unwrap_err();
            assert!(err.message.contains("all_kinds") && err.message.contains("pts"), "{}", err.message);
            let err = r
                .call(
                    "all_kinds",
                    Target::Layer(&mut l),
                    args(&[("pts", Value::List(vec![Value::List(vec![Value::Float(bad), Value::Float(1.0)])]))]),
                    Env::default(),
                )
                .unwrap_err();
            assert!(err.message.contains("all_kinds") && err.message.contains("pts"), "{}", err.message);
            // Array
            let err = r
                .call(
                    "all_kinds",
                    Target::Layer(&mut l),
                    args(&[("arr", Value::Array(Array { shape: vec![2], data: vec![1.0, bad as f32] }))]),
                    Env::default(),
                )
                .unwrap_err();
            assert!(err.message.contains("all_kinds") && err.message.contains("arr"), "{}", err.message);
            // Any (nested dict/list)
            let err = r
                .call(
                    "all_kinds",
                    Target::Layer(&mut l),
                    args(&[("any", Value::Dict(vec![("nested".into(), Value::List(vec![Value::Float(bad)]))]))]),
                    Env::default(),
                )
                .unwrap_err();
            assert!(err.message.contains("all_kinds") && err.message.contains("any"), "{}", err.message);
        }

        // String-parsed non-finite length & angle
        for s in ["nanmm", "infpx", "-infin"] {
            let err = r
                .call("all_kinds", Target::Layer(&mut l), args(&[("len", Value::Str(s.into()))]), Env::default())
                .unwrap_err();
            assert!(err.message.contains("all_kinds") && err.message.contains("len"), "{}", err.message);
        }
        for s in ["nandeg", "infrad"] {
            let err = r
                .call("all_kinds", Target::Layer(&mut l), args(&[("ang", Value::Str(s.into()))]), Env::default())
                .unwrap_err();
            assert!(err.message.contains("all_kinds") && err.message.contains("ang"), "{}", err.message);
        }

        // Non-finite Env values
        for env in [
            Env { inch: f64::NAN, ..Default::default() },
            Env { inch: -1.0, ..Default::default() },
            Env { canvas: Rect::new(0.0, 0.0, f64::INFINITY, 10.0), ..Default::default() },
        ] {
            let err = r.call("all_kinds", Target::Layer(&mut l), vec![], env).unwrap_err();
            assert!(err.message.contains("all_kinds"), "{}", err.message);
        }
    }

    #[test]
    fn guard_helpers_enforce_bounds_and_name_op() {
        assert_eq!(check_count("hatch", "lines", 100, 1000).unwrap(), 100);
        let e = check_count("hatch", "lines", 1001, 1000).unwrap_err();
        assert!(e.message.contains("hatch") && e.message.contains("lines"), "{}", e.message);

        assert_eq!(check_count_f64("scatter", "points", 500.0, 1000).unwrap(), 500);
        assert!(check_count_f64("scatter", "points", f64::INFINITY, 1000).is_err());
        assert!(check_count_f64("scatter", "points", f64::NAN, 1000).is_err());
        assert!(check_count_f64("scatter", "points", -1.0, 1000).is_err());
        assert!(check_count_f64("scatter", "points", 1e12, 1000).is_err());

        assert_eq!(check_grid("voronoi", "cells", 64, 64, 10_000).unwrap(), 4096);
        assert!(check_grid("voronoi", "cells", usize::MAX, 2, MAX_PIXELS).is_err());
        assert!(check_grid("voronoi", "cells", 10_000, 10_000, MAX_PIXELS).is_err());

        assert_eq!(check_alloc("blur", "scratch", 1024, 4, MAX_BYTES).unwrap(), 4096);
        assert!(check_alloc("blur", "scratch", usize::MAX, 16, MAX_BYTES).is_err());
    }

    #[test]
    fn canvas_defaults_to_extent_and_propagates_explicit_doc_rect() {
        let mut r = Registry::new();
        r.add(ALL_KINDS);
        let mut region = Layer::new(60, 40, 2.0);
        region.origin = (100.0, 50.0);

        // Default: canvas == layer extent (100, 50, 30, 20)
        let out = r.call("all_kinds", Target::Layer(&mut region), vec![], Env::default()).unwrap();
        let Value::List(v) = out else { panic!("expected list") };
        let vals: Vec<f64> = v.iter().map(|x| x.as_f64().unwrap()).collect();
        assert_eq!(vals, vec![100.0, 50.0, 30.0, 20.0]);

        // Explicit full-document canvas preserved across region extent
        let env = Env { canvas: Rect::new(0.0, 0.0, 400.0, 300.0), ..Default::default() };
        let out = r.call("all_kinds", Target::Layer(&mut region), vec![], env).unwrap();
        let Value::List(v) = out else { panic!("expected list") };
        let vals: Vec<f64> = v.iter().map(|x| x.as_f64().unwrap()).collect();
        assert_eq!(vals, vec![0.0, 0.0, 400.0, 300.0]);
    }

    #[test]
    fn mix_handles_layer_mask_and_field_amount() {
        let r = reg();
        // Same-grid Layer mask + scalar amount
        let mut l = Layer::new(2, 1, 1.0);
        let mut mask_layer = Layer::new(2, 1, 1.0);
        mask_layer.data[3] = 1.0;
        mask_layer.data[7] = 0.25;
        r.call(
            "add_light",
            Target::Layer(&mut l),
            args(&[
                ("by", Value::Float(1.0)),
                ("mask", Value::Layer(Arc::new(mask_layer))),
                ("amount", Value::Float(0.5)),
            ]),
            Env::default(),
        )
        .unwrap();
        assert!((l.data[0] - 0.5).abs() < 1e-6);
        assert!((l.data[4] - 0.125).abs() < 1e-6);

        // Field mask + Field amount
        let mut l2 = Layer::new(2, 1, 1.0);
        let m = Arc::new(Field::from_data(2, 1, l2.extent(), vec![0.5, 1.0]));
        let a = Arc::new(Field::from_data(2, 1, l2.extent(), vec![0.5, 0.25]));
        r.call(
            "add_light",
            Target::Layer(&mut l2),
            args(&[("by", Value::Float(1.0)), ("mask", Value::Field(m)), ("amount", Value::Field(a))]),
            Env::default(),
        )
        .unwrap();
        assert!((l2.data[0] - 0.25).abs() < 1e-6);
        assert!((l2.data[4] - 0.25).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "op 'add_light' is registered twice: by family 'test' and by family 'other'")]
    fn duplicate_names_fail_naming_both_families() {
        let mut r = reg();
        r.add(OpSpec { family: "other", ..ADD });
    }

    #[test]
    fn explicit_none_means_the_default() {
        let r = reg();
        let mut l = Layer::new(1, 1, 1.0);
        let out = r
            .call(
                "add_light",
                Target::Layer(&mut l),
                args(&[("by", Value::None), ("width", Value::None), ("mode", Value::None), ("tint", Value::None)]),
                Env::default(),
            )
            .unwrap();
        assert_eq!(out.as_f64(), Some(2.0));
        assert_eq!(l.data[0], 0.5);
        // The op can still tell an explicit None apart.
        let p = bind(&ADD, args(&[("tint", Value::None)]), &Env::default()).unwrap();
        assert!(!p.is_set("tint"));
        assert_eq!(p.color("tint"), Color::rgb(1.0, 1.0, 1.0));
    }

    #[test]
    fn a_parameter_given_twice_is_an_error() {
        let r = reg();
        let mut l = Layer::new(1, 1, 1.0);
        let e = r
            .call(
                "add_light",
                Target::Layer(&mut l),
                args(&[("by", Value::Float(0.1)), ("By", Value::Float(0.3))]),
                Env::default(),
            )
            .unwrap_err();
        assert!(e.message.contains("multiple values for argument 'by'"), "{}", e.message);
    }

    #[test]
    fn unusable_fields_are_rejected_with_the_op_name() {
        let r = reg();
        let mut l = Layer::filled(1, 1, 1.0, Color::rgb(0.0, 0.0, 0.0));
        let empty = Field { width: 0, height: 1, extent: l.extent(), data: vec![] };
        let nan = Field::from_data(1, 1, l.extent(), vec![f32::NAN]);
        for (key, f) in [("mask", &empty), ("mask", &nan), ("amount", &empty), ("amount", &nan)] {
            let e = r
                .call(
                    "add_light",
                    Target::Layer(&mut l),
                    args(&[(key, Value::Field(Arc::new(f.clone())))]),
                    Env::default(),
                )
                .unwrap_err();
            assert!(e.message.starts_with(&format!("add_light: {key}:")), "{}", e.message);
        }
        assert!(l.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_layer_mask_covers_only_its_own_placement() {
        let r = reg();
        let mut l = Layer::filled(3, 1, 1.0, Color::rgb(0.0, 0.0, 0.0));
        let m = Layer::filled(1, 1, 1.0, Color::rgb(1.0, 1.0, 1.0));
        r.call(
            "add_light",
            Target::Layer(&mut l),
            args(&[("by", Value::Float(1.0)), ("mask", Value::Layer(Arc::new(m)))]),
            Env::default(),
        )
        .unwrap();
        assert_eq!(l.data[0], 1.0);
        assert_eq!(l.data[4], 0.0);
        assert_eq!(l.data[8], 0.0);
    }

    #[test]
    fn reach_is_declared_and_tracked_in_document_units() {
        fn wide(p: &Params) -> f64 {
            if p.s("mode") == "hard" { f64::INFINITY } else { 7.0 }
        }
        let mut r = reg();
        let mut l = Layer::new(2, 2, 4.0);
        let mut track = 0.0;
        r.call_tracked(r.get("add_light").unwrap(), Target::Layer(&mut l), vec![], Env::default(), Some(&mut track))
            .unwrap();
        assert!(track.is_infinite(), "undeclared ops have unknown reach");
        r.set_reach("add_light", Reach::Lengths(&[("width", 3.0)], 2.0));
        let mut track = 0.0;
        let spec = *r.get("add_light").unwrap();
        r.call_tracked(
            &spec,
            Target::Layer(&mut l),
            args(&[("width", Value::Float(1.5))]),
            Env::default(),
            Some(&mut track),
        )
        .unwrap();
        // (3 * 1.5 units * 4 px/unit + 2 px) / 4 px/unit.
        assert!((track - 5.0).abs() < 1e-9, "{track}");
        r.set_reach("add_light", Reach::Fn(wide));
        let mut track = 1.0;
        r.call_tracked(&spec, Target::Layer(&mut l), vec![], Env::default(), Some(&mut track)).unwrap();
        assert!((track - 2.75).abs() < 1e-9, "{track}");
        r.call_tracked(
            &spec,
            Target::Layer(&mut l),
            args(&[("mode", Value::Str("hard".into()))]),
            Env::default(),
            Some(&mut track),
        )
        .unwrap();
        assert!(track.is_infinite());
        r.set_reach("add_light", Reach::Local);
        let mut track = 0.0;
        r.call_tracked(&spec, Target::Layer(&mut l), vec![], Env::default(), Some(&mut track)).unwrap();
        assert_eq!(track, 0.0);
    }

    #[test]
    #[should_panic(expected = "has no length parameter 'by'")]
    fn reach_lengths_must_name_length_parameters() {
        let mut r = reg();
        r.set_reach("add_light", Reach::Lengths(&[("by", 1.0)], 0.0));
    }

    #[test]
    fn colors_reject_non_finite_numbers() {
        assert!(to_color(&Value::Float(f64::NAN)).is_err());
        assert!(Color::from_p5(&[1.0, f64::INFINITY, 0.0], &ColorMode::default()).is_err());
    }
}
