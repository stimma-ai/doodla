//! The one error type used across doodla.

use std::fmt;

/// What went wrong, so frontends can map it to their own error classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// An argument has the wrong type.
    Type,
    /// An argument has the right type but a bad value (out of range, unknown choice).
    Value,
    /// A name (op, parameter, color) does not exist.
    Lookup,
    /// Decoding or encoding failed.
    Io,
    /// Anything else that went wrong while running an op.
    Runtime,
}

/// An error with a model-facing message.
#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    /// The category of the error.
    pub kind: ErrorKind,
    /// A complete sentence saying what is wrong and, where possible, how to fix it.
    pub message: String,
}

/// Result alias used across doodla.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// Builds an error of the given kind.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into() }
    }
    /// A wrong-type error.
    pub fn type_(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Type, message)
    }
    /// A bad-value error.
    pub fn value(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Value, message)
    }
    /// A missing-name error.
    pub fn lookup(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Lookup, message)
    }
    /// A codec error.
    pub fn io(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Io, message)
    }
    /// A runtime error.
    pub fn runtime(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Runtime, message)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}
