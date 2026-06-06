use thiserror::Error;

/// Unified error type for scifluid simulation errors.
#[derive(Error, Debug)]
pub enum SimError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Solver error: {0}")]
    Solver(String),

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("CFL violation: dt={dt} exceeds CFL limit={limit}")]
    CflViolation { dt: f64, limit: f64 },

    #[error("Conservation violation: {quantity} drifted by {drift} (tolerance: {tolerance})")]
    ConservationViolation {
        quantity: String,
        drift: f64,
        tolerance: f64,
    },

    #[error("Numerical overflow: {0}")]
    Overflow(String),

    #[error("Divergence: solver did not converge after {iterations} iterations (residual: {residual})")]
    Divergence { iterations: usize, residual: f64 },
}

pub type SimResult<T> = Result<T, SimError>;
