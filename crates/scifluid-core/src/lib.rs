pub mod error;
pub mod float;
pub mod mat3;
pub mod traits;
pub mod vec3;

pub use error::{SimError, SimResult};
pub use float::Float;
pub use mat3::Mat3;
pub use traits::{
    BoundingBox3, ConservedQuantities, ConstitutiveModel, SmoothingKernel, Solver, SpatialIndex,
    TimeIntegrator,
};
pub use vec3::Vec3;

/// Type alias for the default float precision.
#[cfg(feature = "f64")]
pub type Real = f64;

/// Type alias for the default float precision.
#[cfg(all(feature = "f32", not(feature = "f64")))]
pub type Real = f32;

/// Re-export rayon prelude when parallel feature is enabled.
#[cfg(feature = "parallel")]
pub use rayon;

/// Helper to get a parallel or sequential iterator over a slice.
#[cfg(feature = "parallel")]
pub fn par_iter<T: Sync>(slice: &[T]) -> rayon::slice::Iter<'_, T> {
    use rayon::prelude::*;
    slice.par_iter()
}

/// Helper to get a parallel or sequential mutable iterator.
#[cfg(feature = "parallel")]
pub fn par_iter_mut<T: Send>(slice: &mut [T]) -> rayon::slice::IterMut<'_, T> {
    use rayon::prelude::*;
    slice.par_iter_mut()
}

/// Sequential fallback when parallel is disabled.
#[cfg(not(feature = "parallel"))]
pub fn par_iter<T>(slice: &[T]) -> std::slice::Iter<'_, T> {
    slice.iter()
}

/// Sequential fallback when parallel is disabled.
#[cfg(not(feature = "parallel"))]
pub fn par_iter_mut<T>(slice: &mut [T]) -> std::slice::IterMut<'_, T> {
    slice.iter_mut()
}
