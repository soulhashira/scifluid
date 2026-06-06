// Benchmark helpers — shared setup code for criterion benchmarks.

use scifluid_core::Vec3;

/// Generate random particle positions in a unit cube.
pub fn random_positions(n: usize, seed: u64) -> Vec<Vec3<f64>> {
    use rand::prelude::*;
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| Vec3::new(rng.r#gen::<f64>(), rng.r#gen::<f64>(), rng.r#gen::<f64>()))
        .collect()
}
