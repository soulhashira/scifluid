//! Spatial hashing with counting sort for O(N) neighbor search.
//!
//! Provides [`UniformGrid`], a hash-grid spatial index that implements the
//! [`SpatialIndex`] trait from `scifluid-core`. The grid is rebuilt every
//! time step via a four-phase counting sort (compute keys, histogram,
//! prefix sum, scatter), giving O(N) build time and O(N * k) query time
//! where k is the average number of neighbors per particle.

use scifluid_core::{Float, SpatialIndex, Vec3};

// ---------------------------------------------------------------------------
// Hash constants (large primes for spatial hashing)
// ---------------------------------------------------------------------------

const P1: u64 = 73_856_093;
const P2: u64 = 19_349_663;
const P3: u64 = 83_492_791;

/// Minimum hash table size to avoid degenerate collision rates.
const MIN_TABLE_SIZE: usize = 1024;

// ---------------------------------------------------------------------------
// UniformGrid
// ---------------------------------------------------------------------------

/// A uniform spatial hash grid with counting-sort construction.
///
/// Cell size equals the query radius (kernel support radius).  The hash
/// table size is the next power of two >= `max(particle_count, MIN_TABLE_SIZE)`.
///
/// # Construction (4-phase counting sort)
///
/// 1. **Compute keys** -- cell index from position via spatial hash.
/// 2. **Histogram** -- count particles per cell.
/// 3. **Prefix sum** -- exclusive prefix sum over counts.
/// 4. **Scatter** -- place particle indices into sorted array.
///
/// # Query
///
/// For a query point, iterate over the 3x3x3 cell neighborhood, look up
/// each cell's range in the sorted array, and filter by squared distance.
pub struct UniformGrid<T: Float> {
    cell_size: T,
    table_size: usize,
    /// After build: cell start offsets (length = table_size + 1).
    counts: Vec<u32>,
    /// Particle indices sorted by cell.
    sorted_indices: Vec<u32>,
}

impl<T: Float> UniformGrid<T> {
    /// Create a new uniform grid with the given cell size.
    ///
    /// `cell_size` should equal the kernel support radius so that all
    /// potential neighbors fall within the 3x3x3 cell neighborhood.
    pub fn new(cell_size: T) -> Self {
        assert!(
            cell_size > T::ZERO,
            "UniformGrid cell_size must be positive"
        );
        Self {
            cell_size,
            table_size: 0,
            counts: Vec::new(),
            sorted_indices: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Helper: spatial hash
// ---------------------------------------------------------------------------

/// Compute the spatial hash for integer cell coordinates, masked to `table_size`.
///
/// `table_size` **must** be a power of two so the mask works correctly.
#[inline]
fn spatial_hash(ix: i32, iy: i32, iz: i32, table_size: usize) -> usize {
    // Cast to u64 first to avoid sign issues with wrapping multiply/xor.
    let h = (ix as u64).wrapping_mul(P1)
        ^ (iy as u64).wrapping_mul(P2)
        ^ (iz as u64).wrapping_mul(P3);
    (h as usize) & (table_size - 1)
}

/// Compute integer cell coordinates from a position and cell size.
#[inline]
fn cell_coords<T: Float>(pos: Vec3<T>, cell_size: T) -> (i32, i32, i32) {
    let ix = (pos.x / cell_size).floor().to_i32();
    let iy = (pos.y / cell_size).floor().to_i32();
    let iz = (pos.z / cell_size).floor().to_i32();
    (ix, iy, iz)
}

/// Next power of two >= n (minimum `MIN_TABLE_SIZE`).
fn next_pow2(n: usize) -> usize {
    let n = n.max(MIN_TABLE_SIZE);
    n.next_power_of_two()
}

// ---------------------------------------------------------------------------
// SpatialIndex implementation
// ---------------------------------------------------------------------------

impl<T: Float> SpatialIndex<T> for UniformGrid<T> {
    fn build(&mut self, positions: &[Vec3<T>]) {
        let n = positions.len();
        if n == 0 {
            self.table_size = MIN_TABLE_SIZE;
            self.counts = vec![0u32; self.table_size + 1];
            self.sorted_indices.clear();
            return;
        }

        self.table_size = next_pow2(n);

        // Phase 1: compute keys
        let mut keys: Vec<usize> = Vec::with_capacity(n);
        for pos in positions {
            let (ix, iy, iz) = cell_coords(*pos, self.cell_size);
            keys.push(spatial_hash(ix, iy, iz, self.table_size));
        }

        // Phase 2: histogram
        self.counts.clear();
        self.counts.resize(self.table_size + 1, 0);
        for &k in &keys {
            self.counts[k] += 1;
        }

        // Phase 3: exclusive prefix sum
        // We turn counts[i] from a histogram into start offsets.
        // After this, counts[i] = sum of counts[0..i].
        // counts[table_size] = n (total).
        let mut sum = 0u32;
        for i in 0..self.table_size {
            let c = self.counts[i];
            self.counts[i] = sum;
            sum += c;
        }
        self.counts[self.table_size] = sum;

        // Phase 4: scatter
        self.sorted_indices.resize(n, 0);

        // We need a mutable copy of the offsets to scatter into.
        let mut offsets: Vec<u32> = self.counts[..self.table_size].to_vec();
        for (idx, &k) in keys.iter().enumerate() {
            let dest = offsets[k] as usize;
            self.sorted_indices[dest] = idx as u32;
            offsets[k] += 1;
        }
    }

    fn query_radius(
        &self,
        positions: &[Vec3<T>],
        query: Vec3<T>,
        radius: T,
        result: &mut Vec<u32>,
    ) {
        if positions.is_empty() {
            return;
        }

        let radius_sq = radius * radius;
        let (cx, cy, cz) = cell_coords(query, self.cell_size);

        // Iterate over 3x3x3 neighborhood
        for dx in -1i32..=1 {
            for dy in -1i32..=1 {
                for dz in -1i32..=1 {
                    let nx = cx + dx;
                    let ny = cy + dy;
                    let nz = cz + dz;
                    let h = spatial_hash(nx, ny, nz, self.table_size);

                    let start = self.counts[h] as usize;
                    let end = self.counts[h + 1] as usize;

                    for s in start..end {
                        let pidx = self.sorted_indices[s];
                        let diff = positions[pidx as usize] - query;
                        let dist_sq = diff.dot(diff);
                        if dist_sq <= radius_sq {
                            result.push(pidx);
                        }
                    }
                }
            }
        }
    }
}

// Send + Sync are automatically satisfied because UniformGrid only contains
// owned data (Vec, primitives) and T: Send + Sync via Float bound.

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    /// Brute-force neighbor search for correctness validation.
    fn brute_force_neighbors(
        positions: &[Vec3<f64>],
        query: Vec3<f64>,
        radius: f64,
    ) -> Vec<u32> {
        let r2 = radius * radius;
        let mut result = Vec::new();
        for (i, p) in positions.iter().enumerate() {
            let d = *p - query;
            if d.dot(d) <= r2 {
                result.push(i as u32);
            }
        }
        result
    }

    /// Generate `n` random particles in [0, domain)^3.
    fn random_particles(n: usize, domain: f64, seed: u64) -> Vec<Vec3<f64>> {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..n)
            .map(|_| {
                Vec3::new(
                    rng.r#gen::<f64>() * domain,
                    rng.r#gen::<f64>() * domain,
                    rng.r#gen::<f64>() * domain,
                )
            })
            .collect()
    }

    // ------------------------------------------------------------------
    // Tests
    // ------------------------------------------------------------------

    #[test]
    fn correctness_vs_brute_force() {
        let n = 1000;
        let domain = 10.0;
        let radius = 1.0;
        let positions = random_particles(n, domain, 42);

        let mut grid = UniformGrid::new(radius);
        grid.build(&positions);

        // Query from every 10th particle to keep test runtime bounded.
        for i in (0..n).step_by(10) {
            let query = positions[i];
            let mut grid_result = Vec::new();
            grid.query_radius(&positions, query, radius, &mut grid_result);

            let mut bf_result = brute_force_neighbors(&positions, query, radius);

            grid_result.sort();
            bf_result.sort();

            // The key invariant: no false negatives.
            // Every brute-force result must be present in the grid result.
            for &idx in &bf_result {
                assert!(
                    grid_result.contains(&idx),
                    "False negative: particle {} missing for query particle {}.\n\
                     query={:?}, target={:?}, dist={:.6}, radius={:.6}",
                    idx,
                    i,
                    query,
                    positions[idx as usize],
                    query.distance(positions[idx as usize]),
                    radius,
                );
            }

            // Also check no false positives: every grid result should be
            // within radius (the distance check in query_radius should
            // have already handled this, but let's be sure).
            for &idx in &grid_result {
                let d = query.distance(positions[idx as usize]);
                assert!(
                    d <= radius + 1e-10,
                    "False positive: particle {} at dist {:.6} > radius {:.6}",
                    idx,
                    d,
                    radius,
                );
            }
        }
    }

    #[test]
    fn empty_grid() {
        let positions: Vec<Vec3<f64>> = Vec::new();
        let mut grid = UniformGrid::new(1.0);
        grid.build(&positions);

        let mut result = Vec::new();
        grid.query_radius(
            &positions,
            Vec3::new(0.0, 0.0, 0.0),
            1.0,
            &mut result,
        );
        assert!(result.is_empty());
    }

    #[test]
    fn single_particle() {
        let positions = vec![Vec3::new(5.0_f64, 5.0, 5.0)];
        let mut grid = UniformGrid::new(1.0);
        grid.build(&positions);

        // Query at the exact position -- should find the particle.
        let mut result = Vec::new();
        grid.query_radius(&positions, Vec3::new(5.0, 5.0, 5.0), 1.0, &mut result);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0], 0);

        // Query far away -- should find nothing.
        result.clear();
        grid.query_radius(
            &positions,
            Vec3::new(100.0, 100.0, 100.0),
            1.0,
            &mut result,
        );
        assert!(result.is_empty());
    }

    #[test]
    fn known_configuration_regular_grid() {
        // Place particles on a regular 5x5x5 grid with spacing 1.0.
        let spacing = 1.0_f64;
        let mut positions = Vec::new();
        for ix in 0..5 {
            for iy in 0..5 {
                for iz in 0..5 {
                    positions.push(Vec3::new(
                        ix as f64 * spacing,
                        iy as f64 * spacing,
                        iz as f64 * spacing,
                    ));
                }
            }
        }

        let radius = 1.01; // slightly > spacing to capture axis-aligned neighbors
        let mut grid = UniformGrid::new(radius);
        grid.build(&positions);

        // Query the center particle (2,2,2).
        let center = Vec3::new(2.0, 2.0, 2.0);
        let mut result = Vec::new();
        grid.query_radius(&positions, center, radius, &mut result);

        // Expected: self + 6 face neighbors = 7
        // (diagonal neighbors are at distance sqrt(2) > 1.01)
        assert_eq!(
            result.len(),
            7,
            "Center particle should have 7 neighbors (self + 6 face), got {}",
            result.len()
        );

        // Verify the center particle is among the results.
        let center_idx = 2 * 25 + 2 * 5 + 2; // index in the flat array
        assert!(result.contains(&(center_idx as u32)));
    }

    #[test]
    fn no_false_negatives_stress() {
        // Stress test with more particles and queries.
        let n = 2000;
        let domain = 5.0;
        let radius = 0.5;
        let positions = random_particles(n, domain, 1337);

        let mut grid = UniformGrid::new(radius);
        grid.build(&positions);

        // Check every particle as a query.
        for i in 0..n {
            let query = positions[i];
            let mut grid_result = Vec::new();
            grid.query_radius(&positions, query, radius, &mut grid_result);

            // Brute-force check: every particle within radius must be found.
            for (j, p) in positions.iter().enumerate() {
                let d2 = (query - *p).length_squared();
                if d2 <= radius * radius {
                    assert!(
                        grid_result.contains(&(j as u32)),
                        "False negative: particle {} not found for query particle {}.\n\
                         dist={:.6}, radius={:.6}",
                        j,
                        i,
                        d2.sqrt(),
                        radius,
                    );
                }
            }
        }
    }

    #[test]
    fn build_neighbor_lists_csr() {
        // Verify the default build_neighbor_lists returns correct CSR format.
        let positions = vec![
            Vec3::new(0.0_f64, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(10.0, 10.0, 10.0),
        ];
        let radius = 1.0;
        let mut grid = UniformGrid::new(radius);
        grid.build(&positions);

        let (offsets, indices) = grid.build_neighbor_lists(&positions, radius);

        // offsets has n+1 entries
        assert_eq!(offsets.len(), 4);

        // Particle 0 and 1 are within 0.5 of each other -- should be mutual neighbors.
        let n0: Vec<u32> = indices[offsets[0] as usize..offsets[1] as usize].to_vec();
        assert!(n0.contains(&0));
        assert!(n0.contains(&1));

        let n1: Vec<u32> = indices[offsets[1] as usize..offsets[2] as usize].to_vec();
        assert!(n1.contains(&0));
        assert!(n1.contains(&1));

        // Particle 2 is far away -- only self.
        let n2: Vec<u32> = indices[offsets[2] as usize..offsets[3] as usize].to_vec();
        assert_eq!(n2.len(), 1);
        assert!(n2.contains(&2));
    }

    #[test]
    fn f32_support() {
        // Verify it works with f32 as well.
        let positions: Vec<Vec3<f32>> = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.3, 0.4, 0.0),
            Vec3::new(5.0, 5.0, 5.0),
        ];
        let radius = 1.0_f32;
        let mut grid = UniformGrid::<f32>::new(radius);
        grid.build(&positions);

        let mut result = Vec::new();
        grid.query_radius(&positions, positions[0], radius, &mut result);

        // Particle 0 and 1 are within 0.5 of each other.
        assert!(result.contains(&0));
        assert!(result.contains(&1));
        assert!(!result.contains(&2));
    }

    #[test]
    fn negative_coordinates() {
        // Particles with negative coordinates should work correctly.
        let positions = vec![
            Vec3::new(-1.0_f64, -1.0, -1.0),
            Vec3::new(-0.5, -1.0, -1.0),
            Vec3::new(100.0, 100.0, 100.0),
        ];
        let radius = 1.0;
        let mut grid = UniformGrid::new(radius);
        grid.build(&positions);

        let mut result = Vec::new();
        grid.query_radius(&positions, positions[0], radius, &mut result);
        assert!(result.contains(&0));
        assert!(result.contains(&1));
        assert!(!result.contains(&2));
    }

    #[test]
    fn rebuild_reuses_grid() {
        // Build, then rebuild with different data -- should not crash or leak.
        let mut grid = UniformGrid::new(1.0_f64);

        let p1 = random_particles(100, 10.0, 1);
        grid.build(&p1);

        let p2 = random_particles(500, 10.0, 2);
        grid.build(&p2);

        let mut result = Vec::new();
        grid.query_radius(&p2, p2[0], 1.0, &mut result);
        assert!(!result.is_empty());
    }
}
