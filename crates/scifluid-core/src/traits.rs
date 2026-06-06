use crate::{Float, Mat3, Vec3};

/// Conserved quantities tracked by the solver for validation.
#[derive(Clone, Debug)]
pub struct ConservedQuantities<T: Float> {
    /// Total mass in the system.
    pub total_mass: T,
    /// Total linear momentum (vector).
    pub total_momentum: Vec3<T>,
    /// Total kinetic energy.
    pub kinetic_energy: T,
    /// Total potential energy (e.g., gravitational, elastic).
    pub potential_energy: T,
    /// Total energy (kinetic + potential).
    pub total_energy: T,
    /// Maximum velocity magnitude (for CFL).
    pub max_velocity: T,
    /// Number of active particles/cells.
    pub active_count: usize,
}

/// A smoothing kernel for SPH interpolation.
///
/// All methods take the displacement vector `r = x_i - x_j` and the
/// smoothing length `h`. The kernel must be normalized, symmetric,
/// and compactly supported within `support_radius() * h`.
pub trait SmoothingKernel<T: Float>: Send + Sync {
    /// Kernel value W(r, h).
    fn w(&self, r: Vec3<T>, h: T) -> T;

    /// Gradient of the kernel: grad W(r, h).
    /// Returns a Vec3 pointing from j toward i.
    /// When |r| = 0, returns Vec3::zero().
    fn grad_w(&self, r: Vec3<T>, h: T) -> Vec3<T>;

    /// Laplacian of the kernel: lap W(r, h).
    fn lap_w(&self, r: Vec3<T>, h: T) -> T;

    /// Support radius factor: kernel is zero for |r| > support_radius() * h.
    fn support_radius(&self) -> T;

    /// Human-readable kernel name.
    fn name(&self) -> &'static str;
}

/// Trait for spatial acceleration structures (neighbor search).
///
/// Built from a set of positions, then queried for neighbors within a radius.
/// The structure is rebuilt every time step (no incremental updates).
pub trait SpatialIndex<T: Float>: Send + Sync {
    /// Build the spatial index from a set of positions.
    fn build(&mut self, positions: &[Vec3<T>]);

    /// Find all particle indices within `radius` of `query` point.
    /// Results are appended to `result` (caller clears if needed).
    fn query_radius(
        &self,
        positions: &[Vec3<T>],
        query: Vec3<T>,
        radius: T,
        result: &mut Vec<u32>,
    );

    /// Build neighbor lists for all particles simultaneously.
    /// Returns (offsets, indices) in CSR format:
    ///   neighbors of particle p = indices[offsets[p]..offsets[p+1]]
    fn build_neighbor_lists(
        &self,
        positions: &[Vec3<T>],
        radius: T,
    ) -> (Vec<u32>, Vec<u32>) {
        let n = positions.len();
        let mut offsets = Vec::with_capacity(n + 1);
        let mut indices = Vec::new();
        let mut buf = Vec::new();

        offsets.push(0);
        for p in 0..n {
            buf.clear();
            self.query_radius(positions, positions[p], radius, &mut buf);
            indices.extend_from_slice(&buf);
            offsets.push(indices.len() as u32);
        }
        (offsets, indices)
    }
}

/// A time integration scheme for ODEs of the form dx/dt = f(x, t).
///
/// The integrator is stateless; it operates on caller-provided state arrays.
pub trait TimeIntegrator<T: Float>: Send + Sync {
    /// Advance the state by one time step.
    fn integrate(
        &self,
        positions: &mut [Vec3<T>],
        velocities: &mut [Vec3<T>],
        accelerations: &[Vec3<T>],
        dt: T,
    );

    /// Order of accuracy of this integrator.
    fn order(&self) -> u32;

    /// Whether the integrator is symplectic (preserves phase-space volume).
    fn is_symplectic(&self) -> bool;

    /// Human-readable name.
    fn name(&self) -> &'static str;
}

/// A physics solver that advances state forward in time.
///
/// Generic over Float type `T` with associated types for configuration
/// and state, allowing solvers to define their own data layouts.
pub trait Solver<T: Float> {
    /// Solver-specific configuration.
    type Config;

    /// Solver-specific state (particle arrays, grid data, etc.).
    type State;

    /// Create a new solver instance from configuration.
    fn new(config: Self::Config) -> Self;

    /// Initialize the solver state.
    fn initialize(&mut self, state: &mut Self::State);

    /// Advance the simulation by one time step of size `dt`.
    /// Returns the actual dt used (may be smaller if adaptive stepping).
    fn step(&mut self, state: &mut Self::State, dt: T) -> T;

    /// Compute the CFL-limited time step from the current state.
    fn compute_cfl_dt(&self, state: &Self::State) -> T;

    /// Compute conserved quantities for validation and diagnostics.
    fn conserved_quantities(&self, state: &Self::State) -> ConservedQuantities<T>;

    /// Human-readable solver name.
    fn name(&self) -> &'static str;

    /// Run the solver for a given total time, using adaptive CFL stepping.
    /// Returns the number of steps taken.
    fn run(&mut self, state: &mut Self::State, total_time: T) -> usize {
        let mut t = T::ZERO;
        let mut steps = 0;
        while t < total_time {
            let dt_cfl = self.compute_cfl_dt(state);
            let dt = dt_cfl.min(total_time - t);
            let dt_actual = self.step(state, dt);
            t += dt_actual;
            steps += 1;
        }
        steps
    }
}

/// A constitutive model that maps deformation gradient F to stress.
///
/// For MPM material models (Neo-Hookean, snow, Drucker-Prager, etc.).
pub trait ConstitutiveModel<T: Float>: Send + Sync + Clone {
    /// Compute the first Piola-Kirchhoff stress P from deformation gradient F.
    fn stress(&self, f: &Mat3<T>) -> Mat3<T>;

    /// Apply return mapping: project F back onto the yield surface.
    /// For elastic materials, returns F unchanged.
    fn return_mapping(&mut self, f: Mat3<T>) -> Mat3<T>;

    /// Strain energy density Psi(F).
    fn energy_density(&self, f: &Mat3<T>) -> T;

    /// Elastic wave speed for CFL computation.
    fn wave_speed(&self, density: T) -> T;

    /// Human-readable material name.
    fn name(&self) -> &'static str;
}

/// Axis-aligned bounding box.
#[derive(Clone, Copy, Debug)]
pub struct BoundingBox3<T: Float> {
    pub min: Vec3<T>,
    pub max: Vec3<T>,
}

impl<T: Float> BoundingBox3<T> {
    pub fn new(min: Vec3<T>, max: Vec3<T>) -> Self {
        Self { min, max }
    }

    pub fn size(&self) -> Vec3<T> {
        self.max - self.min
    }

    pub fn center(&self) -> Vec3<T> {
        self.min.lerp(self.max, T::HALF)
    }

    pub fn contains(&self, point: Vec3<T>) -> bool {
        point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
            && point.z >= self.min.z
            && point.z <= self.max.z
    }

    /// Expand the bounding box to include a point.
    pub fn expand(&mut self, point: Vec3<T>) {
        self.min = self.min.component_min(point);
        self.max = self.max.component_max(point);
    }
}
