#[cfg(feature = "parallel")]
use rayon::prelude::*;

use scifluid_core::{
    ConservedQuantities, Float, SmoothingKernel, Solver, SpatialIndex, Vec3,
};
use scifluid_spatial::UniformGrid;

use crate::state::{SphConfig, SphState};

/// Weakly Compressible SPH solver.
///
/// Uses Tait equation of state, Monaghan artificial viscosity,
/// XSPH position correction, and Akinci boundary handling.
pub struct WcsphSolver<T: Float, K: SmoothingKernel<T>> {
    config: SphConfig<T>,
    kernel: K,
    spatial: UniformGrid<T>,

    // Scratch buffers (reused across steps to avoid allocation)
    all_positions: Vec<Vec3<T>>,
    neighbor_offsets: Vec<u32>,
    neighbor_indices: Vec<u32>,
}

impl<T: Float, K: SmoothingKernel<T>> WcsphSolver<T, K> {
    /// Create a WCSPH solver with a specific kernel.
    pub fn with_kernel(config: SphConfig<T>, kernel: K) -> Self {
        let support = config.support_radius();
        Self {
            config,
            kernel,
            spatial: UniformGrid::new(support),
            all_positions: Vec::new(),
            neighbor_offsets: Vec::new(),
            neighbor_indices: Vec::new(),
        }
    }

    /// Compute density for all fluid particles via SPH summation.
    ///
    /// rho_i = sum_j m_j W(r_i - r_j, h) + sum_b psi_b W(r_i - r_b, h)
    fn compute_density(&self, state: &mut SphState<T>) {
        let n = state.fluid_count();
        let h = self.config.smoothing_length;

        let compute_density_i = |i: usize| -> T {
            let pos_i = state.position[i];
            let mut rho = T::ZERO;

            let start = self.neighbor_offsets[i] as usize;
            let end = self.neighbor_offsets[i + 1] as usize;
            for &j_idx in &self.neighbor_indices[start..end] {
                let j = j_idx as usize;
                let r = pos_i - self.all_positions[j];
                let w = self.kernel.w(r, h);
                if j < n {
                    rho += state.mass[j] * w;
                } else {
                    let b = j - n;
                    rho += state.boundary[b].psi * w;
                }
            }

            rho
        };

        #[cfg(feature = "parallel")]
        {
            state.density = (0..n).into_par_iter().map(compute_density_i).collect();
        }
        #[cfg(not(feature = "parallel"))]
        {
            state.density = (0..n).map(compute_density_i).collect();
        }
    }

    /// Compute pressure from density using Tait EOS.
    ///
    /// p_i = B * ((rho_i / rho_0)^gamma - 1)
    fn compute_pressure(&self, state: &mut SphState<T>) {
        let b_coeff = self.config.pressure_coeff();
        let rho_0 = self.config.rho_0;
        let gamma = self.config.gamma;

        let compute_pressure_i = |i: usize| -> T {
            let ratio = state.density[i] / rho_0;
            b_coeff * (ratio.powf(gamma) - T::ONE)
        };

        #[cfg(feature = "parallel")]
        {
            state.pressure = (0..state.fluid_count())
                .into_par_iter()
                .map(compute_pressure_i)
                .collect();
        }
        #[cfg(not(feature = "parallel"))]
        {
            state.pressure = (0..state.fluid_count()).map(compute_pressure_i).collect();
        }
    }

    /// Compute accelerations: pressure force + viscosity + gravity.
    fn compute_accelerations(&self, state: &mut SphState<T>) {
        let n = state.fluid_count();
        let h = self.config.smoothing_length;
        let alpha = self.config.viscosity_alpha;
        let c_s = self.config.speed_of_sound;
        let gravity = self.config.gravity;
        let eta_sq = T::from_f64(0.01) * h * h;

        let compute_accel_i = |i: usize| -> Vec3<T> {
            let pos_i = state.position[i];
            let vel_i = state.velocity[i];
            let rho_i = state.density[i];
            let p_i = state.pressure[i];
            let rho_i_sq = rho_i * rho_i;

            let mut a_pressure = Vec3::<T>::zero();
            let mut a_viscosity = Vec3::<T>::zero();

            let start = self.neighbor_offsets[i] as usize;
            let end = self.neighbor_offsets[i + 1] as usize;

            for &j_idx in &self.neighbor_indices[start..end] {
                let j = j_idx as usize;
                if j == i {
                    continue; // Skip self
                }

                let pos_j = self.all_positions[j];
                let r_ij = pos_i - pos_j;
                let grad_w = self.kernel.grad_w(r_ij, h);

                if j < n {
                    // Fluid-fluid interaction
                    let m_j = state.mass[j];
                    let rho_j = state.density[j];
                    let p_j = state.pressure[j];
                    let vel_j = state.velocity[j];

                    // Symmetric pressure force
                    let rho_j_sq = rho_j * rho_j;
                    a_pressure -= grad_w * (m_j * (p_i / rho_i_sq + p_j / rho_j_sq));

                    // Monaghan artificial viscosity
                    let v_ij = vel_i - vel_j;
                    let dot_vr = v_ij.dot(r_ij);
                    if dot_vr < T::ZERO {
                        let r_sq = r_ij.length_squared() + eta_sq;
                        let mu = h * dot_vr / r_sq;
                        let rho_avg = (rho_i + rho_j) * T::HALF;
                        let pi_ij = -alpha * c_s * mu / rho_avg;
                        a_viscosity -= grad_w * (m_j * pi_ij);
                    }
                } else {
                    // Fluid-boundary interaction (Akinci)
                    let b = j - n;
                    let psi_b = state.boundary[b].psi;

                    a_pressure -= grad_w * (psi_b * T::TWO * p_i / rho_i_sq);
                }
            }

            a_pressure + a_viscosity + gravity
        };

        #[cfg(feature = "parallel")]
        {
            state.acceleration = (0..n).into_par_iter().map(compute_accel_i).collect();
        }
        #[cfg(not(feature = "parallel"))]
        {
            state.acceleration = (0..n).map(compute_accel_i).collect();
        }
    }

    /// Apply XSPH position correction.
    ///
    /// delta_x_i = epsilon * sum_j (m_j / rho_avg) * (v_j - v_i) * W_ij * dt
    fn apply_xsph(&self, state: &mut SphState<T>, dt: T) {
        let epsilon = self.config.xsph_epsilon;
        if epsilon <= T::ZERO {
            return;
        }

        let n = state.fluid_count();
        let h = self.config.smoothing_length;

        let compute_correction_i = |i: usize| -> Vec3<T> {
            let pos_i = state.position[i];
            let vel_i = state.velocity[i];
            let rho_i = state.density[i];

            let mut correction = Vec3::<T>::zero();

            let start = self.neighbor_offsets[i] as usize;
            let end = self.neighbor_offsets[i + 1] as usize;

            for &j_idx in &self.neighbor_indices[start..end] {
                let j = j_idx as usize;
                if j >= n || j == i {
                    continue; // Only fluid-fluid
                }

                let r = pos_i - self.all_positions[j];
                let w = self.kernel.w(r, h);
                let rho_j = state.density[j];
                let rho_avg = (rho_i + rho_j) * T::HALF;
                let vel_j = state.velocity[j];

                correction += (vel_j - vel_i) * (state.mass[j] / rho_avg * w);
            }

            correction
        };

        #[cfg(feature = "parallel")]
        let corrections: Vec<Vec3<T>> = (0..n)
            .into_par_iter()
            .map(compute_correction_i)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let corrections: Vec<Vec3<T>> = (0..n).map(compute_correction_i).collect();

        for i in 0..n {
            state.position[i] += corrections[i] * (epsilon * dt);
        }
    }

    /// Enforce domain boundary by clamping and reflecting velocity.
    fn enforce_domain_boundary(&self, state: &mut SphState<T>) {
        let min = self.config.domain_min;
        let max = self.config.domain_max;
        let damping = T::from_f64(0.5); // velocity damping on wall collision

        for i in 0..state.fluid_count() {
            let pos = &mut state.position[i];
            let vel = &mut state.velocity[i];

            // X boundaries
            if pos.x < min.x {
                pos.x = min.x;
                vel.x = vel.x.abs() * damping;
            } else if pos.x > max.x {
                pos.x = max.x;
                vel.x = -vel.x.abs() * damping;
            }

            // Y boundaries
            if pos.y < min.y {
                pos.y = min.y;
                vel.y = vel.y.abs() * damping;
            } else if pos.y > max.y {
                pos.y = max.y;
                vel.y = -vel.y.abs() * damping;
            }

            // Z boundaries
            if pos.z < min.z {
                pos.z = min.z;
                vel.z = vel.z.abs() * damping;
            } else if pos.z > max.z {
                pos.z = max.z;
                vel.z = -vel.z.abs() * damping;
            }
        }
    }

    /// Build the combined position array (fluid + boundary) and spatial index.
    fn build_spatial_index(&mut self, state: &SphState<T>) {
        let n_fluid = state.fluid_count();
        let n_boundary = state.boundary.len();
        let n_total = n_fluid + n_boundary;

        // Merge fluid + boundary positions into a single array
        self.all_positions.clear();
        self.all_positions.reserve(n_total);
        self.all_positions.extend_from_slice(&state.position);
        for bp in &state.boundary {
            self.all_positions.push(bp.position);
        }

        // Build hash grid
        self.spatial.build(&self.all_positions);

        // Build neighbor lists for fluid particles only
        let support = self.config.support_radius();
        let mut offsets = Vec::with_capacity(n_fluid + 1);
        let mut indices = Vec::new();
        let mut buf = Vec::new();

        offsets.push(0u32);
        for i in 0..n_fluid {
            buf.clear();
            self.spatial
                .query_radius(&self.all_positions, state.position[i], support, &mut buf);
            indices.extend_from_slice(&buf);
            offsets.push(indices.len() as u32);
        }

        self.neighbor_offsets = offsets;
        self.neighbor_indices = indices;
    }
}

impl<T: Float, K: SmoothingKernel<T>> Solver<T> for WcsphSolver<T, K> {
    type Config = SphConfig<T>;
    type State = SphState<T>;

    fn new(_config: Self::Config) -> Self {
        panic!(
            "Use WcsphSolver::with_kernel() instead — the solver requires a kernel instance"
        );
    }

    fn initialize(&mut self, state: &mut Self::State) {
        let n = state.fluid_count();
        // Ensure arrays are properly sized
        state.density.resize(n, T::ZERO);
        state.pressure.resize(n, T::ZERO);
        state.acceleration.resize(n, Vec3::zero());

        // Initial density computation
        self.build_spatial_index(state);
        self.compute_density(state);
    }

    fn step(&mut self, state: &mut Self::State, dt: T) -> T {
        // 1. Build spatial index and neighbor lists
        self.build_spatial_index(state);

        // 2. Compute density
        self.compute_density(state);

        // 3. Compute pressure (Tait EOS)
        self.compute_pressure(state);

        // 4. Compute accelerations (pressure + viscosity + gravity)
        self.compute_accelerations(state);

        // 5. Time integration (Symplectic Euler)
        {
            let n = state.fluid_count();
            #[cfg(feature = "parallel")]
            {
                let updates: Vec<(Vec3<T>, Vec3<T>)> = (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let new_vel = state.velocity[i] + state.acceleration[i] * dt;
                        let new_pos = state.position[i] + new_vel * dt;
                        (new_vel, new_pos)
                    })
                    .collect();
                for (i, (vel, pos)) in updates.into_iter().enumerate() {
                    state.velocity[i] = vel;
                    state.position[i] = pos;
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                for i in 0..n {
                    state.velocity[i] += state.acceleration[i] * dt; // kick
                    state.position[i] += state.velocity[i] * dt; // drift
                }
            }
        }

        // 6. XSPH position correction
        self.apply_xsph(state, dt);

        // 7. Enforce domain boundary
        self.enforce_domain_boundary(state);

        // Update time tracking
        state.time += dt;
        state.step_count += 1;

        dt
    }

    fn compute_cfl_dt(&self, state: &Self::State) -> T {
        let h = self.config.smoothing_length;
        let c_s = self.config.speed_of_sound;
        let cfl = self.config.cfl;

        // Find maximum velocity
        let mut v_max = T::ZERO;
        for v in &state.velocity {
            let v_mag = v.length();
            if v_mag > v_max {
                v_max = v_mag;
            }
        }

        // CFL condition: dt <= CFL * h / (c_s + v_max)
        let dt_cfl = cfl * h / (c_s + v_max);

        // Viscous condition: dt <= 0.25 * h^2 / nu_eff
        // nu_eff ~ alpha * h * c_s (approximate)
        let nu_eff = self.config.viscosity_alpha * h * c_s;
        let dt_visc = if nu_eff > T::ZERO {
            T::from_f64(0.25) * h * h / nu_eff
        } else {
            T::INFINITY
        };

        dt_cfl.min(dt_visc)
    }

    fn conserved_quantities(&self, state: &Self::State) -> ConservedQuantities<T> {
        let n = state.fluid_count();
        let mut total_mass = T::ZERO;
        let mut total_momentum = Vec3::<T>::zero();
        let mut kinetic_energy = T::ZERO;
        let mut potential_energy = T::ZERO;
        let mut max_velocity = T::ZERO;

        for i in 0..n {
            let m = state.mass[i];
            let v = state.velocity[i];
            let v_mag = v.length();

            total_mass += m;
            total_momentum += v * m;
            kinetic_energy += T::HALF * m * v_mag * v_mag;

            // Gravitational potential: mgy (assuming gravity in -y)
            potential_energy += m * (-self.config.gravity.y) * state.position[i].y;

            if v_mag > max_velocity {
                max_velocity = v_mag;
            }
        }

        ConservedQuantities {
            total_mass,
            total_momentum,
            kinetic_energy,
            potential_energy,
            total_energy: kinetic_energy + potential_energy,
            max_velocity,
            active_count: n,
        }
    }

    fn name(&self) -> &'static str {
        "WCSPH"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scifluid_kernels::WendlandC2;

    fn default_config() -> SphConfig<f64> {
        SphConfig {
            rho_0: 1000.0,
            smoothing_length: 0.01,
            particle_spacing: 0.005,
            gamma: 7.0,
            speed_of_sound: 20.0,
            viscosity_alpha: 0.08,
            xsph_epsilon: 0.0, // disable XSPH for simpler tests
            cfl: 0.4,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            domain_min: Vec3::new(-0.1, -0.01, -0.1),
            domain_max: Vec3::new(0.3, 0.3, 0.1),
        }
    }

    fn create_uniform_block(config: &SphConfig<f64>) -> SphState<f64> {
        let mut state = SphState::with_capacity(1000);
        let spacing = config.particle_spacing;
        let mass = config.rho_0 * spacing * spacing * spacing;

        // Small 5x5x5 block
        let n = 5;
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = ix as f64 * spacing;
                    let y = iy as f64 * spacing + 0.05; // offset above floor
                    let z = iz as f64 * spacing;
                    state.add_fluid(Vec3::new(x, y, z), Vec3::zero(), mass);
                }
            }
        }
        state
    }

    #[test]
    fn density_at_rest_near_rho0() {
        let config = default_config();
        let mut state = create_uniform_block(&config);
        let mut solver = WcsphSolver::with_kernel(config.clone(), WendlandC2);

        solver.initialize(&mut state);

        // Interior particles should have density close to rho_0
        // Check a particle near the center of the block
        let center = state.fluid_count() / 2;
        let rho = state.density[center];
        let error = (rho - config.rho_0).abs() / config.rho_0;

        // Allow up to 15% error for a small 5x5x5 block (boundary effects)
        assert!(
            error < 0.15,
            "Center particle density = {}, rho_0 = {}, error = {:.1}%",
            rho,
            config.rho_0,
            error * 100.0
        );
    }

    #[test]
    fn pressure_zero_at_rest_density() {
        let config = default_config();
        let b_coeff = config.pressure_coeff();

        // At rho = rho_0, pressure should be zero
        let p = b_coeff * ((1.0_f64).powf(config.gamma) - 1.0);
        assert!(p.abs() < 1e-10, "Pressure at rest should be zero, got {}", p);
    }

    #[test]
    fn pressure_positive_for_compression() {
        let config = default_config();
        let b_coeff = config.pressure_coeff();

        // Compressed: rho > rho_0
        let rho = 1050.0;
        let p = b_coeff * ((rho / config.rho_0).powf(config.gamma) - 1.0);
        assert!(p > 0.0, "Pressure should be positive for compression");
    }

    #[test]
    fn cfl_dt_positive() {
        let config = default_config();
        let state = create_uniform_block(&config);
        let solver = WcsphSolver::with_kernel(config, WendlandC2);

        let dt = solver.compute_cfl_dt(&state);
        assert!(dt > 0.0, "CFL dt should be positive");
        assert!(dt < 1.0, "CFL dt should be reasonable (< 1s)");
    }

    #[test]
    fn mass_conservation() {
        let config = default_config();
        let mut state = create_uniform_block(&config);
        let mut solver = WcsphSolver::with_kernel(config, WendlandC2);

        solver.initialize(&mut state);

        let mass_0 = solver.conserved_quantities(&state).total_mass;

        // Run 10 steps
        for _ in 0..10 {
            let dt = solver.compute_cfl_dt(&state);
            solver.step(&mut state, dt);
        }

        let mass_1 = solver.conserved_quantities(&state).total_mass;

        let drift = (mass_1 - mass_0).abs() / mass_0;
        assert!(
            drift < 1e-10,
            "Mass drift = {:.2e} (should be < 1e-10)",
            drift
        );
    }

    #[test]
    fn simulation_runs_without_crash() {
        let config = default_config();
        let mut state = create_uniform_block(&config);
        let mut solver = WcsphSolver::with_kernel(config, WendlandC2);

        solver.initialize(&mut state);

        // Run 50 steps
        for _ in 0..50 {
            let dt = solver.compute_cfl_dt(&state);
            solver.step(&mut state, dt);
        }

        // All densities should be finite and positive
        for &rho in &state.density {
            assert!(rho.is_finite(), "Density became non-finite");
            assert!(rho > 0.0, "Density became non-positive");
        }

        // All positions should be finite
        for pos in &state.position {
            assert!(pos.x.is_finite() && pos.y.is_finite() && pos.z.is_finite());
        }
    }

    #[test]
    fn particles_fall_under_gravity() {
        let mut config = default_config();
        config.domain_min = Vec3::new(-1.0, -1.0, -1.0);
        config.domain_max = Vec3::new(1.0, 1.0, 1.0);

        let mut state = SphState::with_capacity(1);
        let spacing = config.particle_spacing;
        let mass = config.rho_0 * spacing * spacing * spacing;

        // Single particle in free fall (no neighbors -> density ~0, but it should still move)
        state.add_fluid(Vec3::new(0.0, 0.5, 0.0), Vec3::zero(), mass);

        let mut solver = WcsphSolver::with_kernel(config, WendlandC2);
        solver.initialize(&mut state);

        let initial_y = state.position[0].y;

        // Run several steps
        for _ in 0..20 {
            let dt = solver.compute_cfl_dt(&state);
            solver.step(&mut state, dt);
        }

        // Particle should have moved downward
        assert!(
            state.position[0].y < initial_y,
            "Particle should fall: initial_y={}, final_y={}",
            initial_y,
            state.position[0].y
        );
    }

    #[test]
    fn boundary_particles_contribute_to_density() {
        let config = default_config();
        let mut state = SphState::with_capacity(1);
        let spacing = config.particle_spacing;
        let mass = config.rho_0 * spacing * spacing * spacing;

        // Single fluid particle
        state.add_fluid(Vec3::new(0.0, 0.005, 0.0), Vec3::zero(), mass);

        // Add a floor of boundary particles
        state.add_boundary_wall(
            Vec3::new(-0.02, 0.0, -0.02),
            Vec3::new(0.02, 0.0, 0.02),
            spacing,
            config.rho_0,
        );

        let mut solver = WcsphSolver::with_kernel(config, WendlandC2);
        solver.initialize(&mut state);

        // Density should be higher than just the self-contribution
        let rho_with_boundary = state.density[0];

        // Compare to particle alone (no boundary)
        let config2 = default_config();
        let mut state2 = SphState::with_capacity(1);
        state2.add_fluid(Vec3::new(0.0, 0.005, 0.0), Vec3::zero(), mass);
        let mut solver2 = WcsphSolver::with_kernel(config2, WendlandC2);
        solver2.initialize(&mut state2);
        let rho_without = state2.density[0];

        assert!(
            rho_with_boundary > rho_without,
            "Boundary should increase density: with={}, without={}",
            rho_with_boundary,
            rho_without
        );
    }

    #[test]
    fn conserved_quantities_correct() {
        let config = default_config();
        let state = create_uniform_block(&config);
        let solver = WcsphSolver::with_kernel(config.clone(), WendlandC2);

        let cq = solver.conserved_quantities(&state);

        // All particles at rest -> KE = 0
        assert!(cq.kinetic_energy.abs() < 1e-10);

        // Total mass should be n * particle_mass
        let spacing = config.particle_spacing;
        let particle_mass = config.rho_0 * spacing * spacing * spacing;
        let expected_mass = particle_mass * state.fluid_count() as f64;
        assert!(
            (cq.total_mass - expected_mass).abs() / expected_mass < 1e-10,
            "Total mass mismatch: {} vs {}",
            cq.total_mass,
            expected_mass
        );
    }
}
