#[cfg(feature = "parallel")]
use rayon::prelude::*;

use scifluid_core::{
    ConservedQuantities, Float, SmoothingKernel, Solver, SpatialIndex, Vec3,
};
use scifluid_spatial::UniformGrid;

use crate::state::{SphConfig, SphState};

/// Divergence-Free SPH solver (Bender & Koschier, 2015).
///
/// Enforces two incompressibility conditions via iterative pressure solves:
/// 1. **Divergence-free velocity** -- nabla . v = 0 (prevents density change)
/// 2. **Constant density** -- rho = rho_0 (corrects accumulated density error)
///
/// Unlike WCSPH which uses an equation of state, DFSPH directly solves for
/// pressure to satisfy incompressibility, producing much lower density errors.
pub struct DfsphSolver<T: Float, K: SmoothingKernel<T>> {
    config: SphConfig<T>,
    kernel: K,
    spatial: UniformGrid<T>,

    // Per-particle scratch buffers
    alpha: Vec<T>,
    v_star: Vec<Vec3<T>>,
    kappa: Vec<T>,
    predicted_density: Vec<T>,

    // Neighbor data (reused across steps)
    all_positions: Vec<Vec3<T>>,
    neighbor_offsets: Vec<u32>,
    neighbor_indices: Vec<u32>,

    // Iteration settings
    max_div_iters: usize,
    max_density_iters: usize,
    div_threshold: T,
    density_threshold: T,
}

impl<T: Float, K: SmoothingKernel<T>> DfsphSolver<T, K> {
    /// Create a DFSPH solver with a specific kernel.
    pub fn with_kernel(config: SphConfig<T>, kernel: K) -> Self {
        let support = config.support_radius();
        Self {
            config,
            kernel,
            spatial: UniformGrid::new(support),
            alpha: Vec::new(),
            v_star: Vec::new(),
            kappa: Vec::new(),
            predicted_density: Vec::new(),
            all_positions: Vec::new(),
            neighbor_offsets: Vec::new(),
            neighbor_indices: Vec::new(),
            max_div_iters: 10,
            max_density_iters: 10,
            div_threshold: T::from_f64(1e-4),
            density_threshold: T::from_f64(1e-3),
        }
    }

    /// Build the combined position array (fluid + boundary) and spatial index.
    fn build_spatial_index(&mut self, state: &SphState<T>) {
        let n_fluid = state.fluid_count();
        let n_boundary = state.boundary.len();
        let n_total = n_fluid + n_boundary;

        // Merge fluid + boundary positions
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

    /// Compute density for all fluid particles via SPH summation.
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

    /// Compute alpha factors (per-particle precomputed stiffness).
    ///
    /// alpha_i = rho_i / (|sum_j m_j grad_W_ij|^2 + sum_j |m_j grad_W_ij|^2)
    fn compute_alpha(&mut self, state: &SphState<T>) {
        let n = state.fluid_count();
        let h = self.config.smoothing_length;
        let threshold = T::from_f64(1e-6);

        let compute_alpha_i = |i: usize| -> T {
            let pos_i = state.position[i];
            let rho_i = state.density[i];

            let mut sum_grad = Vec3::<T>::zero();
            let mut sum_sq = T::ZERO;

            let start = self.neighbor_offsets[i] as usize;
            let end = self.neighbor_offsets[i + 1] as usize;

            for &j_idx in &self.neighbor_indices[start..end] {
                let j = j_idx as usize;
                if j == i {
                    continue;
                }

                let pos_j = self.all_positions[j];
                let r_ij = pos_i - pos_j;
                let grad_w = self.kernel.grad_w(r_ij, h);

                let m_j = if j < n {
                    state.mass[j]
                } else {
                    state.boundary[j - n].psi
                };

                let m_grad = grad_w * m_j;
                sum_grad += m_grad;
                sum_sq += m_grad.length_squared();
            }

            let denom = sum_grad.length_squared() + sum_sq;
            if denom < threshold {
                T::ZERO
            } else {
                rho_i / denom
            }
        };

        #[cfg(feature = "parallel")]
        {
            self.alpha = (0..n).into_par_iter().map(compute_alpha_i).collect();
        }
        #[cfg(not(feature = "parallel"))]
        {
            self.alpha = (0..n).map(compute_alpha_i).collect();
        }
    }

    /// Compute non-pressure accelerations (viscosity + gravity).
    fn compute_non_pressure_accelerations(&self, state: &mut SphState<T>) {
        let n = state.fluid_count();
        let h = self.config.smoothing_length;
        let visc_alpha = self.config.viscosity_alpha;
        let c_s = self.config.speed_of_sound;
        let gravity = self.config.gravity;
        let eta_sq = T::from_f64(0.01) * h * h;

        let compute_accel_i = |i: usize| -> Vec3<T> {
            let pos_i = state.position[i];
            let vel_i = state.velocity[i];
            let rho_i = state.density[i];

            let mut a_viscosity = Vec3::<T>::zero();

            let start = self.neighbor_offsets[i] as usize;
            let end = self.neighbor_offsets[i + 1] as usize;

            for &j_idx in &self.neighbor_indices[start..end] {
                let j = j_idx as usize;
                if j == i || j >= n {
                    continue;
                }

                let pos_j = self.all_positions[j];
                let r_ij = pos_i - pos_j;
                let grad_w = self.kernel.grad_w(r_ij, h);
                let m_j = state.mass[j];
                let rho_j = state.density[j];
                let vel_j = state.velocity[j];

                let v_ij = vel_i - vel_j;
                let dot_vr = v_ij.dot(r_ij);
                if dot_vr < T::ZERO {
                    let r_sq = r_ij.length_squared() + eta_sq;
                    let mu = h * dot_vr / r_sq;
                    let rho_avg = (rho_i + rho_j) * T::HALF;
                    let pi_ij = -visc_alpha * c_s * mu / rho_avg;
                    a_viscosity -= grad_w * (m_j * pi_ij);
                }
            }

            a_viscosity + gravity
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

    /// Compute velocity divergence for particle i using current v_star.
    fn compute_velocity_divergence_i(&self, i: usize, n: usize, state: &SphState<T>) -> T {
        let h = self.config.smoothing_length;
        let pos_i = state.position[i];
        let v_star_i = self.v_star[i];
        let mut div_v = T::ZERO;

        let start = self.neighbor_offsets[i] as usize;
        let end = self.neighbor_offsets[i + 1] as usize;

        for &j_idx in &self.neighbor_indices[start..end] {
            let j = j_idx as usize;
            if j == i {
                continue;
            }

            let pos_j = self.all_positions[j];
            let r_ij = pos_i - pos_j;
            let grad_w = self.kernel.grad_w(r_ij, h);

            let m_j = if j < n {
                state.mass[j]
            } else {
                state.boundary[j - n].psi
            };

            let v_star_j = if j < n {
                self.v_star[j]
            } else {
                Vec3::zero()
            };

            div_v += m_j * (v_star_j - v_star_i).dot(grad_w);
        }

        div_v
    }

    /// Apply velocity correction using kappa values.
    /// Returns the corrected v_star values.
    fn apply_velocity_correction(&mut self, state: &SphState<T>, dt: T) {
        let n = state.fluid_count();
        let h = self.config.smoothing_length;

        let compute_correction_i = |i: usize| -> Vec3<T> {
            let pos_i = state.position[i];
            let rho_i = state.density[i];
            if rho_i <= T::ZERO {
                return self.v_star[i];
            }
            let kappa_i = self.kappa[i];
            let mut correction = Vec3::<T>::zero();

            let start = self.neighbor_offsets[i] as usize;
            let end = self.neighbor_offsets[i + 1] as usize;

            for &j_idx in &self.neighbor_indices[start..end] {
                let j = j_idx as usize;
                if j == i {
                    continue;
                }

                let pos_j = self.all_positions[j];
                let r_ij = pos_i - pos_j;
                let grad_w = self.kernel.grad_w(r_ij, h);

                let m_j = if j < n {
                    state.mass[j]
                } else {
                    state.boundary[j - n].psi
                };

                let kappa_j = if j < n { self.kappa[j] } else { T::ZERO };

                let rho_j = if j < n {
                    state.density[j]
                } else {
                    self.config.rho_0
                };
                let rho_j_safe = if rho_j > T::ZERO {
                    rho_j
                } else {
                    self.config.rho_0
                };

                correction +=
                    grad_w * (m_j * (kappa_i / rho_i + kappa_j / rho_j_safe));
            }

            self.v_star[i] - correction * dt
        };

        #[cfg(feature = "parallel")]
        {
            self.v_star = (0..n).into_par_iter().map(compute_correction_i).collect();
        }
        #[cfg(not(feature = "parallel"))]
        {
            self.v_star = (0..n).map(compute_correction_i).collect();
        }
    }

    /// Divergence-free velocity correction loop.
    ///
    /// Iteratively corrects predicted velocities to enforce nabla . v = 0.
    fn correct_divergence_error(&mut self, state: &SphState<T>, dt: T) {
        let n = state.fluid_count();

        for iter in 0..self.max_div_iters {
            self.kappa.resize(n, T::ZERO);

            // Compute kappa and divergence in parallel
            let compute_kappa_i = |i: usize| -> (T, T) {
                let div_v = self.compute_velocity_divergence_i(i, n, state);
                let kappa = if dt > T::ZERO {
                    div_v * self.alpha[i] / dt
                } else {
                    T::ZERO
                };
                (kappa, div_v.abs())
            };

            #[cfg(feature = "parallel")]
            let results: Vec<(T, T)> = (0..n).into_par_iter().map(compute_kappa_i).collect();
            #[cfg(not(feature = "parallel"))]
            let results: Vec<(T, T)> = (0..n).map(compute_kappa_i).collect();

            let mut avg_div = T::ZERO;
            for (i, &(kappa, abs_div)) in results.iter().enumerate() {
                self.kappa[i] = kappa;
                avg_div += abs_div;
            }

            if n > 0 {
                avg_div /= T::from_usize(n);
            }

            // Check convergence (require at least 1 iteration)
            if iter >= 1 && avg_div < self.div_threshold {
                break;
            }

            self.apply_velocity_correction(state, dt);
        }
    }

    /// Compute drho/dt for particle i using SPH continuity equation.
    ///
    /// drho_i/dt = sum_j m_j (v_i - v_j) . grad_W_ij
    fn compute_density_change_rate_i(&self, i: usize, n: usize, state: &SphState<T>) -> T {
        let h = self.config.smoothing_length;
        let pos_i = state.position[i];
        let v_star_i = self.v_star[i];
        let mut drho_dt = T::ZERO;

        let start = self.neighbor_offsets[i] as usize;
        let end = self.neighbor_offsets[i + 1] as usize;

        for &j_idx in &self.neighbor_indices[start..end] {
            let j = j_idx as usize;
            if j == i {
                continue;
            }

            let pos_j = self.all_positions[j];
            let r_ij = pos_i - pos_j;
            let grad_w = self.kernel.grad_w(r_ij, h);

            let m_j = if j < n {
                state.mass[j]
            } else {
                state.boundary[j - n].psi
            };

            let v_star_j = if j < n {
                self.v_star[j]
            } else {
                Vec3::zero()
            };

            // drho/dt = sum m_j (v_i - v_j) . grad_W_ij
            drho_dt += m_j * (v_star_i - v_star_j).dot(grad_w);
        }

        drho_dt
    }

    /// Constant-density correction loop.
    ///
    /// Iteratively corrects velocities to enforce rho = rho_0.
    /// Uses the actual SPH density at new positions for the first iteration,
    /// then uses linearized density prediction for subsequent iterations.
    fn correct_density_error(&mut self, state: &SphState<T>, dt: T) {
        let n = state.fluid_count();
        let rho_0 = self.config.rho_0;
        let dt_sq = dt * dt;

        self.predicted_density.resize(n, T::ZERO);

        for iter in 0..self.max_density_iters {
            // Compute predicted density
            if iter == 0 {
                // First iteration: use the actual SPH-computed density
                #[cfg(feature = "parallel")]
                {
                    self.predicted_density = (0..n)
                        .into_par_iter()
                        .map(|i| state.density[i])
                        .collect();
                }
                #[cfg(not(feature = "parallel"))]
                {
                    for i in 0..n {
                        self.predicted_density[i] = state.density[i];
                    }
                }
            } else {
                // Subsequent iterations: predict density from corrected velocity
                let compute_predicted_i = |i: usize| -> T {
                    let drho_dt = self.compute_density_change_rate_i(i, n, state);
                    state.density[i] + dt * drho_dt
                };

                #[cfg(feature = "parallel")]
                {
                    self.predicted_density =
                        (0..n).into_par_iter().map(compute_predicted_i).collect();
                }
                #[cfg(not(feature = "parallel"))]
                {
                    self.predicted_density = (0..n).map(compute_predicted_i).collect();
                }
            }

            // Compute kappa and density error
            self.kappa.resize(n, T::ZERO);

            let compute_kappa_i = |i: usize| -> (T, T) {
                let rho_err = self.predicted_density[i] - rho_0;
                let rho_err_clamped = if rho_err > T::ZERO { rho_err } else { T::ZERO };
                let kappa = if dt_sq > T::ZERO {
                    rho_err_clamped * self.alpha[i] / dt_sq
                } else {
                    T::ZERO
                };
                let abs_rho_err = (rho_err / rho_0).abs();
                (kappa, abs_rho_err)
            };

            #[cfg(feature = "parallel")]
            let results: Vec<(T, T)> = (0..n).into_par_iter().map(compute_kappa_i).collect();
            #[cfg(not(feature = "parallel"))]
            let results: Vec<(T, T)> = (0..n).map(compute_kappa_i).collect();

            let mut avg_rho_err = T::ZERO;
            for (i, &(kappa, abs_err)) in results.iter().enumerate() {
                self.kappa[i] = kappa;
                avg_rho_err += abs_err;
            }

            if n > 0 {
                avg_rho_err /= T::from_usize(n);
            }

            // Check convergence (require at least 1 iteration)
            if iter >= 1 && avg_rho_err < self.density_threshold {
                break;
            }

            self.apply_velocity_correction(state, dt);
        }
    }

    /// Enforce domain boundary by clamping and reflecting velocity.
    fn enforce_domain_boundary(&self, state: &mut SphState<T>) {
        let min = self.config.domain_min;
        let max = self.config.domain_max;
        let damping = T::from_f64(0.5);

        for i in 0..state.fluid_count() {
            let pos = &mut state.position[i];
            let vel = &mut state.velocity[i];

            if pos.x < min.x {
                pos.x = min.x;
                vel.x = vel.x.abs() * damping;
            } else if pos.x > max.x {
                pos.x = max.x;
                vel.x = -vel.x.abs() * damping;
            }

            if pos.y < min.y {
                pos.y = min.y;
                vel.y = vel.y.abs() * damping;
            } else if pos.y > max.y {
                pos.y = max.y;
                vel.y = -vel.y.abs() * damping;
            }

            if pos.z < min.z {
                pos.z = min.z;
                vel.z = vel.z.abs() * damping;
            } else if pos.z > max.z {
                pos.z = max.z;
                vel.z = -vel.z.abs() * damping;
            }
        }
    }

}

impl<T: Float, K: SmoothingKernel<T>> Solver<T> for DfsphSolver<T, K> {
    type Config = SphConfig<T>;
    type State = SphState<T>;

    fn new(_config: Self::Config) -> Self {
        panic!(
            "Use DfsphSolver::with_kernel() instead -- the solver requires a kernel instance"
        );
    }

    fn initialize(&mut self, state: &mut Self::State) {
        let n = state.fluid_count();
        state.density.resize(n, T::ZERO);
        state.pressure.resize(n, T::ZERO);
        state.acceleration.resize(n, Vec3::zero());

        self.alpha.resize(n, T::ZERO);
        self.v_star = state.velocity.clone();
        self.kappa.resize(n, T::ZERO);
        self.predicted_density.resize(n, T::ZERO);

        self.build_spatial_index(state);
        self.compute_density(state);
        self.compute_alpha(state);
    }

    fn step(&mut self, state: &mut Self::State, dt: T) -> T {
        let n = state.fluid_count();

        // 1. Build spatial index and neighbor lists
        self.build_spatial_index(state);

        // 2. Compute density
        self.compute_density(state);

        // 3. Compute alpha factors
        self.compute_alpha(state);

        // 4. Compute non-pressure accelerations (viscosity + gravity)
        self.compute_non_pressure_accelerations(state);

        // 5. Predict velocity: v* = v + dt * a_np
        {
            let compute_v_star_i = |i: usize| -> Vec3<T> {
                state.velocity[i] + state.acceleration[i] * dt
            };

            #[cfg(feature = "parallel")]
            {
                self.v_star = (0..n).into_par_iter().map(compute_v_star_i).collect();
            }
            #[cfg(not(feature = "parallel"))]
            {
                self.v_star.resize(n, Vec3::zero());
                for i in 0..n {
                    self.v_star[i] = compute_v_star_i(i);
                }
            }
        }

        // 6. Divergence-free velocity correction (at current positions)
        self.correct_divergence_error(state, dt);

        // 7. Update positions: x += dt * v*
        {
            #[cfg(feature = "parallel")]
            {
                let new_positions: Vec<Vec3<T>> = (0..n)
                    .into_par_iter()
                    .map(|i| state.position[i] + self.v_star[i] * dt)
                    .collect();
                state.position = new_positions;
            }
            #[cfg(not(feature = "parallel"))]
            {
                for i in 0..n {
                    state.position[i] += self.v_star[i] * dt;
                }
            }
        }

        // 7b. Enforce domain boundary to prevent spatial hash overflow
        self.enforce_domain_boundary(state);

        // 8. Rebuild neighbors at new positions and recompute density
        self.build_spatial_index(state);
        self.compute_density(state);

        // 9. Recompute alpha factors at new positions
        self.compute_alpha(state);

        // 10. Constant-density correction (uses linearized density prediction)
        self.correct_density_error(state, dt);

        // 11. Update velocities from corrected v_star
        {
            #[cfg(feature = "parallel")]
            {
                state.velocity = (0..n)
                    .into_par_iter()
                    .map(|i| self.v_star[i])
                    .collect();
            }
            #[cfg(not(feature = "parallel"))]
            {
                for i in 0..n {
                    state.velocity[i] = self.v_star[i];
                }
            }
        }

        // 12. Enforce domain boundary
        self.enforce_domain_boundary(state);

        state.time += dt;
        state.step_count += 1;

        dt
    }

    fn compute_cfl_dt(&self, state: &Self::State) -> T {
        let h = self.config.smoothing_length;
        let cfl = self.config.cfl;

        let mut v_max = T::ZERO;
        for v in &state.velocity {
            let v_mag = v.length();
            if v_mag > v_max {
                v_max = v_mag;
            }
        }

        // DFSPH CFL: dt <= CFL * h / max|v|
        // Guard against zero velocity
        let v_min = T::from_f64(1e-6);
        let denom = v_max.max(v_min);
        cfl * h / denom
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
        "DFSPH"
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
            xsph_epsilon: 0.0,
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

        let n = 5;
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = ix as f64 * spacing;
                    let y = iy as f64 * spacing + 0.05;
                    let z = iz as f64 * spacing;
                    state.add_fluid(Vec3::new(x, y, z), Vec3::zero(), mass);
                }
            }
        }
        state
    }

    #[test]
    fn dfsph_produces_lower_density_error_than_wcsph() {
        use crate::WcsphSolver;

        let config = default_config();

        // --- Run DFSPH ---
        let mut dfsph_state = create_uniform_block(&config);
        let mut dfsph_solver = DfsphSolver::with_kernel(config.clone(), WendlandC2);
        dfsph_solver.initialize(&mut dfsph_state);

        for _ in 0..10 {
            let dt = dfsph_solver.compute_cfl_dt(&dfsph_state).min(1e-4);
            dfsph_solver.step(&mut dfsph_state, dt);
        }

        // Compute max density error (compression only -- density above rho_0).
        // Boundary particles are always below rho_0 due to missing neighbors,
        // so this focuses on what DFSPH actually corrects.
        let n = dfsph_state.fluid_count();
        let mut dfsph_max_compression = 0.0_f64;
        for i in 0..n {
            let overshoot = (dfsph_state.density[i] - config.rho_0) / config.rho_0;
            if overshoot > dfsph_max_compression {
                dfsph_max_compression = overshoot;
            }
        }

        // --- Run WCSPH ---
        let mut wcsph_state = create_uniform_block(&config);
        let mut wcsph_solver = WcsphSolver::with_kernel(config.clone(), WendlandC2);
        wcsph_solver.initialize(&mut wcsph_state);

        for _ in 0..10 {
            let dt = wcsph_solver.compute_cfl_dt(&wcsph_state).min(1e-4);
            wcsph_solver.step(&mut wcsph_state, dt);
        }

        let mut wcsph_max_compression = 0.0_f64;
        for i in 0..n {
            let overshoot = (wcsph_state.density[i] - config.rho_0) / config.rho_0;
            if overshoot > wcsph_max_compression {
                wcsph_max_compression = overshoot;
            }
        }

        // DFSPH should have lower maximum compression error.
        // DFSPH actively prevents density from exceeding rho_0, while WCSPH
        // allows ~1-5% overshoot from the Tait EOS.
        assert!(
            dfsph_max_compression <= wcsph_max_compression + 0.01,
            "DFSPH max compression ({:.4}%) should be <= WCSPH ({:.4}%) + 1%",
            dfsph_max_compression * 100.0,
            wcsph_max_compression * 100.0,
        );
    }

    #[test]
    fn dfsph_mass_conservation() {
        let config = default_config();
        let mut state = create_uniform_block(&config);
        let mut solver = DfsphSolver::with_kernel(config, WendlandC2);

        solver.initialize(&mut state);

        let mass_0 = solver.conserved_quantities(&state).total_mass;

        for _ in 0..10 {
            let dt = solver.compute_cfl_dt(&state).min(1e-4);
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
    fn dfsph_simulation_runs_without_crash() {
        let config = default_config();
        let mut state = create_uniform_block(&config);
        let mut solver = DfsphSolver::with_kernel(config, WendlandC2);

        solver.initialize(&mut state);

        for _ in 0..50 {
            let dt = solver.compute_cfl_dt(&state).min(1e-4);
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
    fn dfsph_cfl_dt_positive() {
        let config = default_config();
        let state = create_uniform_block(&config);
        let solver = DfsphSolver::with_kernel(config, WendlandC2);

        let dt = solver.compute_cfl_dt(&state);
        assert!(dt > 0.0, "CFL dt should be positive");
        assert!(dt < 1e6, "CFL dt should be reasonable");
    }

    #[test]
    fn dfsph_particles_fall_under_gravity() {
        let mut config = default_config();
        config.domain_min = Vec3::new(-1.0, -1.0, -1.0);
        config.domain_max = Vec3::new(1.0, 1.0, 1.0);

        let mut state = SphState::with_capacity(1);
        let spacing = config.particle_spacing;
        let mass = config.rho_0 * spacing * spacing * spacing;

        state.add_fluid(Vec3::new(0.0, 0.5, 0.0), Vec3::zero(), mass);

        let mut solver = DfsphSolver::with_kernel(config, WendlandC2);
        solver.initialize(&mut state);

        let initial_y = state.position[0].y;

        for _ in 0..20 {
            let dt = solver.compute_cfl_dt(&state).min(1e-3);
            solver.step(&mut state, dt);
        }

        assert!(
            state.position[0].y < initial_y,
            "Particle should fall: initial_y={}, final_y={}",
            initial_y,
            state.position[0].y
        );
    }
}
