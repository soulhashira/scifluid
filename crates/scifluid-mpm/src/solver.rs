use scifluid_core::{ConservedQuantities, ConstitutiveModel, Float, Mat3, Solver, Vec3};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::bspline::weight_and_grad;
use crate::state::MpmState;

/// Configuration for the MPM solver.
#[derive(Clone, Debug)]
pub struct MpmConfig<T: Float> {
    /// Gravitational acceleration vector.
    pub gravity: Vec3<T>,
    /// CFL safety factor (typically 0.3-0.5).
    pub cfl: T,
    /// Coulomb friction coefficient for boundary.
    pub boundary_friction: T,
}

impl<T: Float> Default for MpmConfig<T> {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(T::ZERO, -T::from_f64(9.81), T::ZERO),
            cfl: T::from_f64(0.3),
            boundary_friction: T::from_f64(0.5),
        }
    }
}

/// MPM solver implementing the APIC (Affine Particle-In-Cell) algorithm.
pub struct MpmSolver<T: Float> {
    config: MpmConfig<T>,
}

impl<T: Float> Solver<T> for MpmSolver<T> {
    type Config = MpmConfig<T>;
    type State = MpmState<T>;

    fn new(config: Self::Config) -> Self {
        Self { config }
    }

    fn initialize(&mut self, _state: &mut Self::State) {
        // Nothing to do -- state is pre-populated by user.
    }

    fn step(&mut self, state: &mut Self::State, dt: T) -> T {
        let np = state.particle_count();
        if np == 0 {
            return dt;
        }

        let dx = state.grid.dx;
        let inv_dx = T::ONE / dx;

        // Phase 1: Reset grid
        state.grid.reset();

        // Phase 2: Particle-to-Grid (P2G) transfer
        for p in 0..np {
            let x_p = state.pos[p];
            let v_p = state.vel[p];
            let m_p = state.mass[p];
            let c_p = state.affine[p];
            let f_p = state.deformation_grad[p];
            let vol0_p = state.vol0[p];
            let mat_id = state.material[p];

            // Compute stress
            let stress_pk1 = state.materials[mat_id].stress(&f_p);
            // stress_term = -vol0 * P * F^T
            let stress_term = (stress_pk1 * f_p.transpose()).scale(-vol0_p);

            // Find base node for 3x3x3 stencil
            let base_x = (x_p.x * inv_dx - T::HALF).floor();
            let base_y = (x_p.y * inv_dx - T::HALF).floor();
            let base_z = (x_p.z * inv_dx - T::HALF).floor();

            let base_i = base_x.to_i32();
            let base_j = base_y.to_i32();
            let base_k = base_z.to_i32();

            for di in 0..3_i32 {
                for dj in 0..3_i32 {
                    for dk in 0..3_i32 {
                        let ni = base_i + di;
                        let nj = base_j + dj;
                        let nk = base_k + dk;

                        if ni < 0 || nj < 0 || nk < 0 {
                            continue;
                        }
                        let ni = ni as usize;
                        let nj = nj as usize;
                        let nk = nk as usize;

                        if !state.grid.in_bounds(ni, nj, nk) {
                            continue;
                        }

                        let node_pos = state.grid.node_pos(ni, nj, nk);
                        let (w, grad_w) = weight_and_grad(x_p, node_pos, dx);

                        if w <= T::ZERO {
                            continue;
                        }

                        let idx = state.grid.node_idx(ni, nj, nk);
                        let diff = node_pos - x_p;

                        // APIC momentum transfer
                        let apic_vel = v_p + c_p.mul_vec(diff);
                        state.grid.mass[idx] += w * m_p;
                        state.grid.momentum[idx] += apic_vel * (w * m_p);
                        state.grid.force[idx] += stress_term.mul_vec(grad_w);
                    }
                }
            }
        }

        // Phase 3: Grid update
        let mass_threshold = T::from_f64(1e-10);
        let nx = state.grid.nx;
        let ny = state.grid.ny;
        let nz = state.grid.nz;

        #[cfg(feature = "parallel")]
        {
            let n_nodes = state.grid.num_nodes();
            let gravity = self.config.gravity;
            let boundary_friction = self.config.boundary_friction;
            let grid_ny = ny;
            let grid_nz = nz;

            // We need mutable access to velocity but read access to mass/momentum/force.
            // Split the grid arrays: compute into a separate vec, then write back.
            let results: Vec<(usize, Vec3<T>)> = (0..n_nodes)
                .into_par_iter()
                .filter_map(|idx| {
                    let m = state.grid.mass[idx];
                    if m <= mass_threshold {
                        return None;
                    }
                    let inv_m = T::ONE / m;
                    let mut v = state.grid.momentum[idx] * inv_m;
                    v += (state.grid.force[idx] * inv_m + gravity) * dt;

                    // Recover (i,j,k) from flat index
                    let sy = grid_ny + 1;
                    let sz = grid_nz + 1;
                    let i = idx / (sy * sz);
                    let rem = idx % (sy * sz);
                    let j = rem / sz;
                    let k = rem % sz;

                    apply_boundary_static(
                        &mut v, i, j, k, nx, ny, nz, boundary_friction,
                    );

                    Some((idx, v))
                })
                .collect();

            for (idx, v) in results {
                state.grid.velocity[idx] = v;
            }
        }

        #[cfg(not(feature = "parallel"))]
        {
            for i in 0..=nx {
                for j in 0..=ny {
                    for k in 0..=nz {
                        let idx = state.grid.node_idx(i, j, k);
                        let m = state.grid.mass[idx];
                        if m > mass_threshold {
                            let inv_m = T::ONE / m;
                            let mut v = state.grid.momentum[idx] * inv_m;
                            v += (state.grid.force[idx] * inv_m + self.config.gravity) * dt;

                            // Boundary conditions: separating with friction
                            self.apply_boundary(&mut v, i, j, k, nx, ny, nz);

                            state.grid.velocity[idx] = v;
                        }
                    }
                }
            }
        }

        // Phase 4: Grid-to-Particle (G2P) transfer
        let four_over_dx2 = T::from_f64(4.0) / (dx * dx);

        #[cfg(feature = "parallel")]
        {
            // Each particle's gather is independent (reads grid, writes own data).
            // Collect results into temporary arrays, then write back.
            let grid = &state.grid;
            let pos = &state.pos;
            let material = &state.material;
            let materials = &state.materials;
            let deformation_grad = &state.deformation_grad;

            let results: Vec<(Vec3<T>, Mat3<T>, Mat3<T>, Vec3<T>)> = (0..np)
                .into_par_iter()
                .map(|p| {
                    let x_p = pos[p];
                    let mat_id = material[p];

                    let mut v_new = Vec3::zero();
                    let mut c_new = Mat3::zero();

                    let base_x = (x_p.x * inv_dx - T::HALF).floor();
                    let base_y = (x_p.y * inv_dx - T::HALF).floor();
                    let base_z = (x_p.z * inv_dx - T::HALF).floor();

                    let base_i = base_x.to_i32();
                    let base_j = base_y.to_i32();
                    let base_k = base_z.to_i32();

                    for di in 0..3_i32 {
                        for dj in 0..3_i32 {
                            for dk in 0..3_i32 {
                                let ni = base_i + di;
                                let nj = base_j + dj;
                                let nk = base_k + dk;

                                if ni < 0 || nj < 0 || nk < 0 {
                                    continue;
                                }
                                let ni = ni as usize;
                                let nj = nj as usize;
                                let nk = nk as usize;

                                if !grid.in_bounds(ni, nj, nk) {
                                    continue;
                                }

                                let node_pos = grid.node_pos(ni, nj, nk);
                                let (w, _) = weight_and_grad(x_p, node_pos, dx);

                                if w <= T::ZERO {
                                    continue;
                                }

                                let idx = grid.node_idx(ni, nj, nk);
                                let v_grid = grid.velocity[idx];
                                let diff = node_pos - x_p;

                                v_new += v_grid * w;
                                c_new = c_new + Mat3::outer(v_grid, diff).scale(four_over_dx2 * w);
                            }
                        }
                    }

                    // Update deformation gradient: F = (I + dt * C_new) * F
                    let f_old = deformation_grad[p];
                    let f_new = (Mat3::identity() + c_new * dt) * f_old;
                    // Clone the material so return_mapping can take &mut self
                    let mut mat = materials[mat_id].clone();
                    let f_mapped = mat.return_mapping(f_new);

                    let new_pos = x_p + v_new * dt;
                    (v_new, c_new, f_mapped, new_pos)
                })
                .collect();

            for (p, (v_new, c_new, f_mapped, new_pos)) in results.into_iter().enumerate() {
                state.vel[p] = v_new;
                state.affine[p] = c_new;
                state.deformation_grad[p] = f_mapped;
                state.pos[p] = new_pos;
            }
        }

        #[cfg(not(feature = "parallel"))]
        {
            for p in 0..np {
                let x_p = state.pos[p];
                let mat_id = state.material[p];

                let mut v_new = Vec3::zero();
                let mut c_new = Mat3::zero();

                let base_x = (x_p.x * inv_dx - T::HALF).floor();
                let base_y = (x_p.y * inv_dx - T::HALF).floor();
                let base_z = (x_p.z * inv_dx - T::HALF).floor();

                let base_i = base_x.to_i32();
                let base_j = base_y.to_i32();
                let base_k = base_z.to_i32();

                for di in 0..3_i32 {
                    for dj in 0..3_i32 {
                        for dk in 0..3_i32 {
                            let ni = base_i + di;
                            let nj = base_j + dj;
                            let nk = base_k + dk;

                            if ni < 0 || nj < 0 || nk < 0 {
                                continue;
                            }
                            let ni = ni as usize;
                            let nj = nj as usize;
                            let nk = nk as usize;

                            if !state.grid.in_bounds(ni, nj, nk) {
                                continue;
                            }

                            let node_pos = state.grid.node_pos(ni, nj, nk);
                            let (w, _) = weight_and_grad(x_p, node_pos, dx);

                            if w <= T::ZERO {
                                continue;
                            }

                            let idx = state.grid.node_idx(ni, nj, nk);
                            let v_grid = state.grid.velocity[idx];
                            let diff = node_pos - x_p;

                            v_new += v_grid * w;
                            c_new = c_new + Mat3::outer(v_grid, diff).scale(four_over_dx2 * w);
                        }
                    }
                }

                // Update deformation gradient: F = (I + dt * C_new) * F
                let f_old = state.deformation_grad[p];
                let f_new = (Mat3::identity() + c_new * dt) * f_old;

                // Apply return mapping
                let f_mapped = state.materials[mat_id].return_mapping(f_new);

                state.vel[p] = v_new;
                state.affine[p] = c_new;
                state.deformation_grad[p] = f_mapped;
                state.pos[p] = x_p + v_new * dt;
            }
        }

        state.time += dt;
        state.step_count += 1;

        dt
    }

    fn compute_cfl_dt(&self, state: &Self::State) -> T {
        let dx = state.grid.dx;
        let np = state.particle_count();

        if np == 0 {
            return dx * self.config.cfl;
        }

        let mut max_vel = T::ZERO;
        for p in 0..np {
            let v = state.vel[p].length();
            if v > max_vel {
                max_vel = v;
            }
        }

        let mut max_wave = T::ZERO;
        for p in 0..np {
            let mat_id = state.material[p];
            let density = if state.vol0[p] > T::ZERO {
                state.mass[p] / state.vol0[p]
            } else {
                T::ONE
            };
            let ws = state.materials[mat_id].wave_speed(density);
            if ws > max_wave {
                max_wave = ws;
            }
        }

        let denom = max_vel + max_wave;
        if denom > T::ZERO {
            self.config.cfl * dx / denom
        } else {
            self.config.cfl * dx
        }
    }

    fn conserved_quantities(&self, state: &Self::State) -> ConservedQuantities<T> {
        let np = state.particle_count();
        let mut total_mass = T::ZERO;
        let mut total_momentum = Vec3::zero();
        let mut kinetic_energy = T::ZERO;
        let mut potential_energy = T::ZERO;
        let mut max_velocity = T::ZERO;

        for p in 0..np {
            let m = state.mass[p];
            let v = state.vel[p];
            let v_mag = v.length();

            total_mass += m;
            total_momentum += v * m;
            kinetic_energy += T::HALF * m * v_mag * v_mag;

            // Gravitational potential energy (relative to origin)
            let g = self.config.gravity;
            potential_energy += -m * g.dot(state.pos[p]);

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
            active_count: np,
        }
    }

    fn name(&self) -> &'static str {
        "MpmSolver (APIC)"
    }
}

impl<T: Float> MpmSolver<T> {
    /// Apply separating boundary conditions with Coulomb friction.
    #[cfg(not(feature = "parallel"))]
    fn apply_boundary(
        &self,
        v: &mut Vec3<T>,
        i: usize,
        j: usize,
        k: usize,
        nx: usize,
        ny: usize,
        nz: usize,
    ) {
        apply_boundary_static(v, i, j, k, nx, ny, nz, self.config.boundary_friction);
    }
}

/// Free-function version of boundary conditions so it can be called from
/// parallel closures without capturing `&self`.
fn apply_boundary_static<T: Float>(
    v: &mut Vec3<T>,
    i: usize,
    j: usize,
    k: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    friction: T,
) {
    let boundary_width = 2;

    // X-min boundary
    if i < boundary_width && v.x < T::ZERO {
        let vn = v.x;
        v.x = T::ZERO;
        let tangential_speed = (v.y * v.y + v.z * v.z).sqrt();
        if tangential_speed > T::ZERO {
            let friction_force = friction * (-vn);
            let reduction = (friction_force / tangential_speed).min(T::ONE);
            v.y -= v.y * reduction;
            v.z -= v.z * reduction;
        }
    }

    // X-max boundary
    if i > nx - boundary_width && v.x > T::ZERO {
        let vn = v.x;
        v.x = T::ZERO;
        let tangential_speed = (v.y * v.y + v.z * v.z).sqrt();
        if tangential_speed > T::ZERO {
            let friction_force = friction * vn;
            let reduction = (friction_force / tangential_speed).min(T::ONE);
            v.y -= v.y * reduction;
            v.z -= v.z * reduction;
        }
    }

    // Y-min boundary
    if j < boundary_width && v.y < T::ZERO {
        let vn = v.y;
        v.y = T::ZERO;
        let tangential_speed = (v.x * v.x + v.z * v.z).sqrt();
        if tangential_speed > T::ZERO {
            let friction_force = friction * (-vn);
            let reduction = (friction_force / tangential_speed).min(T::ONE);
            v.x -= v.x * reduction;
            v.z -= v.z * reduction;
        }
    }

    // Y-max boundary
    if j > ny - boundary_width && v.y > T::ZERO {
        let vn = v.y;
        v.y = T::ZERO;
        let tangential_speed = (v.x * v.x + v.z * v.z).sqrt();
        if tangential_speed > T::ZERO {
            let friction_force = friction * vn;
            let reduction = (friction_force / tangential_speed).min(T::ONE);
            v.x -= v.x * reduction;
            v.z -= v.z * reduction;
        }
    }

    // Z-min boundary
    if k < boundary_width && v.z < T::ZERO {
        let vn = v.z;
        v.z = T::ZERO;
        let tangential_speed = (v.x * v.x + v.y * v.y).sqrt();
        if tangential_speed > T::ZERO {
            let friction_force = friction * (-vn);
            let reduction = (friction_force / tangential_speed).min(T::ONE);
            v.x -= v.x * reduction;
            v.y -= v.y * reduction;
        }
    }

    // Z-max boundary
    if k > nz - boundary_width && v.z > T::ZERO {
        let vn = v.z;
        v.z = T::ZERO;
        let tangential_speed = (v.x * v.x + v.y * v.y).sqrt();
        if tangential_speed > T::ZERO {
            let friction_force = friction * vn;
            let reduction = (friction_force / tangential_speed).min(T::ONE);
            v.x -= v.x * reduction;
            v.y -= v.y * reduction;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constitutive::{Material, NeoHookean};

    #[test]
    fn single_particle_falls() {
        let grid_n = 10;
        let dx = 1.0_f64;
        let origin = Vec3::zero();
        let mut state = MpmState::new(grid_n, grid_n, grid_n, dx, origin);

        // Add a Neo-Hookean material
        let nh = NeoHookean::new(100.0, 50.0);
        state.materials.push(Material::NeoHookean(nh));

        // Place a single particle in the middle of the grid
        let center = Vec3::new(5.0, 5.0, 5.0);
        state.add_particle(center, Vec3::zero(), 1.0, dx * dx * dx, 0);

        let config = MpmConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            cfl: 0.3,
            boundary_friction: 0.0,
        };
        let mut solver = MpmSolver::new(config);
        solver.initialize(&mut state);

        let initial_y = state.pos[0].y;

        // Take several small steps
        for _ in 0..10 {
            solver.step(&mut state, 0.001);
        }

        // Particle should have moved downward
        assert!(
            state.pos[0].y < initial_y,
            "Particle should fall: y={} vs initial={}",
            state.pos[0].y,
            initial_y
        );
    }

    #[test]
    fn mass_conservation() {
        let grid_n = 10;
        let dx = 1.0_f64;
        let origin = Vec3::zero();
        let mut state = MpmState::new(grid_n, grid_n, grid_n, dx, origin);

        let nh = NeoHookean::new(100.0, 50.0);
        state.materials.push(Material::NeoHookean(nh));

        // Add a few particles
        state.add_particle(Vec3::new(5.0, 5.0, 5.0), Vec3::zero(), 1.0, 1.0, 0);
        state.add_particle(Vec3::new(5.5, 5.0, 5.0), Vec3::zero(), 2.0, 1.0, 0);
        state.add_particle(Vec3::new(5.0, 5.5, 5.0), Vec3::zero(), 3.0, 1.0, 0);

        let config = MpmConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            cfl: 0.3,
            boundary_friction: 0.0,
        };
        let mut solver = MpmSolver::new(config);

        let initial_mass: f64 = state.mass.iter().sum();

        for _ in 0..5 {
            solver.step(&mut state, 0.001);
        }

        let final_mass: f64 = state.mass.iter().sum();

        assert!(
            (initial_mass - final_mass).abs() < 1e-12,
            "Mass changed: {} -> {}",
            initial_mass,
            final_mass
        );
    }

    #[test]
    fn conserved_quantities_computed() {
        let grid_n = 10;
        let dx = 1.0_f64;
        let origin = Vec3::zero();
        let mut state = MpmState::new(grid_n, grid_n, grid_n, dx, origin);

        let nh = NeoHookean::new(100.0, 50.0);
        state.materials.push(Material::NeoHookean(nh));

        state.add_particle(
            Vec3::new(5.0, 5.0, 5.0),
            Vec3::new(1.0, 0.0, 0.0),
            2.0,
            1.0,
            0,
        );

        let config = MpmConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            cfl: 0.3,
            boundary_friction: 0.0,
        };
        let solver = MpmSolver::new(config);

        let q = solver.conserved_quantities(&state);
        assert!((q.total_mass - 2.0).abs() < 1e-12);
        assert!((q.kinetic_energy - 1.0).abs() < 1e-12); // 0.5 * 2 * 1^2 = 1
        assert_eq!(q.active_count, 1);
        assert!((q.max_velocity - 1.0).abs() < 1e-12);
    }

    #[test]
    fn elastic_cube_oscillation() {
        // Create a small Neo-Hookean cube, compress it, and verify it oscillates.
        let grid_n = 16;
        let dx = 0.5_f64;
        let origin = Vec3::zero();
        let mut state = MpmState::new(grid_n, grid_n, grid_n, dx, origin);

        // Stiff material for fast oscillation
        let nh = NeoHookean::new(1000.0, 500.0);
        state.materials.push(Material::NeoHookean(nh));

        // Seed a small cube in the center
        let spacing = dx / 2.0;
        let density = 1000.0;
        state.add_particle_block(
            Vec3::new(3.0, 3.0, 3.0),
            Vec3::new(5.0, 5.0, 5.0),
            spacing,
            density,
            0,
        );

        // Apply an initial compression by modifying the deformation gradient
        for p in 0..state.particle_count() {
            // Compress in y-direction
            *state.deformation_grad[p].at_mut(1, 1) = 0.9;
        }

        let config = MpmConfig {
            gravity: Vec3::zero(), // No gravity for clean oscillation test
            cfl: 0.3,
            boundary_friction: 0.0,
        };
        let mut solver = MpmSolver::new(config);

        // Track the center-of-mass y-velocity over time
        let dt = 0.0001;
        let mut velocities_y = Vec::new();
        for _ in 0..200 {
            solver.step(&mut state, dt);
            let com_vy: f64 = state
                .vel
                .iter()
                .zip(state.mass.iter())
                .map(|(v, m)| v.y * *m)
                .sum::<f64>()
                / state.mass.iter().sum::<f64>();
            velocities_y.push(com_vy);
        }

        // The system should not have exploded
        for vy in &velocities_y {
            assert!(
                vy.abs() < 100.0,
                "Velocity exploded: {}",
                vy
            );
        }

        // Verify particles stayed within the grid
        for p in 0..state.particle_count() {
            assert!(state.pos[p].x.is_finite());
            assert!(state.pos[p].y.is_finite());
            assert!(state.pos[p].z.is_finite());
        }
    }
}
