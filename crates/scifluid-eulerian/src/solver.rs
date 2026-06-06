use scifluid_core::{ConservedQuantities, Float, Solver, Vec3};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::grid::{CellType, MACGrid};
use crate::pcg;

/// Configuration for the Eulerian incompressible fluid solver.
#[derive(Clone, Debug)]
pub struct EulerianConfig<T: Float> {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: T,
    pub origin: Vec3<T>,
    pub gravity: Vec3<T>,
    pub viscosity: T,
    pub cfl: T,
    pub pcg_tol: T,
    pub pcg_max_iter: usize,
}

impl<T: Float> EulerianConfig<T> {
    pub fn new(nx: usize, ny: usize, nz: usize, dx: T) -> Self {
        Self {
            nx, ny, nz, dx,
            origin: Vec3::zero(),
            gravity: Vec3::new(T::ZERO, T::from_f64(-9.81), T::ZERO),
            viscosity: T::ZERO,
            cfl: T::ONE,
            pcg_tol: T::from_f64(1e-6),
            pcg_max_iter: 200,
        }
    }
}

/// Eulerian incompressible fluid solver (fractional step method).
pub struct EulerianSolver<T: Float> {
    config: EulerianConfig<T>,
}

impl<T: Float> EulerianSolver<T> {
    /// Semi-Lagrangian advection with RK2 midpoint backtracing.
    fn advect(&self, grid: &mut MACGrid<T>, dt: T) {
        let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
        let dx = grid.dx;
        let half = T::HALF;
        let origin = grid.origin;

        let domain_max = Vec3::new(
            origin.x + T::from_usize(nx) * dx,
            origin.y + T::from_usize(ny) * dx,
            origin.z + T::from_usize(nz) * dx,
        );

        // Advect u (x-faces)
        let n_u = (nx + 1) * ny * nz;
        grid.vel_x_tmp.resize(n_u, T::ZERO);

        #[cfg(feature = "parallel")]
        {
            let vel_x = &grid.vel_x;
            let u_origin = Vec3::new(origin.x, origin.y + half * dx, origin.z + half * dx);

            let results: Vec<T> = (0..n_u)
                .into_par_iter()
                .map(|flat| {
                    let sx = nx + 1;
                    let i = flat % sx;
                    let j = (flat / sx) % ny;
                    let k = flat / (sx * ny);
                    let pos = grid.u_face_pos(i, j, k);
                    let vel = grid.interpolate_velocity(pos);
                    let pos_mid = clamp(pos - vel * (half * dt), origin, domain_max);
                    let vel_mid = grid.interpolate_velocity(pos_mid);
                    let pos_back = clamp(pos - vel_mid * dt, origin, domain_max);
                    MACGrid::interpolate_on_grid(vel_x, (nx + 1, ny, nz), u_origin, dx, pos_back)
                })
                .collect();
            grid.vel_x_tmp.copy_from_slice(&results);
        }

        #[cfg(not(feature = "parallel"))]
        {
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..=nx {
                        let idx = grid.idx_u(i, j, k);
                        let pos = grid.u_face_pos(i, j, k);
                        let vel = grid.interpolate_velocity(pos);
                        let pos_mid = clamp(pos - vel * (half * dt), origin, domain_max);
                        let vel_mid = grid.interpolate_velocity(pos_mid);
                        let pos_back = clamp(pos - vel_mid * dt, origin, domain_max);
                        let u_origin = Vec3::new(origin.x, origin.y + half * dx, origin.z + half * dx);
                        grid.vel_x_tmp[idx] = MACGrid::interpolate_on_grid(
                            &grid.vel_x, (nx + 1, ny, nz), u_origin, dx, pos_back,
                        );
                    }
                }
            }
        }

        // Advect v (y-faces)
        let n_v = nx * (ny + 1) * nz;
        grid.vel_y_tmp.resize(n_v, T::ZERO);

        #[cfg(feature = "parallel")]
        {
            let vel_y = &grid.vel_y;
            let v_origin = Vec3::new(origin.x + half * dx, origin.y, origin.z + half * dx);

            let results: Vec<T> = (0..n_v)
                .into_par_iter()
                .map(|flat| {
                    let sy = ny + 1;
                    let i = flat % nx;
                    let j = (flat / nx) % sy;
                    let k = flat / (nx * sy);
                    let pos = grid.v_face_pos(i, j, k);
                    let vel = grid.interpolate_velocity(pos);
                    let pos_mid = clamp(pos - vel * (half * dt), origin, domain_max);
                    let vel_mid = grid.interpolate_velocity(pos_mid);
                    let pos_back = clamp(pos - vel_mid * dt, origin, domain_max);
                    MACGrid::interpolate_on_grid(vel_y, (nx, ny + 1, nz), v_origin, dx, pos_back)
                })
                .collect();
            grid.vel_y_tmp.copy_from_slice(&results);
        }

        #[cfg(not(feature = "parallel"))]
        {
            for k in 0..nz {
                for j in 0..=ny {
                    for i in 0..nx {
                        let idx = grid.idx_v(i, j, k);
                        let pos = grid.v_face_pos(i, j, k);
                        let vel = grid.interpolate_velocity(pos);
                        let pos_mid = clamp(pos - vel * (half * dt), origin, domain_max);
                        let vel_mid = grid.interpolate_velocity(pos_mid);
                        let pos_back = clamp(pos - vel_mid * dt, origin, domain_max);
                        let v_origin = Vec3::new(origin.x + half * dx, origin.y, origin.z + half * dx);
                        grid.vel_y_tmp[idx] = MACGrid::interpolate_on_grid(
                            &grid.vel_y, (nx, ny + 1, nz), v_origin, dx, pos_back,
                        );
                    }
                }
            }
        }

        // Advect w (z-faces)
        let n_w = nx * ny * (nz + 1);
        grid.vel_z_tmp.resize(n_w, T::ZERO);

        #[cfg(feature = "parallel")]
        {
            let vel_z = &grid.vel_z;
            let w_origin = Vec3::new(origin.x + half * dx, origin.y + half * dx, origin.z);

            let results: Vec<T> = (0..n_w)
                .into_par_iter()
                .map(|flat| {
                    let i = flat % nx;
                    let j = (flat / nx) % ny;
                    let k = flat / (nx * ny);
                    let pos = grid.w_face_pos(i, j, k);
                    let vel = grid.interpolate_velocity(pos);
                    let pos_mid = clamp(pos - vel * (half * dt), origin, domain_max);
                    let vel_mid = grid.interpolate_velocity(pos_mid);
                    let pos_back = clamp(pos - vel_mid * dt, origin, domain_max);
                    MACGrid::interpolate_on_grid(vel_z, (nx, ny, nz + 1), w_origin, dx, pos_back)
                })
                .collect();
            grid.vel_z_tmp.copy_from_slice(&results);
        }

        #[cfg(not(feature = "parallel"))]
        {
            for k in 0..=nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let idx = grid.idx_w(i, j, k);
                        let pos = grid.w_face_pos(i, j, k);
                        let vel = grid.interpolate_velocity(pos);
                        let pos_mid = clamp(pos - vel * (half * dt), origin, domain_max);
                        let vel_mid = grid.interpolate_velocity(pos_mid);
                        let pos_back = clamp(pos - vel_mid * dt, origin, domain_max);
                        let w_origin = Vec3::new(origin.x + half * dx, origin.y + half * dx, origin.z);
                        grid.vel_z_tmp[idx] = MACGrid::interpolate_on_grid(
                            &grid.vel_z, (nx, ny, nz + 1), w_origin, dx, pos_back,
                        );
                    }
                }
            }
        }

        // Swap
        std::mem::swap(&mut grid.vel_x, &mut grid.vel_x_tmp);
        std::mem::swap(&mut grid.vel_y, &mut grid.vel_y_tmp);
        std::mem::swap(&mut grid.vel_z, &mut grid.vel_z_tmp);
    }

    fn apply_body_forces(&self, grid: &mut MACGrid<T>, dt: T) {
        let g = self.config.gravity;

        #[cfg(feature = "parallel")]
        {
            if g.x != T::ZERO {
                let gx = dt * g.x;
                grid.vel_x.par_iter_mut().for_each(|v| *v += gx);
            }
            if g.y != T::ZERO {
                let gy = dt * g.y;
                grid.vel_y.par_iter_mut().for_each(|v| *v += gy);
            }
            if g.z != T::ZERO {
                let gz = dt * g.z;
                grid.vel_z.par_iter_mut().for_each(|v| *v += gz);
            }
        }

        #[cfg(not(feature = "parallel"))]
        {
            if g.x != T::ZERO {
                for v in grid.vel_x.iter_mut() { *v += dt * g.x; }
            }
            if g.y != T::ZERO {
                for v in grid.vel_y.iter_mut() { *v += dt * g.y; }
            }
            if g.z != T::ZERO {
                for v in grid.vel_z.iter_mut() { *v += dt * g.z; }
            }
        }
    }

    fn pressure_project(&self, grid: &mut MACGrid<T>, _dt: T) {
        // Solve Δp̃ = div(u*) where p̃ absorbs the dt factor.
        // Then u -= (1/dx) * ∇p̃, i.e. apply_pressure_gradient with dt=1.
        pcg::pcg_solve(grid, self.config.pcg_tol, self.config.pcg_max_iter);
        grid.apply_pressure_gradient(T::ONE);
    }

    fn enforce_solid_bcs(&self, grid: &mut MACGrid<T>) {
        let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);

        #[cfg(feature = "parallel")]
        {
            let cell_type = &grid.cell_type;

            // x-faces: (nx+1) * ny * nz entries
            let sx = nx + 1;
            let n_u = sx * ny * nz;
            grid.vel_x.par_iter_mut().enumerate().take(n_u).for_each(|(flat, v)| {
                let i = flat % sx;
                let j = (flat / sx) % ny;
                let k = flat / (sx * ny);
                let left_solid = i == 0 || cell_type[i - 1 + j * nx + k * nx * ny].is_solid();
                let right_solid = i == nx || cell_type[i + j * nx + k * nx * ny].is_solid();
                if left_solid || right_solid {
                    *v = T::ZERO;
                }
            });

            // y-faces: nx * (ny+1) * nz entries
            let sy = ny + 1;
            let n_v = nx * sy * nz;
            grid.vel_y.par_iter_mut().enumerate().take(n_v).for_each(|(flat, v)| {
                let i = flat % nx;
                let j = (flat / nx) % sy;
                let k = flat / (nx * sy);
                let below_solid = j == 0 || cell_type[i + (j - 1) * nx + k * nx * ny].is_solid();
                let above_solid = j == ny || cell_type[i + j * nx + k * nx * ny].is_solid();
                if below_solid || above_solid {
                    *v = T::ZERO;
                }
            });

            // z-faces: nx * ny * (nz+1) entries
            let n_w = nx * ny * (nz + 1);
            grid.vel_z.par_iter_mut().enumerate().take(n_w).for_each(|(flat, v)| {
                let i = flat % nx;
                let j = (flat / nx) % ny;
                let k = flat / (nx * ny);
                let back_solid = k == 0 || cell_type[i + j * nx + (k - 1) * nx * ny].is_solid();
                let front_solid = k == nz || cell_type[i + j * nx + k * nx * ny].is_solid();
                if back_solid || front_solid {
                    *v = T::ZERO;
                }
            });
        }

        #[cfg(not(feature = "parallel"))]
        {
            // x-faces
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..=nx {
                        let left_solid = i == 0 || grid.cell_type[grid.idx(i - 1, j, k)].is_solid();
                        let right_solid = i == nx || grid.cell_type[grid.idx(i, j, k)].is_solid();
                        if left_solid || right_solid {
                            let face = grid.idx_u(i, j, k);
                            grid.vel_x[face] = T::ZERO;
                        }
                    }
                }
            }

            // y-faces
            for k in 0..nz {
                for j in 0..=ny {
                    for i in 0..nx {
                        let below_solid = j == 0 || grid.cell_type[grid.idx(i, j - 1, k)].is_solid();
                        let above_solid = j == ny || grid.cell_type[grid.idx(i, j, k)].is_solid();
                        if below_solid || above_solid {
                            let face = grid.idx_v(i, j, k);
                            grid.vel_y[face] = T::ZERO;
                        }
                    }
                }
            }

            // z-faces
            for k in 0..=nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let back_solid = k == 0 || grid.cell_type[grid.idx(i, j, k - 1)].is_solid();
                        let front_solid = k == nz || grid.cell_type[grid.idx(i, j, k)].is_solid();
                        if back_solid || front_solid {
                            let face = grid.idx_w(i, j, k);
                            grid.vel_z[face] = T::ZERO;
                        }
                    }
                }
            }
        }
    }

    fn max_face_velocity(&self, grid: &MACGrid<T>) -> T {
        let mut max_v = T::ZERO;
        for &v in &grid.vel_x { max_v = max_v.max(v.abs()); }
        for &v in &grid.vel_y { max_v = max_v.max(v.abs()); }
        for &v in &grid.vel_z { max_v = max_v.max(v.abs()); }
        max_v
    }
}

fn clamp<T: Float>(pos: Vec3<T>, lo: Vec3<T>, hi: Vec3<T>) -> Vec3<T> {
    Vec3::new(
        pos.x.clamp(lo.x, hi.x),
        pos.y.clamp(lo.y, hi.y),
        pos.z.clamp(lo.z, hi.z),
    )
}

impl<T: Float> Solver<T> for EulerianSolver<T> {
    type Config = EulerianConfig<T>;
    type State = MACGrid<T>;

    fn new(config: Self::Config) -> Self {
        Self { config }
    }

    fn initialize(&mut self, state: &mut Self::State) {
        state.classify_cells_all_fluid();
    }

    fn step(&mut self, state: &mut Self::State, dt: T) -> T {
        self.advect(state, dt);
        self.apply_body_forces(state, dt);
        self.pressure_project(state, dt);
        self.enforce_solid_bcs(state);
        dt
    }

    fn compute_cfl_dt(&self, state: &Self::State) -> T {
        let max_v = self.max_face_velocity(state);
        if max_v < T::EPSILON {
            self.config.dx
        } else {
            self.config.cfl * self.config.dx / max_v
        }
    }

    fn conserved_quantities(&self, state: &Self::State) -> ConservedQuantities<T> {
        let cell_vol = state.dx * state.dx * state.dx;
        let fluid_count = state.count_cells(CellType::Fluid);
        let total_mass = T::from_usize(fluid_count) * cell_vol;

        let half = T::HALF;
        let mut ke = T::ZERO;
        for &v in &state.vel_x { ke += half * v * v * cell_vol; }
        for &v in &state.vel_y { ke += half * v * v * cell_vol; }
        for &v in &state.vel_z { ke += half * v * v * cell_vol; }

        let mut mom = Vec3::<T>::zero();
        for &v in &state.vel_x { mom.x += v * cell_vol; }
        for &v in &state.vel_y { mom.y += v * cell_vol; }
        for &v in &state.vel_z { mom.z += v * cell_vol; }

        ConservedQuantities {
            total_mass,
            total_momentum: mom,
            kinetic_energy: ke,
            potential_energy: T::ZERO,
            total_energy: ke,
            max_velocity: self.max_face_velocity(state),
            active_count: fluid_count,
        }
    }

    fn name(&self) -> &'static str {
        "Eulerian"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup(nx: usize, ny: usize, nz: usize) -> (EulerianSolver<f64>, MACGrid<f64>) {
        let config = EulerianConfig::new(nx, ny, nz, 1.0);
        let mut solver = EulerianSolver::new(config);
        let mut grid = MACGrid::new(nx, ny, nz, 1.0, Vec3::zero());
        solver.initialize(&mut grid);
        (solver, grid)
    }

    #[test]
    fn stationary_fluid() {
        let (mut solver, mut grid) = setup(4, 4, 4);
        solver.config.gravity = Vec3::zero();
        let dt = solver.compute_cfl_dt(&grid);
        solver.step(&mut grid, dt);
        for &v in &grid.vel_x { assert!(v.abs() < 1e-12); }
        for &v in &grid.vel_y { assert!(v.abs() < 1e-12); }
        for &v in &grid.vel_z { assert!(v.abs() < 1e-12); }
    }

    #[test]
    fn gravity_creates_downward_velocity() {
        let (mut solver, mut grid) = setup(4, 4, 4);
        solver.step(&mut grid, 0.01);
        assert!(grid.vel_y.iter().any(|&v| v < -1e-14));
    }

    #[test]
    fn pressure_removes_divergence() {
        let (mut solver, mut grid) = setup(6, 6, 6);
        solver.config.gravity = Vec3::zero();

        // Inject divergent velocity
        for k in 0..grid.nz {
            for j in 0..grid.ny {
                let idx = grid.idx_u(3, j, k);
                grid.vel_x[idx] = 1.0;
            }
        }

        let dx = grid.dx;
        solver.pressure_project(&mut grid, dx);
        solver.enforce_solid_bcs(&mut grid);

        // Check divergence of fluid cells
        for k in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    if grid.cell_type[grid.idx(i, j, k)] == CellType::Fluid {
                        let div = grid.divergence(i, j, k);
                        assert!(div.abs() < 0.01, "div at ({},{},{}) = {}", i, j, k, div);
                    }
                }
            }
        }
    }

    #[test]
    fn cfl_positive_finite() {
        let (solver, grid) = setup(4, 4, 4);
        let dt = solver.compute_cfl_dt(&grid);
        assert!(dt > 0.0 && dt.is_finite());
    }

    #[test]
    fn solver_name() {
        let (solver, _) = setup(2, 2, 2);
        assert_eq!(solver.name(), "Eulerian");
    }
}
