use crate::grid::{CellType, MACGrid};
use scifluid_core::Float;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

const NEIGHBOR_OFFSETS: [(i32, i32, i32); 6] = [
    (-1, 0, 0), (1, 0, 0),
    (0, -1, 0), (0, 1, 0),
    (0, 0, -1), (0, 0, 1),
];

fn dot<T: Float>(a: &[T], b: &[T]) -> T {
    let mut sum = T::ZERO;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

fn norm<T: Float>(a: &[T]) -> T {
    dot(a, a).sqrt()
}

/// Compute the Laplacian value at a single cell.
///
/// Extracted so both serial and parallel paths can call the same logic.
#[inline]
fn laplacian_at_cell<T: Float>(
    grid: &MACGrid<T>,
    x: &[T],
    inv_dx2: T,
    flat: usize,
) -> T {
    if grid.cell_type[flat] != CellType::Fluid {
        return T::ZERO;
    }

    let (i, j, k) = grid.inv_idx(flat);
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);

    let mut diag = T::ZERO;
    let mut off_diag = T::ZERO;

    for &(di, dj, dk) in &NEIGHBOR_OFFSETS {
        let ni = i as i32 + di;
        let nj = j as i32 + dj;
        let nk = k as i32 + dk;

        if ni < 0 || ni >= nx as i32
            || nj < 0 || nj >= ny as i32
            || nk < 0 || nk >= nz as i32
        {
            continue;
        }

        let nflat = grid.idx(ni as usize, nj as usize, nk as usize);
        match grid.cell_type[nflat] {
            CellType::Fluid => {
                diag += T::ONE;
                off_diag += x[nflat];
            }
            CellType::Air => {
                diag += T::ONE;
            }
            CellType::Solid => {}
        }
    }

    (off_diag - diag * x[flat]) * inv_dx2
}

/// Apply the pressure Laplacian (matrix-free 7-point stencil).
///
/// For each fluid cell: check 6 neighbors. Fluid neighbors contribute to
/// off-diagonal sum, fluid+air neighbors contribute to diagonal count.
/// Solid/OOB = Neumann (no contribution).
pub fn apply_laplacian<T: Float>(grid: &MACGrid<T>, x: &[T], out: &mut [T]) {
    let inv_dx2 = T::ONE / (grid.dx * grid.dx);
    let n = grid.num_cells();

    #[cfg(feature = "parallel")]
    {
        let results: Vec<T> = (0..n)
            .into_par_iter()
            .map(|flat| laplacian_at_cell(grid, x, inv_dx2, flat))
            .collect();
        out[..n].copy_from_slice(&results);
    }

    #[cfg(not(feature = "parallel"))]
    {
        for flat in 0..n {
            out[flat] = laplacian_at_cell(grid, x, inv_dx2, flat);
        }
    }
}

/// Compute pressure RHS: (1/dx) * divergence(velocity).
///
/// We solve Δp̃ = div(u*) where p̃ absorbs the dt factor.
/// The velocity update is then u -= (1/dx) * ∇p̃.
pub fn compute_pressure_rhs<T: Float>(grid: &MACGrid<T>, rhs: &mut [T]) {
    let inv_dx = T::ONE / grid.dx;
    let n = grid.num_cells();

    #[cfg(feature = "parallel")]
    {
        let results: Vec<T> = (0..n)
            .into_par_iter()
            .map(|flat| {
                if grid.cell_type[flat] != CellType::Fluid {
                    return T::ZERO;
                }
                let (i, j, k) = grid.inv_idx(flat);
                let div_x = grid.vel_x[grid.idx_u(i + 1, j, k)]
                    - grid.vel_x[grid.idx_u(i, j, k)];
                let div_y = grid.vel_y[grid.idx_v(i, j + 1, k)]
                    - grid.vel_y[grid.idx_v(i, j, k)];
                let div_z = grid.vel_z[grid.idx_w(i, j, k + 1)]
                    - grid.vel_z[grid.idx_w(i, j, k)];
                (div_x + div_y + div_z) * inv_dx
            })
            .collect();
        rhs[..n].copy_from_slice(&results);
    }

    #[cfg(not(feature = "parallel"))]
    {
        for flat in 0..n {
            if grid.cell_type[flat] != CellType::Fluid {
                rhs[flat] = T::ZERO;
                continue;
            }
            let (i, j, k) = grid.inv_idx(flat);
            let div_x = grid.vel_x[grid.idx_u(i + 1, j, k)]
                - grid.vel_x[grid.idx_u(i, j, k)];
            let div_y = grid.vel_y[grid.idx_v(i, j + 1, k)]
                - grid.vel_y[grid.idx_v(i, j, k)];
            let div_z = grid.vel_z[grid.idx_w(i, j, k + 1)]
                - grid.vel_z[grid.idx_w(i, j, k)];
            rhs[flat] = (div_x + div_y + div_z) * inv_dx;
        }
    }
}

/// Build Jacobi preconditioner: precon[i] = dx^2 / count_non_solid_neighbors.
pub fn build_jacobi_preconditioner<T: Float>(grid: &MACGrid<T>, precon: &mut [T]) {
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    let dx2 = grid.dx * grid.dx;

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let flat = grid.idx(i, j, k);

                if grid.cell_type[flat] != CellType::Fluid {
                    precon[flat] = T::ZERO;
                    continue;
                }

                let mut diag_count = T::ZERO;
                for &(di, dj, dk) in &NEIGHBOR_OFFSETS {
                    let ni = i as i32 + di;
                    let nj = j as i32 + dj;
                    let nk = k as i32 + dk;

                    if ni < 0 || ni >= nx as i32
                        || nj < 0 || nj >= ny as i32
                        || nk < 0 || nk >= nz as i32
                    {
                        continue;
                    }

                    let nflat = grid.idx(ni as usize, nj as usize, nk as usize);
                    if !grid.cell_type[nflat].is_solid() {
                        diag_count += T::ONE;
                    }
                }

                precon[flat] = if diag_count > T::ZERO {
                    dx2 / diag_count
                } else {
                    T::ZERO
                };
            }
        }
    }
}

/// Solve A*pressure = rhs using Preconditioned Conjugate Gradient.
///
/// Uses grid's internal pcg_* scratch buffers.
/// Returns (converged, iterations, final_residual).
pub fn pcg_solve<T: Float>(
    grid: &mut MACGrid<T>,
    tol: T,
    max_iter: usize,
) -> (bool, usize, T) {
    let n = grid.num_cells();

    // 1. Build preconditioner
    {
        let ptr = grid.pcg_precon.as_mut_ptr();
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr, n) };
        build_jacobi_preconditioner(grid, slice);
    }

    // 2. Compute RHS into pcg_r
    {
        let ptr = grid.pcg_r.as_mut_ptr();
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr, n) };
        compute_pressure_rhs(grid, slice);
    }

    let rhs_norm = norm(&grid.pcg_r);
    if rhs_norm <= T::EPSILON {
        return (true, 0, T::ZERO);
    }

    // r = rhs - A*x
    {
        let ptr = grid.pcg_q.as_mut_ptr();
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr, n) };
        let p_copy = grid.pressure.clone();
        apply_laplacian(grid, &p_copy, slice);
    }
    for i in 0..n {
        grid.pcg_r[i] -= grid.pcg_q[i];
    }

    // 3. z = M^-1 * r
    for i in 0..n {
        grid.pcg_z[i] = grid.pcg_precon[i] * grid.pcg_r[i];
    }

    // 4. s = z
    grid.pcg_s.copy_from_slice(&grid.pcg_z);

    // 5. delta_new = dot(r, z)
    let mut delta_new = dot(&grid.pcg_r, &grid.pcg_z);
    let tol_abs = tol * rhs_norm;

    // 6. Iterate
    for iter in 0..max_iter {
        // q = A * s
        {
            let ptr = grid.pcg_q.as_mut_ptr();
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr, n) };
            let s_copy = grid.pcg_s.clone();
            apply_laplacian(grid, &s_copy, slice);
        }

        let s_dot_q = dot(&grid.pcg_s, &grid.pcg_q);
        if s_dot_q.abs() <= T::EPSILON {
            let res = norm(&grid.pcg_r);
            return (res <= tol_abs, iter, res);
        }
        let alpha = delta_new / s_dot_q;

        // x += alpha * s
        for i in 0..n {
            grid.pressure[i] += alpha * grid.pcg_s[i];
        }

        // r -= alpha * q
        for i in 0..n {
            grid.pcg_r[i] -= alpha * grid.pcg_q[i];
        }

        let res_norm = norm(&grid.pcg_r);
        if res_norm <= tol_abs {
            return (true, iter + 1, res_norm);
        }

        // z = M^-1 * r
        for i in 0..n {
            grid.pcg_z[i] = grid.pcg_precon[i] * grid.pcg_r[i];
        }

        let delta_old = delta_new;
        delta_new = dot(&grid.pcg_r, &grid.pcg_z);
        if delta_old.abs() <= T::EPSILON {
            return (false, iter + 1, res_norm);
        }
        let beta = delta_new / delta_old;

        // s = z + beta * s
        for i in 0..n {
            grid.pcg_s[i] = grid.pcg_z[i] + beta * grid.pcg_s[i];
        }
    }

    let final_res = norm(&grid.pcg_r);
    (false, max_iter, final_res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scifluid_core::Vec3;

    /// Grid with boundary=Solid, interior=Fluid (proper BCs).
    fn make_grid(nx: usize, ny: usize, nz: usize, dx: f64) -> MACGrid<f64> {
        // MACGrid::new already marks boundary cells Solid, interior Fluid
        MACGrid::new(nx, ny, nz, dx, Vec3::zero())
    }

    fn make_all_fluid_grid(nx: usize, ny: usize, nz: usize, dx: f64) -> MACGrid<f64> {
        let mut grid = MACGrid::new(nx, ny, nz, dx, Vec3::zero());
        for ct in grid.cell_type.iter_mut() {
            *ct = CellType::Fluid;
        }
        grid
    }

    #[test]
    fn laplacian_of_constant_is_zero() {
        let grid = make_all_fluid_grid(4, 4, 4, 1.0);
        let n = grid.num_cells();
        let x = vec![1.0_f64; n];
        let mut out = vec![0.0_f64; n];
        apply_laplacian(&grid, &x, &mut out);
        for i in 0..n {
            assert!(out[i].abs() < 1e-12, "Laplacian of constant != 0 at {}: {}", i, out[i]);
        }
    }

    #[test]
    fn rhs_of_uniform_velocity_is_zero() {
        let mut grid = make_all_fluid_grid(4, 4, 4, 1.0);
        grid.vel_x.iter_mut().for_each(|v| *v = 1.0);
        grid.vel_y.iter_mut().for_each(|v| *v = 2.0);
        grid.vel_z.iter_mut().for_each(|v| *v = 3.0);

        let n = grid.num_cells();
        let mut rhs = vec![0.0_f64; n];
        compute_pressure_rhs(&grid, &mut rhs);
        for i in 0..n {
            assert!(rhs[i].abs() < 1e-12, "RHS of uniform vel != 0 at {}: {}", i, rhs[i]);
        }
    }

    #[test]
    fn pcg_convergence() {
        let mut grid = make_all_fluid_grid(4, 4, 4, 0.25);
        // Divergent velocity: vel_x increases with i
        for k in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..=grid.nx {
                    let idx = grid.idx_u(i, j, k);
                    grid.vel_x[idx] = i as f64 * 0.1;
                }
            }
        }
        let (converged, iters, _residual) = pcg_solve(&mut grid, 1e-6, 100);
        assert!(converged, "PCG did not converge after {} iters", iters);
    }

    #[test]
    fn pcg_pressure_is_nonzero_after_solve() {
        // After solving with divergent velocity, pressure should be nonzero.
        let mut grid = make_grid(6, 6, 6, 0.25);
        for k in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..=grid.nx {
                    let idx = grid.idx_u(i, j, k);
                    grid.vel_x[idx] = i as f64 * 0.1;
                }
            }
        }

        let (converged, iters, _) = pcg_solve(&mut grid, 1e-4, 500);
        assert!(converged, "PCG did not converge after {} iters", iters);

        // Pressure should be nonzero for fluid cells
        let has_nonzero = grid.pressure.iter().any(|&p| p.abs() > 1e-10);
        assert!(has_nonzero, "Pressure should be nonzero after solving divergent velocity");
    }
}
