use scifluid_core::{Float, Vec3};

// ---------------------------------------------------------------------------
// CellType
// ---------------------------------------------------------------------------

/// Classification of a MAC grid cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CellType {
    Fluid = 0,
    Air = 1,
    Solid = 2,
}

impl CellType {
    #[inline]
    pub fn is_fluid(self) -> bool {
        self == CellType::Fluid
    }

    #[inline]
    pub fn is_air(self) -> bool {
        self == CellType::Air
    }

    #[inline]
    pub fn is_solid(self) -> bool {
        self == CellType::Solid
    }
}

// ---------------------------------------------------------------------------
// MACGrid
// ---------------------------------------------------------------------------

/// Marker-And-Cell staggered grid for incompressible Euler equations.
///
/// Pressure and cell type live at cell **centers**.
/// Velocity components live on the corresponding **faces**:
///   - `vel_x` on x-faces: `(nx+1) * ny * nz`
///   - `vel_y` on y-faces: `nx * (ny+1) * nz`
///   - `vel_z` on z-faces: `nx * ny * (nz+1)`
pub struct MACGrid<T: Float> {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: T,
    pub origin: Vec3<T>,

    // Cell-centered quantities  [nx * ny * nz]
    pub pressure: Vec<T>,
    pub cell_type: Vec<CellType>,

    // Face-centered velocity
    pub vel_x: Vec<T>,
    pub vel_y: Vec<T>,
    pub vel_z: Vec<T>,

    // Scratch buffers for advection
    pub(crate) vel_x_tmp: Vec<T>,
    pub(crate) vel_y_tmp: Vec<T>,
    pub(crate) vel_z_tmp: Vec<T>,

    // PCG workspace
    pub(crate) pcg_r: Vec<T>,
    pub(crate) pcg_z: Vec<T>,
    pub(crate) pcg_s: Vec<T>,
    pub(crate) pcg_q: Vec<T>,
    pub(crate) pcg_precon: Vec<T>,
}

impl<T: Float> MACGrid<T> {
    // -------------------------------------------------------------------
    // Construction
    // -------------------------------------------------------------------

    /// Create a new MAC grid.
    ///
    /// All arrays are zero-initialised. Boundary cells (any cell on the
    /// outer layer of the domain) are marked `Solid`; interior cells are
    /// `Fluid`.
    pub fn new(nx: usize, ny: usize, nz: usize, dx: T, origin: Vec3<T>) -> Self {
        let n_cells = nx * ny * nz;
        let n_u = (nx + 1) * ny * nz;
        let n_v = nx * (ny + 1) * nz;
        let n_w = nx * ny * (nz + 1);

        let mut cell_type = vec![CellType::Fluid; n_cells];

        // Mark boundary cells as Solid.
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    if i == 0 || i == nx - 1
                        || j == 0 || j == ny - 1
                        || k == 0 || k == nz - 1
                    {
                        cell_type[i + j * nx + k * nx * ny] = CellType::Solid;
                    }
                }
            }
        }

        MACGrid {
            nx,
            ny,
            nz,
            dx,
            origin,
            pressure: vec![T::ZERO; n_cells],
            cell_type,
            vel_x: vec![T::ZERO; n_u],
            vel_y: vec![T::ZERO; n_v],
            vel_z: vec![T::ZERO; n_w],
            vel_x_tmp: vec![T::ZERO; n_u],
            vel_y_tmp: vec![T::ZERO; n_v],
            vel_z_tmp: vec![T::ZERO; n_w],
            pcg_r: vec![T::ZERO; n_cells],
            pcg_z: vec![T::ZERO; n_cells],
            pcg_s: vec![T::ZERO; n_cells],
            pcg_q: vec![T::ZERO; n_cells],
            pcg_precon: vec![T::ZERO; n_cells],
        }
    }

    // -------------------------------------------------------------------
    // Indexing helpers
    // -------------------------------------------------------------------

    /// Flat index for cell-centered data (x-fastest ordering).
    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        debug_assert!(i < self.nx && j < self.ny && k < self.nz);
        i + j * self.nx + k * self.nx * self.ny
    }

    /// Flat index for `vel_x` (x-face data, dimensions `(nx+1) x ny x nz`).
    #[inline]
    pub fn idx_u(&self, i: usize, j: usize, k: usize) -> usize {
        let sx = self.nx + 1;
        debug_assert!(i < sx && j < self.ny && k < self.nz);
        i + j * sx + k * sx * self.ny
    }

    /// Flat index for `vel_y` (y-face data, dimensions `nx x (ny+1) x nz`).
    #[inline]
    pub fn idx_v(&self, i: usize, j: usize, k: usize) -> usize {
        let sy = self.ny + 1;
        debug_assert!(i < self.nx && j < sy && k < self.nz);
        i + j * self.nx + k * self.nx * sy
    }

    /// Flat index for `vel_z` (z-face data, dimensions `nx x ny x (nz+1)`).
    #[inline]
    pub fn idx_w(&self, i: usize, j: usize, k: usize) -> usize {
        debug_assert!(i < self.nx && j < self.ny && k <= self.nz);
        i + j * self.nx + k * self.nx * self.ny
    }

    /// Recover `(i, j, k)` from a flat cell-centered index.
    #[inline]
    pub fn inv_idx(&self, flat: usize) -> (usize, usize, usize) {
        let nxy = self.nx * self.ny;
        let k = flat / nxy;
        let rem = flat % nxy;
        let j = rem / self.nx;
        let i = rem % self.nx;
        (i, j, k)
    }

    // -------------------------------------------------------------------
    // Position queries (world-space)
    // -------------------------------------------------------------------

    /// World position of the centre of cell `(i, j, k)`.
    #[inline]
    pub fn cell_center(&self, i: usize, j: usize, k: usize) -> Vec3<T> {
        let half = T::HALF * self.dx;
        Vec3::new(
            self.origin.x + T::from_usize(i) * self.dx + half,
            self.origin.y + T::from_usize(j) * self.dx + half,
            self.origin.z + T::from_usize(k) * self.dx + half,
        )
    }

    /// World position of the x-face `(i, j, k)`.
    ///
    /// x-faces sit at integer x-positions, half-cell offset in y and z.
    #[inline]
    pub fn u_face_pos(&self, i: usize, j: usize, k: usize) -> Vec3<T> {
        let half = T::HALF * self.dx;
        Vec3::new(
            self.origin.x + T::from_usize(i) * self.dx,
            self.origin.y + T::from_usize(j) * self.dx + half,
            self.origin.z + T::from_usize(k) * self.dx + half,
        )
    }

    /// World position of the y-face `(i, j, k)`.
    #[inline]
    pub fn v_face_pos(&self, i: usize, j: usize, k: usize) -> Vec3<T> {
        let half = T::HALF * self.dx;
        Vec3::new(
            self.origin.x + T::from_usize(i) * self.dx + half,
            self.origin.y + T::from_usize(j) * self.dx,
            self.origin.z + T::from_usize(k) * self.dx + half,
        )
    }

    /// World position of the z-face `(i, j, k)`.
    #[inline]
    pub fn w_face_pos(&self, i: usize, j: usize, k: usize) -> Vec3<T> {
        let half = T::HALF * self.dx;
        Vec3::new(
            self.origin.x + T::from_usize(i) * self.dx + half,
            self.origin.y + T::from_usize(j) * self.dx + half,
            self.origin.z + T::from_usize(k) * self.dx,
        )
    }

    // -------------------------------------------------------------------
    // Interpolation
    // -------------------------------------------------------------------

    /// Trilinear interpolation of a cell-centred scalar field at an
    /// arbitrary world position.
    ///
    /// Cell-centred data has grid origin offset by `0.5*dx` in each axis.
    pub fn interpolate_cell_centered(&self, data: &[T], pos: Vec3<T>) -> T {
        let half = T::HALF * self.dx;
        let grid_origin = Vec3::new(
            self.origin.x + half,
            self.origin.y + half,
            self.origin.z + half,
        );
        let dims = (self.nx, self.ny, self.nz);
        Self::interpolate_on_grid(data, dims, grid_origin, self.dx, pos)
    }

    /// Trilinear interpolation of the staggered velocity field at an
    /// arbitrary world position.  Each component is interpolated on its
    /// own face-centred grid.
    pub fn interpolate_velocity(&self, pos: Vec3<T>) -> Vec3<T> {
        let half = T::HALF * self.dx;

        // vel_x grid: origin at (0, 0.5*dx, 0.5*dx)
        let u_origin = Vec3::new(self.origin.x, self.origin.y + half, self.origin.z + half);
        let u_dims = (self.nx + 1, self.ny, self.nz);
        let u = Self::interpolate_on_grid(&self.vel_x, u_dims, u_origin, self.dx, pos);

        // vel_y grid: origin at (0.5*dx, 0, 0.5*dx)
        let v_origin = Vec3::new(self.origin.x + half, self.origin.y, self.origin.z + half);
        let v_dims = (self.nx, self.ny + 1, self.nz);
        let v = Self::interpolate_on_grid(&self.vel_y, v_dims, v_origin, self.dx, pos);

        // vel_z grid: origin at (0.5*dx, 0.5*dx, 0)
        let w_origin = Vec3::new(self.origin.x + half, self.origin.y + half, self.origin.z);
        let w_dims = (self.nx, self.ny, self.nz + 1);
        let w = Self::interpolate_on_grid(&self.vel_z, w_dims, w_origin, self.dx, pos);

        Vec3::new(u, v, w)
    }

    /// Trilinear interpolation on a regular grid with the given dimensions,
    /// origin (position of the `(0,0,0)` sample), and spacing `dx`.
    pub(crate) fn interpolate_on_grid(
        data: &[T],
        dims: (usize, usize, usize),
        grid_origin: Vec3<T>,
        dx: T,
        pos: Vec3<T>,
    ) -> T {
        let inv_dx = dx.recip();
        let (sx, sy, sz) = dims;

        // Continuous grid coordinates.
        let gx = (pos.x - grid_origin.x) * inv_dx;
        let gy = (pos.y - grid_origin.y) * inv_dx;
        let gz = (pos.z - grid_origin.z) * inv_dx;

        // Lower-corner integer indices, clamped.
        let i0 = gx.floor().max(T::ZERO).min(T::from_usize(sx.saturating_sub(2))).to_usize();
        let j0 = gy.floor().max(T::ZERO).min(T::from_usize(sy.saturating_sub(2))).to_usize();
        let k0 = gz.floor().max(T::ZERO).min(T::from_usize(sz.saturating_sub(2))).to_usize();

        let i1 = (i0 + 1).min(sx - 1);
        let j1 = (j0 + 1).min(sy - 1);
        let k1 = (k0 + 1).min(sz - 1);

        // Fractional offsets.
        let fx = (gx - T::from_usize(i0)).max(T::ZERO).min(T::ONE);
        let fy = (gy - T::from_usize(j0)).max(T::ZERO).min(T::ONE);
        let fz = (gz - T::from_usize(k0)).max(T::ZERO).min(T::ONE);

        let one_fx = T::ONE - fx;
        let one_fy = T::ONE - fy;
        let one_fz = T::ONE - fz;

        // Fetch the 8 corner values.  Inline flat index to avoid needing
        // &self and to allow generic dims.
        let at = |i: usize, j: usize, k: usize| -> T {
            data[i + j * sx + k * sx * sy]
        };

        let c000 = at(i0, j0, k0);
        let c100 = at(i1, j0, k0);
        let c010 = at(i0, j1, k0);
        let c110 = at(i1, j1, k0);
        let c001 = at(i0, j0, k1);
        let c101 = at(i1, j0, k1);
        let c011 = at(i0, j1, k1);
        let c111 = at(i1, j1, k1);

        // Trilinear blend.
        let c00 = c000 * one_fx + c100 * fx;
        let c10 = c010 * one_fx + c110 * fx;
        let c01 = c001 * one_fx + c101 * fx;
        let c11 = c011 * one_fx + c111 * fx;

        let c0 = c00 * one_fy + c10 * fy;
        let c1 = c01 * one_fy + c11 * fy;

        c0 * one_fz + c1 * fz
    }

    // -------------------------------------------------------------------
    // Stencil operations
    // -------------------------------------------------------------------

    /// Divergence of the face-velocity field at cell centre `(i, j, k)`.
    ///
    /// ```text
    /// div = (u_{i+1,j,k} - u_{i,j,k}
    ///      + v_{i,j+1,k} - v_{i,j,k}
    ///      + w_{i,j,k+1} - w_{i,j,k}) / dx
    /// ```
    #[inline]
    pub fn divergence(&self, i: usize, j: usize, k: usize) -> T {
        let inv_dx = self.dx.recip();
        let du = self.vel_x[self.idx_u(i + 1, j, k)] - self.vel_x[self.idx_u(i, j, k)];
        let dv = self.vel_y[self.idx_v(i, j + 1, k)] - self.vel_y[self.idx_v(i, j, k)];
        let dw = self.vel_z[self.idx_w(i, j, k + 1)] - self.vel_z[self.idx_w(i, j, k)];
        (du + dv + dw) * inv_dx
    }

    /// Subtract the pressure gradient from the face velocities.
    ///
    /// Only updates faces between fluid/air cells (i.e. skips faces
    /// adjacent to solid cells).
    pub fn apply_pressure_gradient(&mut self, dt: T) {
        let inv_dx = self.dx.recip();
        let scale = dt * inv_dx;
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;

        // x-faces: indices i in [1, nx-1] (interior faces only)
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let left = self.idx(i - 1, j, k);
                    let right = self.idx(i, j, k);
                    let cl = self.cell_type[left];
                    let cr = self.cell_type[right];
                    // At least one side must be fluid or air, and neither
                    // side may be solid.
                    if cl.is_solid() || cr.is_solid() {
                        continue;
                    }
                    let face = self.idx_u(i, j, k);
                    self.vel_x[face] -= scale * (self.pressure[right] - self.pressure[left]);
                }
            }
        }

        // y-faces: indices j in [1, ny-1]
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let below = self.idx(i, j - 1, k);
                    let above = self.idx(i, j, k);
                    let cb = self.cell_type[below];
                    let ca = self.cell_type[above];
                    if cb.is_solid() || ca.is_solid() {
                        continue;
                    }
                    let face = self.idx_v(i, j, k);
                    self.vel_y[face] -= scale * (self.pressure[above] - self.pressure[below]);
                }
            }
        }

        // z-faces: indices k in [1, nz-1]
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let back = self.idx(i, j, k - 1);
                    let front = self.idx(i, j, k);
                    let cb = self.cell_type[back];
                    let cf = self.cell_type[front];
                    if cb.is_solid() || cf.is_solid() {
                        continue;
                    }
                    let face = self.idx_w(i, j, k);
                    self.vel_z[face] -= scale * (self.pressure[front] - self.pressure[back]);
                }
            }
        }
    }

    // -------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------

    /// Total number of cells.
    #[inline]
    pub fn num_cells(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Count cells of a given type.
    pub fn count_cells(&self, ct: CellType) -> usize {
        self.cell_type.iter().filter(|&&c| c == ct).count()
    }

    /// Zero all pressure and velocity arrays.
    pub fn reset(&mut self) {
        self.pressure.iter_mut().for_each(|v| *v = T::ZERO);
        self.vel_x.iter_mut().for_each(|v| *v = T::ZERO);
        self.vel_y.iter_mut().for_each(|v| *v = T::ZERO);
        self.vel_z.iter_mut().for_each(|v| *v = T::ZERO);
    }

    /// Mark all interior cells as `Fluid` and boundary cells as `Solid`.
    pub fn classify_cells_all_fluid(&mut self) {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let on_boundary = i == 0
                        || i == nx - 1
                        || j == 0
                        || j == ny - 1
                        || k == 0
                        || k == nz - 1;
                    let flat = self.idx(i, j, k);
                    self.cell_type[flat] = if on_boundary {
                        CellType::Solid
                    } else {
                        CellType::Fluid
                    };
                }
            }
        }
    }

    /// Access cell-centred data with clamped boundary indices.
    ///
    /// Accepts signed indices so callers can safely do `i-1` near edges.
    #[inline]
    pub fn sample_clamped(&self, data: &[T], i: i32, j: i32, k: i32) -> T {
        let ci = (i.max(0) as usize).min(self.nx - 1);
        let cj = (j.max(0) as usize).min(self.ny - 1);
        let ck = (k.max(0) as usize).min(self.nz - 1);
        data[self.idx(ci, cj, ck)]
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    type Grid = MACGrid<f64>;

    fn make_grid(nx: usize, ny: usize, nz: usize) -> Grid {
        Grid::new(nx, ny, nz, 1.0, Vec3::zero())
    }

    // --- 1. Construction / array sizes ---

    #[test]
    fn grid_construction_sizes() {
        let g = make_grid(4, 5, 6);
        assert_eq!(g.pressure.len(), 4 * 5 * 6);
        assert_eq!(g.cell_type.len(), 4 * 5 * 6);
        assert_eq!(g.vel_x.len(), 5 * 5 * 6);
        assert_eq!(g.vel_y.len(), 4 * 6 * 6);
        assert_eq!(g.vel_z.len(), 4 * 5 * 7);
        assert_eq!(g.vel_x_tmp.len(), g.vel_x.len());
        assert_eq!(g.vel_y_tmp.len(), g.vel_y.len());
        assert_eq!(g.vel_z_tmp.len(), g.vel_z.len());
        assert_eq!(g.pcg_r.len(), g.num_cells());
    }

    // --- 2. Indexing round-trip ---

    #[test]
    fn indexing_roundtrip() {
        let g = make_grid(7, 8, 9);
        for k in 0..g.nz {
            for j in 0..g.ny {
                for i in 0..g.nx {
                    let flat = g.idx(i, j, k);
                    assert_eq!(g.inv_idx(flat), (i, j, k));
                }
            }
        }
    }

    // --- 3. Cell centre positions ---

    #[test]
    fn cell_center_positions() {
        let g = Grid::new(4, 4, 4, 0.25, Vec3::new(1.0, 2.0, 3.0));
        let c = g.cell_center(0, 0, 0);
        let half = 0.5 * 0.25;
        assert!((c.x - (1.0 + half)).abs() < 1e-12);
        assert!((c.y - (2.0 + half)).abs() < 1e-12);
        assert!((c.z - (3.0 + half)).abs() < 1e-12);
    }

    // --- 4. Face positions ---

    #[test]
    fn u_face_at_integer_x() {
        let g = Grid::new(4, 4, 4, 1.0, Vec3::zero());
        // x-face at (i=2, j=1, k=1): x should be 2.0 (no half-cell offset in x)
        let p = g.u_face_pos(2, 1, 1);
        assert!((p.x - 2.0).abs() < 1e-12);
        // y and z should be at half-cell offsets
        assert!((p.y - 1.5).abs() < 1e-12);
        assert!((p.z - 1.5).abs() < 1e-12);
    }

    #[test]
    fn v_face_at_integer_y() {
        let g = Grid::new(4, 4, 4, 1.0, Vec3::zero());
        let p = g.v_face_pos(1, 3, 1);
        assert!((p.x - 1.5).abs() < 1e-12);
        assert!((p.y - 3.0).abs() < 1e-12);
        assert!((p.z - 1.5).abs() < 1e-12);
    }

    #[test]
    fn w_face_at_integer_z() {
        let g = Grid::new(4, 4, 4, 1.0, Vec3::zero());
        let p = g.w_face_pos(1, 1, 2);
        assert!((p.x - 1.5).abs() < 1e-12);
        assert!((p.y - 1.5).abs() < 1e-12);
        assert!((p.z - 2.0).abs() < 1e-12);
    }

    // --- 5. Divergence of constant velocity field = 0 ---

    #[test]
    fn divergence_constant_field() {
        let mut g = make_grid(4, 5, 6);
        // Set all face velocities to a constant.
        let c = 3.7;
        g.vel_x.iter_mut().for_each(|v| *v = c);
        g.vel_y.iter_mut().for_each(|v| *v = c);
        g.vel_z.iter_mut().for_each(|v| *v = c);

        for k in 0..g.nz {
            for j in 0..g.ny {
                for i in 0..g.nx {
                    let d = g.divergence(i, j, k);
                    assert!(d.abs() < 1e-12, "div != 0 at ({i},{j},{k}): {d}");
                }
            }
        }
    }

    // --- 6. Divergence of linear field u = x ---

    #[test]
    fn divergence_linear_u_field() {
        let dx = 0.5;
        let mut g = Grid::new(4, 4, 4, dx, Vec3::zero());
        // Set vel_x so that u at face (i,j,k) = i * dx  (position of that face).
        for k in 0..g.nz {
            for j in 0..g.ny {
                for i in 0..=g.nx {
                    let idx = g.idx_u(i, j, k);
                    g.vel_x[idx] = (i as f64) * dx;
                }
            }
        }
        // vel_y and vel_z stay 0 so their contribution is zero.

        for k in 0..g.nz {
            for j in 0..g.ny {
                for i in 0..g.nx {
                    let d = g.divergence(i, j, k);
                    // du/dx = (u_{i+1} - u_i)/dx = ((i+1)*dx - i*dx)/dx = 1
                    assert!(
                        (d - 1.0).abs() < 1e-12,
                        "expected divergence 1.0, got {d} at ({i},{j},{k})"
                    );
                }
            }
        }
    }

    // --- 7. Interpolation: cell-centered at cell center returns exact value ---

    #[test]
    fn interpolation_cell_centered_exact() {
        let dx = 0.5;
        let g = Grid::new(4, 4, 4, dx, Vec3::zero());

        // Fill pressure with unique values.
        let mut data = vec![0.0_f64; g.num_cells()];
        for k in 0..g.nz {
            for j in 0..g.ny {
                for i in 0..g.nx {
                    let idx = g.idx(i, j, k);
                    data[idx] = (i * 100 + j * 10 + k) as f64;
                }
            }
        }

        // Sample at each cell centre and expect the exact value back.
        for k in 0..g.nz {
            for j in 0..g.ny {
                for i in 0..g.nx {
                    let pos = g.cell_center(i, j, k);
                    let val = g.interpolate_cell_centered(&data, pos);
                    let expected = (i * 100 + j * 10 + k) as f64;
                    assert!(
                        (val - expected).abs() < 1e-10,
                        "mismatch at ({i},{j},{k}): expected {expected}, got {val}"
                    );
                }
            }
        }
    }

    // --- 8. Velocity interpolation at face center returns exact face value ---

    #[test]
    fn velocity_interpolation_at_face_exact() {
        let dx = 1.0;
        let mut g = Grid::new(4, 4, 4, dx, Vec3::zero());

        // Fill vel_x with unique values.
        for k in 0..g.nz {
            for j in 0..g.ny {
                for i in 0..=g.nx {
                    let idx = g.idx_u(i, j, k);
                    g.vel_x[idx] = (i * 100 + j * 10 + k) as f64;
                }
            }
        }

        // Sample velocity at each x-face centre and check the x-component.
        for k in 0..g.nz {
            for j in 0..g.ny {
                for i in 0..=g.nx {
                    let pos = g.u_face_pos(i, j, k);
                    let vel = g.interpolate_velocity(pos);
                    let expected = (i * 100 + j * 10 + k) as f64;
                    assert!(
                        (vel.x - expected).abs() < 1e-10,
                        "vel_x mismatch at face ({i},{j},{k}): expected {expected}, got {}",
                        vel.x
                    );
                }
            }
        }
    }

    // --- Helpers ---

    #[test]
    fn num_cells_and_count() {
        let g = make_grid(4, 5, 6);
        assert_eq!(g.num_cells(), 4 * 5 * 6);
        // All boundary cells are solid, rest are fluid.
        let n_interior = 2 * 3 * 4; // (4-2)*(5-2)*(6-2)
        assert_eq!(g.count_cells(CellType::Fluid), n_interior);
        assert_eq!(
            g.count_cells(CellType::Solid),
            g.num_cells() - n_interior
        );
        assert_eq!(g.count_cells(CellType::Air), 0);
    }

    #[test]
    fn reset_zeroes_fields() {
        let mut g = make_grid(3, 3, 3);
        g.pressure.iter_mut().for_each(|v| *v = 42.0);
        g.vel_x.iter_mut().for_each(|v| *v = 7.0);
        g.vel_y.iter_mut().for_each(|v| *v = -3.0);
        g.vel_z.iter_mut().for_each(|v| *v = 1.0);
        g.reset();
        assert!(g.pressure.iter().all(|&v| v == 0.0));
        assert!(g.vel_x.iter().all(|&v| v == 0.0));
        assert!(g.vel_y.iter().all(|&v| v == 0.0));
        assert!(g.vel_z.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn classify_cells_all_fluid_restores() {
        let mut g = make_grid(5, 5, 5);
        // Mess up cell types.
        g.cell_type.iter_mut().for_each(|c| *c = CellType::Air);
        g.classify_cells_all_fluid();
        let n_interior = 3 * 3 * 3;
        assert_eq!(g.count_cells(CellType::Fluid), n_interior);
        assert_eq!(
            g.count_cells(CellType::Solid),
            g.num_cells() - n_interior
        );
    }

    #[test]
    fn sample_clamped_out_of_bounds() {
        let g = make_grid(4, 4, 4);
        let mut data = vec![0.0_f64; g.num_cells()];
        // Set corners to known values.
        data[g.idx(0, 0, 0)] = 1.0;
        data[g.idx(3, 3, 3)] = 99.0;

        // Negative indices should clamp to 0.
        assert_eq!(g.sample_clamped(&data, -5, -5, -5), 1.0);
        // Large indices should clamp to max.
        assert_eq!(g.sample_clamped(&data, 100, 100, 100), 99.0);
    }

    #[test]
    fn cell_type_predicates() {
        assert!(CellType::Fluid.is_fluid());
        assert!(!CellType::Fluid.is_air());
        assert!(!CellType::Fluid.is_solid());

        assert!(!CellType::Air.is_fluid());
        assert!(CellType::Air.is_air());
        assert!(!CellType::Air.is_solid());

        assert!(!CellType::Solid.is_fluid());
        assert!(!CellType::Solid.is_air());
        assert!(CellType::Solid.is_solid());
    }
}
