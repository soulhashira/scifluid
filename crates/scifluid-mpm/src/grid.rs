use scifluid_core::{Float, Vec3};

/// Background grid for MPM. Node-centered (NOT staggered like MAC).
/// All quantities live at cell corners.
pub struct MpmGrid<T: Float> {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: T,
    pub origin: Vec3<T>,
    /// Mass at each node. Length = (nx+1)*(ny+1)*(nz+1).
    pub mass: Vec<T>,
    /// Momentum at each node.
    pub momentum: Vec<Vec3<T>>,
    /// Velocity at each node.
    pub velocity: Vec<Vec3<T>>,
    /// Force at each node.
    pub force: Vec<Vec3<T>>,
}

impl<T: Float> MpmGrid<T> {
    /// Allocate node arrays for a grid with `nx * ny * nz` cells.
    pub fn new(nx: usize, ny: usize, nz: usize, dx: T, origin: Vec3<T>) -> Self {
        let n = (nx + 1) * (ny + 1) * (nz + 1);
        Self {
            nx,
            ny,
            nz,
            dx,
            origin,
            mass: vec![T::ZERO; n],
            momentum: vec![Vec3::zero(); n],
            velocity: vec![Vec3::zero(); n],
            force: vec![Vec3::zero(); n],
        }
    }

    /// Total number of nodes.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        (self.nx + 1) * (self.ny + 1) * (self.nz + 1)
    }

    /// Flat index for node (i, j, k).
    #[inline]
    pub fn node_idx(&self, i: usize, j: usize, k: usize) -> usize {
        i * (self.ny + 1) * (self.nz + 1) + j * (self.nz + 1) + k
    }

    /// World-space position of node (i, j, k).
    #[inline]
    pub fn node_pos(&self, i: usize, j: usize, k: usize) -> Vec3<T> {
        Vec3::new(
            self.origin.x + T::from_usize(i) * self.dx,
            self.origin.y + T::from_usize(j) * self.dx,
            self.origin.z + T::from_usize(k) * self.dx,
        )
    }

    /// Zero all node arrays (mass, momentum, velocity, force).
    pub fn reset(&mut self) {
        for v in self.mass.iter_mut() {
            *v = T::ZERO;
        }
        for v in self.momentum.iter_mut() {
            *v = Vec3::zero();
        }
        for v in self.velocity.iter_mut() {
            *v = Vec3::zero();
        }
        for v in self.force.iter_mut() {
            *v = Vec3::zero();
        }
    }

    /// Check if (i, j, k) is a valid node index.
    #[inline]
    pub fn in_bounds(&self, i: usize, j: usize, k: usize) -> bool {
        i <= self.nx && j <= self.ny && k <= self.nz
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_reset() {
        let mut grid = MpmGrid::<f64>::new(4, 4, 4, 1.0, Vec3::zero());
        // Set some values
        grid.mass[0] = 5.0;
        grid.momentum[0] = Vec3::new(1.0, 2.0, 3.0);
        grid.velocity[0] = Vec3::new(4.0, 5.0, 6.0);
        grid.force[0] = Vec3::new(7.0, 8.0, 9.0);

        grid.reset();

        for i in 0..grid.num_nodes() {
            assert_eq!(grid.mass[i], 0.0);
            assert_eq!(grid.momentum[i], Vec3::zero());
            assert_eq!(grid.velocity[i], Vec3::zero());
            assert_eq!(grid.force[i], Vec3::zero());
        }
    }

    #[test]
    fn grid_num_nodes() {
        let grid = MpmGrid::<f64>::new(4, 4, 4, 1.0, Vec3::zero());
        assert_eq!(grid.num_nodes(), 5 * 5 * 5);
    }

    #[test]
    fn grid_node_pos() {
        let grid = MpmGrid::<f64>::new(4, 4, 4, 0.5, Vec3::new(1.0, 2.0, 3.0));
        let pos = grid.node_pos(2, 3, 4);
        assert!((pos.x - 2.0).abs() < 1e-10);
        assert!((pos.y - 3.5).abs() < 1e-10);
        assert!((pos.z - 5.0).abs() < 1e-10);
    }

    #[test]
    fn grid_in_bounds() {
        let grid = MpmGrid::<f64>::new(4, 4, 4, 1.0, Vec3::zero());
        assert!(grid.in_bounds(0, 0, 0));
        assert!(grid.in_bounds(4, 4, 4));
        assert!(!grid.in_bounds(5, 0, 0));
        assert!(!grid.in_bounds(0, 5, 0));
        assert!(!grid.in_bounds(0, 0, 5));
    }
}
