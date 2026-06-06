use scifluid_core::{Float, Mat3, Vec3};

use crate::constitutive::Material;
use crate::grid::MpmGrid;

/// Complete MPM simulation state: particles + grid.
pub struct MpmState<T: Float> {
    /// Particle positions.
    pub pos: Vec<Vec3<T>>,
    /// Particle velocities.
    pub vel: Vec<Vec3<T>>,
    /// APIC affine matrix C for each particle.
    pub affine: Vec<Mat3<T>>,
    /// Deformation gradient F for each particle.
    pub deformation_grad: Vec<Mat3<T>>,
    /// Particle masses.
    pub mass: Vec<T>,
    /// Initial volume per particle.
    pub vol0: Vec<T>,
    /// Material index per particle (into `materials`).
    pub material: Vec<usize>,
    /// Table of material models.
    pub materials: Vec<Material<T>>,
    /// Background grid.
    pub grid: MpmGrid<T>,
    /// Current simulation time.
    pub time: T,
    /// Number of steps taken.
    pub step_count: usize,
}

impl<T: Float> MpmState<T> {
    /// Create a new empty state with the given grid dimensions.
    pub fn new(
        grid_nx: usize,
        grid_ny: usize,
        grid_nz: usize,
        grid_dx: T,
        grid_origin: Vec3<T>,
    ) -> Self {
        Self {
            pos: Vec::new(),
            vel: Vec::new(),
            affine: Vec::new(),
            deformation_grad: Vec::new(),
            mass: Vec::new(),
            vol0: Vec::new(),
            material: Vec::new(),
            materials: Vec::new(),
            grid: MpmGrid::new(grid_nx, grid_ny, grid_nz, grid_dx, grid_origin),
            time: T::ZERO,
            step_count: 0,
        }
    }

    /// Number of particles.
    #[inline]
    pub fn particle_count(&self) -> usize {
        self.pos.len()
    }

    /// Add a single particle.
    pub fn add_particle(
        &mut self,
        pos: Vec3<T>,
        vel: Vec3<T>,
        mass: T,
        vol0: T,
        material_id: usize,
    ) {
        self.pos.push(pos);
        self.vel.push(vel);
        self.affine.push(Mat3::zero());
        self.deformation_grad.push(Mat3::identity());
        self.mass.push(mass);
        self.vol0.push(vol0);
        self.material.push(material_id);
    }

    /// Seed a block of particles in axis-aligned box [min, max] at 2x2x2 ppc.
    ///
    /// `spacing` is the particle spacing (typically dx / 2).
    /// `density` is used to compute particle mass = density * vol_per_particle.
    /// `material_id` indexes into `self.materials`.
    pub fn add_particle_block(
        &mut self,
        min: Vec3<T>,
        max: Vec3<T>,
        spacing: T,
        density: T,
        material_id: usize,
    ) {
        let vol_per_particle = spacing * spacing * spacing;
        let mass_per_particle = density * vol_per_particle;

        let half_sp = spacing * T::HALF;
        let mut x = min.x + half_sp;
        while x < max.x {
            let mut y = min.y + half_sp;
            while y < max.y {
                let mut z = min.z + half_sp;
                while z < max.z {
                    self.add_particle(
                        Vec3::new(x, y, z),
                        Vec3::zero(),
                        mass_per_particle,
                        vol_per_particle,
                        material_id,
                    );
                    z += spacing;
                }
                y += spacing;
            }
            x += spacing;
        }
    }
}
