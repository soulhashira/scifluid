use scifluid_core::{Float, Vec3};

/// SPH solver configuration.
#[derive(Clone, Debug)]
pub struct SphConfig<T: Float> {
    /// Rest density (kg/m^3). Default: 1000 (water).
    pub rho_0: T,
    /// Smoothing length (m).
    pub smoothing_length: T,
    /// Particle spacing at rest (m). Typically h / 1.3.
    pub particle_spacing: T,
    /// Stiffness exponent for Tait EOS. Default: 7.
    pub gamma: T,
    /// Artificial speed of sound (m/s). Default: 10 * v_max.
    pub speed_of_sound: T,
    /// Artificial viscosity alpha. Default: 0.08.
    pub viscosity_alpha: T,
    /// XSPH correction factor. Default: 0.5. Set to 0 to disable.
    pub xsph_epsilon: T,
    /// CFL safety factor. Default: 0.4.
    pub cfl: T,
    /// Gravitational acceleration vector (m/s^2).
    pub gravity: Vec3<T>,
    /// Domain bounding box min.
    pub domain_min: Vec3<T>,
    /// Domain bounding box max.
    pub domain_max: Vec3<T>,
}

impl<T: Float> SphConfig<T> {
    /// Tait EOS pressure coefficient B = rho_0 * c_s^2 / gamma.
    pub fn pressure_coeff(&self) -> T {
        self.rho_0 * self.speed_of_sound * self.speed_of_sound / self.gamma
    }

    /// Support radius = support_factor * h. For Wendland/CubicSpline kernels: 2h.
    pub fn support_radius(&self) -> T {
        T::TWO * self.smoothing_length
    }
}

impl Default for SphConfig<f64> {
    fn default() -> Self {
        Self {
            rho_0: 1000.0,
            smoothing_length: 0.01,
            particle_spacing: 0.0077,
            gamma: 7.0,
            speed_of_sound: 20.0,
            viscosity_alpha: 0.08,
            xsph_epsilon: 0.5,
            cfl: 0.4,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            domain_min: Vec3::new(-0.1, -0.01, -0.1),
            domain_max: Vec3::new(0.3, 0.3, 0.1),
        }
    }
}

/// Particle type flag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParticleType {
    Fluid,
    Boundary,
}

/// Pre-sampled boundary particle (Akinci 2012).
#[derive(Clone, Debug)]
pub struct BoundaryParticle<T: Float> {
    pub position: Vec3<T>,
    /// Effective mass: psi_b = rho_0 * V_b.
    pub psi: T,
}

/// SOA particle state for SPH simulation.
#[derive(Clone, Debug)]
pub struct SphState<T: Float> {
    // ---- Per-particle arrays (fluid particles) ----
    pub position: Vec<Vec3<T>>,
    pub velocity: Vec<Vec3<T>>,
    pub acceleration: Vec<Vec3<T>>,
    pub density: Vec<T>,
    pub pressure: Vec<T>,
    pub mass: Vec<T>,
    pub particle_type: Vec<ParticleType>,

    // ---- Boundary particles ----
    pub boundary: Vec<BoundaryParticle<T>>,

    // ---- Simulation time ----
    pub time: T,
    pub step_count: usize,
}

impl<T: Float> SphState<T> {
    /// Number of fluid particles.
    pub fn fluid_count(&self) -> usize {
        self.position.len()
    }

    /// Create state with pre-allocated arrays for `n` fluid particles.
    pub fn with_capacity(n: usize) -> Self {
        Self {
            position: Vec::with_capacity(n),
            velocity: Vec::with_capacity(n),
            acceleration: Vec::with_capacity(n),
            density: Vec::with_capacity(n),
            pressure: Vec::with_capacity(n),
            mass: Vec::with_capacity(n),
            particle_type: Vec::with_capacity(n),
            boundary: Vec::new(),
            time: T::ZERO,
            step_count: 0,
        }
    }

    /// Add a fluid particle.
    pub fn add_fluid(&mut self, pos: Vec3<T>, vel: Vec3<T>, particle_mass: T) {
        self.position.push(pos);
        self.velocity.push(vel);
        self.acceleration.push(Vec3::zero());
        self.density.push(T::ZERO);
        self.pressure.push(T::ZERO);
        self.mass.push(particle_mass);
        self.particle_type.push(ParticleType::Fluid);
    }

    /// Add a boundary particle with position and effective mass.
    pub fn add_boundary(&mut self, pos: Vec3<T>, psi: T) {
        self.boundary.push(BoundaryParticle { position: pos, psi });
    }

    /// Create a block of fluid particles on a regular grid.
    pub fn add_fluid_block(
        &mut self,
        min: Vec3<T>,
        max: Vec3<T>,
        spacing: T,
        particle_mass: T,
    ) {
        let mut x = min.x;
        while x <= max.x {
            let mut y = min.y;
            while y <= max.y {
                let mut z = min.z;
                while z <= max.z {
                    self.add_fluid(Vec3::new(x, y, z), Vec3::zero(), particle_mass);
                    z += spacing;
                }
                y += spacing;
            }
            x += spacing;
        }
    }

    /// Sample boundary particles along a wall plane.
    /// Samples a grid of boundary particles with the given spacing.
    pub fn add_boundary_wall(
        &mut self,
        min: Vec3<T>,
        max: Vec3<T>,
        spacing: T,
        rho_0: T,
    ) {
        let volume = spacing * spacing * spacing;
        let psi = rho_0 * volume;
        let mut x = min.x;
        while x <= max.x {
            let mut y = min.y;
            while y <= max.y {
                let mut z = min.z;
                while z <= max.z {
                    self.add_boundary(Vec3::new(x, y, z), psi);
                    z += spacing;
                }
                y += spacing;
            }
            x += spacing;
        }
    }
}
