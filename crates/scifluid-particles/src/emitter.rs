use scifluid_core::{Float, Vec3};
use rand::Rng;

use crate::pool::ParticlePool;

/// Emitter variant for spawning particles.
pub enum Emitter<T: Float> {
    Point(PointEmitter<T>),
    Sphere(SphereEmitter<T>),
    Volume(VolumeEmitter<T>),
}

impl<T: Float> Emitter<T> {
    /// Emit particles into the pool over a timestep.
    pub fn emit<R: Rng>(&mut self, pool: &mut ParticlePool<T>, dt: T, rng: &mut R) {
        match self {
            Emitter::Point(e) => e.emit(pool, dt, rng),
            Emitter::Sphere(e) => e.emit(pool, dt, rng),
            Emitter::Volume(e) => e.emit(pool, dt, rng),
        }
    }
}

/// Emits particles from a single point in a cone around a direction.
pub struct PointEmitter<T: Float> {
    pub position: Vec3<T>,
    pub direction: Vec3<T>,
    pub cone_angle: T,
    pub speed_min: T,
    pub speed_max: T,
    pub rate: T,
    pub lifetime_min: T,
    pub lifetime_max: T,
    pub accumulator: T,
}

/// Emits particles from a sphere surface or volume.
pub struct SphereEmitter<T: Float> {
    pub center: Vec3<T>,
    pub radius: T,
    pub emit_surface: bool,
    pub speed_min: T,
    pub speed_max: T,
    pub rate: T,
    pub lifetime_min: T,
    pub lifetime_max: T,
    pub accumulator: T,
}

/// Emits particles from an axis-aligned box volume.
pub struct VolumeEmitter<T: Float> {
    pub min: Vec3<T>,
    pub max: Vec3<T>,
    pub speed_min: T,
    pub speed_max: T,
    pub rate: T,
    pub lifetime_min: T,
    pub lifetime_max: T,
    pub accumulator: T,
}

/// Build an orthonormal basis where `w` aligns with the given direction.
fn build_basis<T: Float>(dir: Vec3<T>) -> (Vec3<T>, Vec3<T>, Vec3<T>) {
    let w = dir.normalize();
    // Pick a vector not parallel to w for the cross product
    let helper = if w.y.abs() < T::from_f64(0.999) {
        Vec3::new(T::ZERO, T::ONE, T::ZERO)
    } else {
        Vec3::new(T::ONE, T::ZERO, T::ZERO)
    };
    let u = w.cross(helper).normalize();
    let v = w.cross(u);
    (u, v, w)
}

fn lerp_scalar<T: Float>(a: T, b: T, t: T) -> T {
    a + (b - a) * t
}

impl<T: Float> PointEmitter<T> {
    pub fn emit<R: Rng>(&mut self, pool: &mut ParticlePool<T>, dt: T, rng: &mut R) {
        self.accumulator = self.accumulator + self.rate * dt;
        let count = self.accumulator.floor().to_usize();
        self.accumulator = self.accumulator - T::from_usize(count);

        let (u, v, w) = build_basis(self.direction);
        let cos_cone = self.cone_angle.cos();

        for _ in 0..count {
            if let Some(idx) = pool.allocate() {
                // Uniform cone sampling
                let r1: f64 = rng.r#gen();
                let cos_theta = T::ONE - T::from_f64(r1) * (T::ONE - cos_cone);
                let sin_theta = (T::ONE - cos_theta * cos_theta).sqrt();
                let r2: f64 = rng.r#gen();
                let phi = T::from_f64(r2) * T::TAU;

                let local_x = sin_theta * phi.cos();
                let local_y = sin_theta * phi.sin();
                let local_z = cos_theta;

                let dir = u * local_x + v * local_y + w * local_z;

                let r3: f64 = rng.r#gen();
                let speed = lerp_scalar(self.speed_min, self.speed_max, T::from_f64(r3));

                pool.pos[idx] = self.position;
                pool.vel[idx] = dir * speed;
                pool.age[idx] = T::ZERO;

                let r4: f64 = rng.r#gen();
                pool.lifetime[idx] =
                    lerp_scalar(self.lifetime_min, self.lifetime_max, T::from_f64(r4));
            }
        }
    }
}

impl<T: Float> SphereEmitter<T> {
    pub fn emit<R: Rng>(&mut self, pool: &mut ParticlePool<T>, dt: T, rng: &mut R) {
        self.accumulator = self.accumulator + self.rate * dt;
        let count = self.accumulator.floor().to_usize();
        self.accumulator = self.accumulator - T::from_usize(count);

        for _ in 0..count {
            if let Some(idx) = pool.allocate() {
                // Uniform random direction on the unit sphere
                let r1: f64 = rng.r#gen();
                let r2: f64 = rng.r#gen();
                let theta = T::from_f64(r1) * T::TAU;
                let cos_phi = T::ONE - T::TWO * T::from_f64(r2);
                let sin_phi = (T::ONE - cos_phi * cos_phi).sqrt();

                let dir = Vec3::new(
                    sin_phi * theta.cos(),
                    sin_phi * theta.sin(),
                    cos_phi,
                );

                let r = if self.emit_surface {
                    self.radius
                } else {
                    let r3: f64 = rng.r#gen();
                    self.radius * T::from_f64(r3).cbrt()
                };

                pool.pos[idx] = self.center + dir * r;

                let r4: f64 = rng.r#gen();
                let speed = lerp_scalar(self.speed_min, self.speed_max, T::from_f64(r4));
                pool.vel[idx] = dir * speed;
                pool.age[idx] = T::ZERO;

                let r5: f64 = rng.r#gen();
                pool.lifetime[idx] =
                    lerp_scalar(self.lifetime_min, self.lifetime_max, T::from_f64(r5));
            }
        }
    }
}

impl<T: Float> VolumeEmitter<T> {
    pub fn emit<R: Rng>(&mut self, pool: &mut ParticlePool<T>, dt: T, rng: &mut R) {
        self.accumulator = self.accumulator + self.rate * dt;
        let count = self.accumulator.floor().to_usize();
        self.accumulator = self.accumulator - T::from_usize(count);

        for _ in 0..count {
            if let Some(idx) = pool.allocate() {
                let r1: f64 = rng.r#gen();
                let r2: f64 = rng.r#gen();
                let r3: f64 = rng.r#gen();

                pool.pos[idx] = Vec3::new(
                    lerp_scalar(self.min.x, self.max.x, T::from_f64(r1)),
                    lerp_scalar(self.min.y, self.max.y, T::from_f64(r2)),
                    lerp_scalar(self.min.z, self.max.z, T::from_f64(r3)),
                );

                // Downward velocity for volume emitters (rain-like default)
                let r4: f64 = rng.r#gen();
                let speed = lerp_scalar(self.speed_min, self.speed_max, T::from_f64(r4));
                pool.vel[idx] = Vec3::new(T::ZERO, -T::ONE, T::ZERO) * speed;
                pool.age[idx] = T::ZERO;

                let r5: f64 = rng.r#gen();
                pool.lifetime[idx] =
                    lerp_scalar(self.lifetime_min, self.lifetime_max, T::from_f64(r5));
            }
        }
    }
}
