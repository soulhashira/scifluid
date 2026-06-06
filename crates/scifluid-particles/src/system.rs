use scifluid_core::{Float, Vec3};
use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::curves::{ColorCurve, SizeCurve};
use crate::emitter::Emitter;
use crate::forces::ForceField;
use crate::pool::ParticlePool;

/// Data for rendering a single particle.
pub struct ParticleRenderData<T: Float> {
    pub position: Vec3<T>,
    pub color: [T; 4],
    pub size: T,
}

/// Top-level particle effect system combining pool, emitters, forces, and curves.
pub struct ParticleEffectSystem<T: Float> {
    pub pool: ParticlePool<T>,
    pub emitters: Vec<Emitter<T>>,
    pub forces: Vec<ForceField<T>>,
    pub color_curve: Option<ColorCurve<T>>,
    pub size_curve: Option<SizeCurve<T>>,
    pub time: T,
    rng: SmallRng,
}

impl<T: Float> ParticleEffectSystem<T> {
    /// Create a new particle effect system with a given pool capacity and RNG seed.
    pub fn new(capacity: usize, seed: u64) -> Self {
        Self {
            pool: ParticlePool::new(capacity),
            emitters: Vec::new(),
            forces: Vec::new(),
            color_curve: None,
            size_curve: None,
            time: T::ZERO,
            rng: SmallRng::seed_from_u64(seed),
        }
    }

    /// Advance the simulation by `dt` seconds.
    ///
    /// 1. Emit new particles from all emitters.
    /// 2. For each alive particle: accumulate forces, integrate (symplectic Euler), age.
    /// 3. Evaluate color/size curves based on normalized age.
    /// 4. Kill expired particles.
    pub fn update(&mut self, dt: T) {
        self.time = self.time + dt;

        // 1. Emit from each emitter (split borrows via raw pointer to avoid aliasing)
        for i in 0..self.emitters.len() {
            let emitter_ptr = &mut self.emitters[i] as *mut Emitter<T>;
            // SAFETY: emitter_ptr does not alias pool or rng fields.
            unsafe {
                (*emitter_ptr).emit(&mut self.pool, dt, &mut self.rng);
            }
        }

        // 2-4. Integrate forces, age, evaluate curves, kill expired
        let pool = &mut self.pool;
        let len = pool.alive.len();
        for idx in 0..len {
            if !pool.alive[idx] {
                continue;
            }

            // Accumulate forces
            let mut accel = Vec3::zero();
            for force in &self.forces {
                accel = accel + force.evaluate(pool.pos[idx], pool.vel[idx], pool.age[idx]);
            }

            // Symplectic Euler: update velocity first, then position
            pool.vel[idx] = pool.vel[idx] + accel * dt;
            pool.pos[idx] = pool.pos[idx] + pool.vel[idx] * dt;

            // Age
            pool.age[idx] = pool.age[idx] + dt;

            // Normalized age for curves
            let t_norm = if pool.lifetime[idx] > T::EPSILON {
                (pool.age[idx] / pool.lifetime[idx]).clamp(T::ZERO, T::ONE)
            } else {
                T::ONE
            };

            // Color curve
            if let Some(ref curve) = self.color_curve {
                pool.color[idx] = curve.evaluate(t_norm);
            }

            // Size curve
            if let Some(ref curve) = self.size_curve {
                pool.size[idx] = curve.evaluate(t_norm);
            }

            // Kill expired particles
            if pool.age[idx] >= pool.lifetime[idx] {
                pool.alive[idx] = false;
                pool.alive_count -= 1;
            }
        }
    }

    /// Extract render data for all alive particles.
    pub fn render_data(&self) -> Vec<ParticleRenderData<T>> {
        let mut data = Vec::with_capacity(self.pool.alive_count);
        for idx in 0..self.pool.alive.len() {
            if self.pool.alive[idx] {
                data.push(ParticleRenderData {
                    position: self.pool.pos[idx],
                    color: self.pool.color[idx],
                    size: self.pool.size[idx],
                });
            }
        }
        data
    }

    /// Number of currently alive particles.
    pub fn alive_count(&self) -> usize {
        self.pool.alive_count
    }
}
