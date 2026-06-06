pub mod pool;
pub mod emitter;
pub mod forces;
pub mod curves;
pub mod system;
pub mod presets;

pub use pool::ParticlePool;
pub use emitter::{Emitter, PointEmitter, SphereEmitter, VolumeEmitter};
pub use forces::ForceField;
pub use curves::{ColorCurve, SizeCurve};
pub use system::{ParticleEffectSystem, ParticleRenderData};
pub use presets::{fire, smoke, sparks, rain, explosion};

#[cfg(test)]
mod tests {
    use super::*;
    use scifluid_core::Vec3;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    // 1. Pool allocation and kill
    #[test]
    fn pool_allocate_and_kill() {
        let mut pool = ParticlePool::<f64>::new(100);
        let idx = pool.allocate().unwrap();
        assert!(pool.is_alive(idx));
        assert_eq!(pool.alive_count, 1);

        pool.kill(idx);
        assert!(!pool.is_alive(idx));
        assert_eq!(pool.alive_count, 0);
    }

    // 2. Pool compact
    #[test]
    fn pool_compact() {
        let mut pool = ParticlePool::<f64>::new(100);

        let indices: Vec<usize> = (0..5).map(|_| pool.allocate().unwrap()).collect();
        assert_eq!(pool.alive_count, 5);

        // Give distinct positions
        for (i, &idx) in indices.iter().enumerate() {
            pool.pos[idx] = Vec3::new(i as f64, 0.0, 0.0);
        }

        // Kill particles 1 and 3
        pool.kill(indices[1]);
        pool.kill(indices[3]);
        assert_eq!(pool.alive_count, 3);

        pool.compact();
        assert_eq!(pool.alive_count, 3);

        // First 3 slots should be alive
        for i in 0..3 {
            assert!(pool.is_alive(i), "Slot {} should be alive after compact", i);
        }
        // Remaining should be dead
        for i in 3..5 {
            assert!(!pool.is_alive(i), "Slot {} should be dead after compact", i);
        }
    }

    // 3. Point emitter produces particles
    #[test]
    fn point_emitter_produces_particles() {
        let mut pool = ParticlePool::<f64>::new(1000);
        let mut emitter = PointEmitter {
            position: Vec3::zero(),
            direction: Vec3::unit_y(),
            cone_angle: 0.3,
            speed_min: 1.0,
            speed_max: 2.0,
            rate: 100.0,
            lifetime_min: 1.0,
            lifetime_max: 2.0,
            accumulator: 0.0,
        };
        let mut rng = SmallRng::seed_from_u64(42);
        // Emit for 1 second in 10 steps of 0.1s
        for _ in 0..10 {
            emitter.emit(&mut pool, 0.1, &mut rng);
        }
        assert!(
            pool.alive_count >= 90,
            "Expected ~100 particles, got {}",
            pool.alive_count
        );
    }

    // 4. Sphere emitter particles on surface
    #[test]
    fn sphere_emitter_surface_distance() {
        let mut pool = ParticlePool::<f64>::new(1000);
        let center = Vec3::new(1.0, 2.0, 3.0);
        let radius = 5.0;
        let mut emitter = SphereEmitter {
            center,
            radius,
            emit_surface: true,
            speed_min: 0.0,
            speed_max: 0.0,
            rate: 100.0,
            lifetime_min: 1.0,
            lifetime_max: 1.0,
            accumulator: 0.0,
        };
        let mut rng = SmallRng::seed_from_u64(42);
        emitter.emit(&mut pool, 1.0, &mut rng);

        let mut checked = 0;
        for i in 0..pool.alive.len() {
            if pool.is_alive(i) {
                let dist = pool.pos[i].distance(center);
                assert!(
                    (dist - radius).abs() < 1e-10,
                    "Particle {} distance {} != radius {}",
                    i, dist, radius
                );
                checked += 1;
            }
        }
        assert!(checked > 0, "No alive particles found to check");
    }

    // 5. Color curve interpolation
    #[test]
    fn color_curve_interpolation() {
        let curve = ColorCurve {
            keys: vec![
                (0.0_f64, [1.0, 0.0, 0.0, 1.0]),
                (1.0, [0.0, 0.0, 1.0, 0.0]),
            ],
        };

        let c0 = curve.evaluate(0.0);
        assert!((c0[0] - 1.0).abs() < 1e-10);
        assert!((c0[2] - 0.0).abs() < 1e-10);

        let c1 = curve.evaluate(1.0);
        assert!((c1[0] - 0.0).abs() < 1e-10);
        assert!((c1[2] - 1.0).abs() < 1e-10);

        let cm = curve.evaluate(0.5);
        assert!((cm[0] - 0.5).abs() < 1e-10);
        assert!((cm[2] - 0.5).abs() < 1e-10);
        assert!((cm[3] - 0.5).abs() < 1e-10);
    }

    // 6. Size curve interpolation
    #[test]
    fn size_curve_interpolation() {
        let curve = SizeCurve {
            keys: vec![(0.0_f64, 1.0), (0.5, 2.0), (1.0, 0.0)],
        };

        assert!((curve.evaluate(0.0) - 1.0).abs() < 1e-10);
        assert!((curve.evaluate(0.5) - 2.0).abs() < 1e-10);
        assert!((curve.evaluate(1.0) - 0.0).abs() < 1e-10);
        assert!((curve.evaluate(0.25) - 1.5).abs() < 1e-10);
        assert!((curve.evaluate(0.75) - 1.0).abs() < 1e-10);
    }

    // 7. Fire preset runs without panic
    #[test]
    fn fire_preset_runs() {
        let mut sys = fire(Vec3::zero());
        for _ in 0..100 {
            sys.update(1.0 / 60.0);
        }
        // Should have spawned and possibly killed some particles
        let data = sys.render_data();
        assert!(!data.is_empty(), "Fire preset should have alive particles");
    }

    // 8. Explosion preset runs (burst + decay)
    #[test]
    fn explosion_preset_runs() {
        let mut sys = explosion(Vec3::zero());
        // Burst phase
        for _ in 0..10 {
            sys.update(1.0 / 60.0);
        }
        let peak = sys.alive_count();
        assert!(peak > 0, "Explosion should have particles after burst");

        // Stop emitting by clearing emitters, then let particles decay
        sys.emitters.clear();
        for _ in 0..300 {
            sys.update(1.0 / 60.0);
        }
        // All particles should have expired (max lifetime = 2.0s, 300 * 1/60 = 5s)
        assert!(
            sys.alive_count() < peak,
            "Explosion should decay after emitters stop (alive: {}, peak: {})",
            sys.alive_count(),
            peak
        );
    }

    // 9. Gravity force
    #[test]
    fn gravity_force() {
        let g = ForceField::Gravity(Vec3::new(0.0_f64, -9.81, 0.0));
        let accel = g.evaluate(Vec3::zero(), Vec3::zero(), 0.0);
        assert!((accel.y - (-9.81)).abs() < 1e-10);
        assert!(accel.x.abs() < 1e-10);
        assert!(accel.z.abs() < 1e-10);
    }

    // 10. Drag force opposes velocity direction
    #[test]
    fn drag_opposes_velocity() {
        let drag = ForceField::Drag {
            coefficient: 0.5_f64,
        };
        let vel = Vec3::new(10.0, 0.0, 0.0);
        let accel = drag.evaluate(Vec3::zero(), vel, 0.0);
        assert!(accel.x < 0.0, "Drag should oppose positive x velocity");
        assert!((accel.y).abs() < 1e-10);
    }

    // 11. Deterministic: same seed produces same result
    #[test]
    fn deterministic_same_seed() {
        let run = |seed: u64| -> Vec<Vec3<f64>> {
            let mut sys = ParticleEffectSystem::<f64>::new(500, seed);
            sys.emitters.push(Emitter::Point(PointEmitter {
                position: Vec3::zero(),
                direction: Vec3::unit_y(),
                cone_angle: 0.5,
                speed_min: 1.0,
                speed_max: 3.0,
                rate: 50.0,
                lifetime_min: 1.0,
                lifetime_max: 2.0,
                accumulator: 0.0,
            }));
            sys.forces
                .push(ForceField::Gravity(Vec3::new(0.0, -9.81, 0.0)));

            for _ in 0..20 {
                sys.update(1.0 / 60.0);
            }

            let data = sys.render_data();
            data.iter().map(|d| d.position).collect()
        };

        let result_a = run(12345);
        let result_b = run(12345);

        assert_eq!(result_a.len(), result_b.len(), "Same seed must produce same count");
        for (a, b) in result_a.iter().zip(result_b.iter()) {
            assert!(
                (a.x - b.x).abs() < 1e-10
                    && (a.y - b.y).abs() < 1e-10
                    && (a.z - b.z).abs() < 1e-10,
                "Same seed must produce identical positions: {:?} vs {:?}",
                a,
                b
            );
        }
    }
}
