use scifluid_core::Vec3;

use crate::curves::{ColorCurve, SizeCurve};
use crate::emitter::{Emitter, PointEmitter, SphereEmitter, VolumeEmitter};
use crate::forces::ForceField;
use crate::system::ParticleEffectSystem;

/// Fire effect: upward cone emission with buoyancy, drag, curl noise turbulence,
/// orange-to-red color ramp, and grow-then-shrink size curve.
pub fn fire(position: Vec3<f64>) -> ParticleEffectSystem<f64> {
    let mut sys = ParticleEffectSystem::new(2000, 42);

    sys.emitters.push(Emitter::Point(PointEmitter {
        position,
        direction: Vec3::new(0.0, 1.0, 0.0),
        cone_angle: 0.3,
        speed_min: 1.0,
        speed_max: 3.0,
        rate: 200.0,
        lifetime_min: 0.5,
        lifetime_max: 1.5,
        accumulator: 0.0,
    }));

    sys.forces.push(ForceField::Gravity(Vec3::new(0.0, 1.5, 0.0)));
    sys.forces.push(ForceField::Drag { coefficient: 0.5 });
    sys.forces.push(ForceField::CurlNoise {
        frequency: 2.0,
        amplitude: 3.0,
        octaves: 2,
        time: 0.0,
    });

    sys.color_curve = Some(ColorCurve {
        keys: vec![
            (0.0, [1.0, 1.0, 0.3, 1.0]),
            (0.3, [1.0, 0.5, 0.0, 1.0]),
            (0.7, [0.8, 0.1, 0.0, 0.8]),
            (1.0, [0.2, 0.0, 0.0, 0.0]),
        ],
    });

    sys.size_curve = Some(SizeCurve {
        keys: vec![(0.0, 0.1), (0.2, 0.5), (0.6, 0.3), (1.0, 0.0)],
    });

    sys
}

/// Smoke effect: slow upward drift, gray with fade-out, expanding size.
pub fn smoke(position: Vec3<f64>) -> ParticleEffectSystem<f64> {
    let mut sys = ParticleEffectSystem::new(1000, 123);

    sys.emitters.push(Emitter::Point(PointEmitter {
        position,
        direction: Vec3::new(0.0, 1.0, 0.0),
        cone_angle: 0.5,
        speed_min: 0.3,
        speed_max: 1.0,
        rate: 80.0,
        lifetime_min: 2.0,
        lifetime_max: 4.0,
        accumulator: 0.0,
    }));

    sys.forces.push(ForceField::Gravity(Vec3::new(0.0, 0.3, 0.0)));
    sys.forces.push(ForceField::Drag { coefficient: 0.2 });
    sys.forces.push(ForceField::Wind {
        velocity: Vec3::new(0.5, 0.0, 0.0),
        drag: 0.1,
    });
    sys.forces.push(ForceField::CurlNoise {
        frequency: 1.0,
        amplitude: 1.5,
        octaves: 3,
        time: 0.0,
    });

    sys.color_curve = Some(ColorCurve {
        keys: vec![
            (0.0, [0.5, 0.5, 0.5, 0.6]),
            (0.5, [0.4, 0.4, 0.4, 0.4]),
            (1.0, [0.3, 0.3, 0.3, 0.0]),
        ],
    });

    sys.size_curve = Some(SizeCurve {
        keys: vec![(0.0, 0.2), (0.5, 0.8), (1.0, 1.5)],
    });

    sys
}

/// Sparks effect: fast particles with wide spray, gravity, small bright particles.
pub fn sparks(position: Vec3<f64>) -> ParticleEffectSystem<f64> {
    let mut sys = ParticleEffectSystem::new(500, 77);

    sys.emitters.push(Emitter::Point(PointEmitter {
        position,
        direction: Vec3::new(0.0, 1.0, 0.0),
        cone_angle: 1.0,
        speed_min: 3.0,
        speed_max: 8.0,
        rate: 150.0,
        lifetime_min: 0.3,
        lifetime_max: 0.8,
        accumulator: 0.0,
    }));

    sys.forces
        .push(ForceField::Gravity(Vec3::new(0.0, -9.81, 0.0)));
    sys.forces.push(ForceField::Drag { coefficient: 0.3 });

    sys.color_curve = Some(ColorCurve {
        keys: vec![
            (0.0, [1.0, 1.0, 0.8, 1.0]),
            (0.5, [1.0, 0.7, 0.2, 1.0]),
            (1.0, [0.5, 0.1, 0.0, 0.0]),
        ],
    });

    sys.size_curve = Some(SizeCurve {
        keys: vec![(0.0, 0.05), (1.0, 0.01)],
    });

    sys
}

/// Rain effect: downward volume emitter over an area with gravity and wind.
pub fn rain(area_min: Vec3<f64>, area_max: Vec3<f64>) -> ParticleEffectSystem<f64> {
    let mut sys = ParticleEffectSystem::new(5000, 999);

    sys.emitters.push(Emitter::Volume(VolumeEmitter {
        min: area_min,
        max: area_max,
        speed_min: 5.0,
        speed_max: 8.0,
        rate: 500.0,
        lifetime_min: 1.0,
        lifetime_max: 2.0,
        accumulator: 0.0,
    }));

    sys.forces
        .push(ForceField::Gravity(Vec3::new(0.0, -9.81, 0.0)));
    sys.forces.push(ForceField::Wind {
        velocity: Vec3::new(1.0, 0.0, 0.0),
        drag: 0.05,
    });

    sys.color_curve = Some(ColorCurve {
        keys: vec![
            (0.0, [0.6, 0.7, 0.9, 0.8]),
            (1.0, [0.4, 0.5, 0.7, 0.3]),
        ],
    });

    sys.size_curve = Some(SizeCurve {
        keys: vec![(0.0, 0.02), (1.0, 0.02)],
    });

    sys
}

/// Explosion effect: sphere burst with rapid outward expansion, then decay.
pub fn explosion(center: Vec3<f64>) -> ParticleEffectSystem<f64> {
    let mut sys = ParticleEffectSystem::new(3000, 666);

    sys.emitters.push(Emitter::Sphere(SphereEmitter {
        center,
        radius: 0.2,
        emit_surface: true,
        speed_min: 5.0,
        speed_max: 15.0,
        rate: 3000.0,
        lifetime_min: 0.5,
        lifetime_max: 2.0,
        accumulator: 0.0,
    }));

    sys.forces
        .push(ForceField::Gravity(Vec3::new(0.0, -3.0, 0.0)));
    sys.forces.push(ForceField::Drag { coefficient: 1.5 });

    sys.color_curve = Some(ColorCurve {
        keys: vec![
            (0.0, [1.0, 1.0, 0.9, 1.0]),
            (0.15, [1.0, 0.8, 0.2, 1.0]),
            (0.4, [1.0, 0.3, 0.0, 0.9]),
            (0.7, [0.3, 0.1, 0.0, 0.5]),
            (1.0, [0.1, 0.1, 0.1, 0.0]),
        ],
    });

    sys.size_curve = Some(SizeCurve {
        keys: vec![(0.0, 0.1), (0.1, 0.4), (0.5, 0.6), (1.0, 0.2)],
    });

    sys
}
