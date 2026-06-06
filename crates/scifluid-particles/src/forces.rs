use scifluid_core::{Float, Vec3};
use noise::{NoiseFn, Perlin};

/// Force field types for visual particle effects.
pub enum ForceField<T: Float> {
    /// Constant gravity vector (e.g. (0, -9.81, 0)).
    Gravity(Vec3<T>),
    /// Velocity-proportional drag: a = -coefficient * vel.
    Drag { coefficient: T },
    /// Wind: applies drag toward a wind velocity.
    Wind { velocity: Vec3<T>, drag: T },
    /// Curl noise turbulence field.
    CurlNoise {
        frequency: T,
        amplitude: T,
        octaves: u32,
        time: T,
    },
    /// Point attractor with distance falloff.
    Attractor {
        position: Vec3<T>,
        strength: T,
        falloff: T,
    },
    /// Vortex around an axis.
    Vortex {
        axis: Vec3<T>,
        center: Vec3<T>,
        strength: T,
    },
}

impl<T: Float> ForceField<T> {
    /// Evaluate the force field at a given position/velocity/age, returning acceleration.
    pub fn evaluate(&self, pos: Vec3<T>, vel: Vec3<T>, _age: T) -> Vec3<T> {
        match self {
            ForceField::Gravity(g) => *g,

            ForceField::Drag { coefficient } => vel * (-*coefficient),

            ForceField::Wind { velocity, drag } => (*velocity - vel) * *drag,

            ForceField::CurlNoise {
                frequency,
                amplitude,
                octaves,
                time,
            } => curl_noise_3d(pos, *frequency, *amplitude, *octaves, *time),

            ForceField::Attractor {
                position,
                strength,
                falloff,
            } => {
                let delta = *position - pos;
                let dist_sq = delta.length_squared();
                if dist_sq < T::EPSILON {
                    return Vec3::zero();
                }
                let dist = dist_sq.sqrt();
                let dir = delta / dist;
                let atten = *strength / (T::ONE + dist.powf(*falloff));
                dir * atten
            }

            ForceField::Vortex {
                axis,
                center,
                strength,
            } => {
                let ax = axis.normalize();
                let to_particle = pos - *center;
                // Project out the axis component to get the radial vector
                let along = ax * to_particle.dot(ax);
                let radial = to_particle - along;
                let dist = radial.length();
                if dist < T::EPSILON {
                    return Vec3::zero();
                }
                // Tangent direction: axis cross radial
                let tangent = ax.cross(radial).normalize();
                tangent * (*strength / (T::ONE + dist))
            }
        }
    }
}

/// Compute curl noise at a point using central differences on 3D Perlin noise.
/// Uses three Perlin instances with different seeds for the three potential components,
/// then computes the curl of that vector field.
fn curl_noise_3d<T: Float>(
    pos: Vec3<T>,
    frequency: T,
    amplitude: T,
    octaves: u32,
    time: T,
) -> Vec3<T> {
    let eps = 0.001_f64;
    let px = pos.x.to_f64() * frequency.to_f64();
    let py = pos.y.to_f64() * frequency.to_f64();
    let pz = pos.z.to_f64() * frequency.to_f64();
    let t = time.to_f64();

    let perlin_a = Perlin::new(0);
    let perlin_b = Perlin::new(1);
    let perlin_c = Perlin::new(2);

    // Multi-octave noise sample (lacunarity=2, persistence=0.5)
    let sample = |perlin: &Perlin, x: f64, y: f64, z: f64| -> f64 {
        let mut value = 0.0;
        let mut amp = 1.0;
        let mut freq = 1.0;
        for _ in 0..octaves {
            value += amp * perlin.get([x * freq + t, y * freq, z * freq]);
            freq *= 2.0;
            amp *= 0.5;
        }
        value
    };

    // Central differences for curl:
    // curl_x = dFc/dy - dFb/dz
    // curl_y = dFa/dz - dFc/dx
    // curl_z = dFb/dx - dFa/dy
    let dfc_dy =
        (sample(&perlin_c, px, py + eps, pz) - sample(&perlin_c, px, py - eps, pz)) / (2.0 * eps);
    let dfb_dz =
        (sample(&perlin_b, px, py, pz + eps) - sample(&perlin_b, px, py, pz - eps)) / (2.0 * eps);

    let dfa_dz =
        (sample(&perlin_a, px, py, pz + eps) - sample(&perlin_a, px, py, pz - eps)) / (2.0 * eps);
    let dfc_dx =
        (sample(&perlin_c, px + eps, py, pz) - sample(&perlin_c, px - eps, py, pz)) / (2.0 * eps);

    let dfb_dx =
        (sample(&perlin_b, px + eps, py, pz) - sample(&perlin_b, px - eps, py, pz)) / (2.0 * eps);
    let dfa_dy =
        (sample(&perlin_a, px, py + eps, pz) - sample(&perlin_a, px, py - eps, pz)) / (2.0 * eps);

    Vec3::new(
        T::from_f64(dfc_dy - dfb_dz) * amplitude,
        T::from_f64(dfa_dz - dfc_dx) * amplitude,
        T::from_f64(dfb_dx - dfa_dy) * amplitude,
    )
}
