use scifluid_core::{ConstitutiveModel, Float, Mat3, Vec3};

use crate::svd::{polar_decomposition, svd3};

// ---------------------------------------------------------------------------
// NeoHookean
// ---------------------------------------------------------------------------

/// Neo-Hookean hyperelastic material.
///
/// P = mu*(F - F^{-T}) + lambda*ln(J)*F^{-T}
#[derive(Clone, Debug)]
pub struct NeoHookean<T: Float> {
    pub mu: T,
    pub lambda: T,
}

impl<T: Float> NeoHookean<T> {
    pub fn new(mu: T, lambda: T) -> Self {
        Self { mu, lambda }
    }

    /// Create from Young's modulus E and Poisson's ratio nu.
    pub fn from_youngs(e: T, nu: T) -> Self {
        let mu = e / (T::TWO * (T::ONE + nu));
        let lambda = e * nu / ((T::ONE + nu) * (T::ONE - T::TWO * nu));
        Self { mu, lambda }
    }
}

impl<T: Float> ConstitutiveModel<T> for NeoHookean<T> {
    fn stress(&self, f: &Mat3<T>) -> Mat3<T> {
        let j = f.determinant();
        let f_inv_t = f.inverse().transpose();
        let ln_j = j.abs().ln();
        // P = mu*(F - F^{-T}) + lambda*ln(J)*F^{-T}
        *f * self.mu - f_inv_t * self.mu + f_inv_t * (self.lambda * ln_j)
    }

    fn return_mapping(&mut self, f: Mat3<T>) -> Mat3<T> {
        // Purely elastic -- no return mapping needed
        f
    }

    fn energy_density(&self, f: &Mat3<T>) -> T {
        let j = f.determinant();
        let ln_j = j.abs().ln();
        let ft_f = f.transpose() * *f;
        let tr_ftf = ft_f.trace();
        // Psi = mu/2*(tr(F^T F) - 3) - mu*ln(J) + lambda/2*ln(J)^2
        self.mu * T::HALF * (tr_ftf - T::THREE) - self.mu * ln_j
            + self.lambda * T::HALF * ln_j * ln_j
    }

    fn wave_speed(&self, density: T) -> T {
        // K = lambda + 2*mu/3
        let k = self.lambda + T::TWO * self.mu / T::THREE;
        let four_thirds_mu = T::from_f64(4.0 / 3.0) * self.mu;
        ((k + four_thirds_mu) / density).sqrt()
    }

    fn name(&self) -> &'static str {
        "NeoHookean"
    }
}

// ---------------------------------------------------------------------------
// FixedCorotated
// ---------------------------------------------------------------------------

/// Fixed corotated elastic material.
///
/// P = 2*mu*(F - R) + lambda*(J - 1)*J*F^{-T}
/// where R is the rotation from polar decomposition F = R*S.
#[derive(Clone, Debug)]
pub struct FixedCorotated<T: Float> {
    pub mu: T,
    pub lambda: T,
}

impl<T: Float> FixedCorotated<T> {
    pub fn new(mu: T, lambda: T) -> Self {
        Self { mu, lambda }
    }

    pub fn from_youngs(e: T, nu: T) -> Self {
        let mu = e / (T::TWO * (T::ONE + nu));
        let lambda = e * nu / ((T::ONE + nu) * (T::ONE - T::TWO * nu));
        Self { mu, lambda }
    }
}

impl<T: Float> ConstitutiveModel<T> for FixedCorotated<T> {
    fn stress(&self, f: &Mat3<T>) -> Mat3<T> {
        let j = f.determinant();
        let (r, _s) = polar_decomposition(f);
        let f_inv_t = f.inverse().transpose();
        // P = 2*mu*(F - R) + lambda*(J - 1)*J*F^{-T}
        (*f - r) * (T::TWO * self.mu) + f_inv_t * (self.lambda * (j - T::ONE) * j)
    }

    fn return_mapping(&mut self, f: Mat3<T>) -> Mat3<T> {
        // Purely elastic
        f
    }

    fn energy_density(&self, f: &Mat3<T>) -> T {
        let j = f.determinant();
        let (r, _) = polar_decomposition(f);
        let diff = *f - r;
        let fr_norm_sq = diff.frobenius_norm_squared();
        // Psi = mu * ||F - R||_F^2 + lambda/2 * (J - 1)^2
        self.mu * fr_norm_sq + self.lambda * T::HALF * (j - T::ONE) * (j - T::ONE)
    }

    fn wave_speed(&self, density: T) -> T {
        let k = self.lambda + T::TWO * self.mu / T::THREE;
        let four_thirds_mu = T::from_f64(4.0 / 3.0) * self.mu;
        ((k + four_thirds_mu) / density).sqrt()
    }

    fn name(&self) -> &'static str {
        "FixedCorotated"
    }
}

// ---------------------------------------------------------------------------
// DruckerPrager (elastoplastic granular)
// ---------------------------------------------------------------------------

/// Drucker-Prager elastoplastic model for granular materials.
///
/// Uses SVD-based return mapping in log-strain space.
#[derive(Clone, Debug)]
pub struct DruckerPrager<T: Float> {
    pub mu: T,
    pub lambda: T,
    pub friction_angle: T,
}

impl<T: Float> DruckerPrager<T> {
    pub fn new(mu: T, lambda: T, friction_angle: T) -> Self {
        Self {
            mu,
            lambda,
            friction_angle,
        }
    }

    pub fn from_youngs(e: T, nu: T, friction_angle: T) -> Self {
        let mu = e / (T::TWO * (T::ONE + nu));
        let lambda = e * nu / ((T::ONE + nu) * (T::ONE - T::TWO * nu));
        Self {
            mu,
            lambda,
            friction_angle,
        }
    }

    /// Compute the friction coefficient alpha from the friction angle.
    fn alpha(&self) -> T {
        let sin_phi = self.friction_angle.sin();
        let sqrt_two_thirds = T::from_f64((2.0_f64 / 3.0).sqrt());
        T::TWO * sqrt_two_thirds * sin_phi / (T::THREE - sin_phi)
    }
}

impl<T: Float> ConstitutiveModel<T> for DruckerPrager<T> {
    fn stress(&self, f: &Mat3<T>) -> Mat3<T> {
        // Use SVD: F = U * diag(sigma) * V^T
        let (u, sigma, v) = svd3(f);

        // Log strain
        let eps = Vec3::new(sigma.x.ln(), sigma.y.ln(), sigma.z.ln());
        let eps_trace = eps.x + eps.y + eps.z;

        // Kirchhoff stress in principal space
        let tau = Vec3::new(
            T::TWO * self.mu * eps.x + self.lambda * eps_trace,
            T::TWO * self.mu * eps.y + self.lambda * eps_trace,
            T::TWO * self.mu * eps.z + self.lambda * eps_trace,
        );

        // Convert to first Piola-Kirchhoff: P = U * diag(tau/sigma) * V^T
        let p_diag = Vec3::new(
            if sigma.x > T::from_f64(1e-10) {
                tau.x / sigma.x
            } else {
                T::ZERO
            },
            if sigma.y > T::from_f64(1e-10) {
                tau.y / sigma.y
            } else {
                T::ZERO
            },
            if sigma.z > T::from_f64(1e-10) {
                tau.z / sigma.z
            } else {
                T::ZERO
            },
        );

        let diag_mat = Mat3::new(
            p_diag.x, T::ZERO, T::ZERO,
            T::ZERO, p_diag.y, T::ZERO,
            T::ZERO, T::ZERO, p_diag.z,
        );

        u * diag_mat * v.transpose()
    }

    fn return_mapping(&mut self, f: Mat3<T>) -> Mat3<T> {
        let (u, sigma, v) = svd3(&f);

        // Log strain
        let eps = Vec3::new(sigma.x.ln(), sigma.y.ln(), sigma.z.ln());
        let eps_trace = eps.x + eps.y + eps.z;

        // Deviatoric part
        let eps_mean = eps_trace / T::THREE;
        let eps_dev = Vec3::new(eps.x - eps_mean, eps.y - eps_mean, eps.z - eps_mean);
        let eps_dev_norm = eps_dev.length();

        let alpha = self.alpha();

        // Yield function: f = ||eps_dev|| + alpha * eps_trace
        let yield_f = eps_dev_norm + alpha * eps_trace;

        let new_sigma = if eps_dev_norm < T::from_f64(1e-10) || yield_f <= T::ZERO {
            // Elastic or zero deviatoric: no projection needed
            sigma
        } else if eps_trace > T::ZERO {
            // Tensile: project to zero
            Vec3::new(T::ONE, T::ONE, T::ONE)
        } else {
            // Project onto the yield surface
            let delta_gamma = yield_f / (T::TWO * self.mu + T::from_f64(9.0) * self.lambda * alpha * alpha / (T::TWO * self.mu));
            let new_eps = Vec3::new(
                eps.x - delta_gamma * eps_dev.x / eps_dev_norm,
                eps.y - delta_gamma * eps_dev.y / eps_dev_norm,
                eps.z - delta_gamma * eps_dev.z / eps_dev_norm,
            );
            Vec3::new(new_eps.x.exp(), new_eps.y.exp(), new_eps.z.exp())
        };

        let sigma_mat = Mat3::new(
            new_sigma.x, T::ZERO, T::ZERO,
            T::ZERO, new_sigma.y, T::ZERO,
            T::ZERO, T::ZERO, new_sigma.z,
        );
        u * sigma_mat * v.transpose()
    }

    fn energy_density(&self, f: &Mat3<T>) -> T {
        let (_, sigma, _) = svd3(f);
        let eps = Vec3::new(sigma.x.ln(), sigma.y.ln(), sigma.z.ln());
        let eps_trace = eps.x + eps.y + eps.z;
        let eps_sq = eps.x * eps.x + eps.y * eps.y + eps.z * eps.z;
        self.mu * eps_sq + self.lambda * T::HALF * eps_trace * eps_trace
    }

    fn wave_speed(&self, density: T) -> T {
        let k = self.lambda + T::TWO * self.mu / T::THREE;
        let four_thirds_mu = T::from_f64(4.0 / 3.0) * self.mu;
        ((k + four_thirds_mu) / density).sqrt()
    }

    fn name(&self) -> &'static str {
        "DruckerPrager"
    }
}

// ---------------------------------------------------------------------------
// EosFluid (equation-of-state fluid)
// ---------------------------------------------------------------------------

/// Equation-of-state fluid material (weakly compressible).
///
/// P = bulk_modulus * (J - 1) * J * F^{-T} (simplified)
/// Return mapping strips rotation and shear: F -> I * J^{1/3}.
#[derive(Clone, Debug)]
pub struct EosFluid<T: Float> {
    pub bulk_modulus: T,
    pub gamma: T,
    pub rho_0: T,
}

impl<T: Float> EosFluid<T> {
    pub fn new(bulk_modulus: T, gamma: T, rho_0: T) -> Self {
        Self {
            bulk_modulus,
            gamma,
            rho_0,
        }
    }
}

impl<T: Float> ConstitutiveModel<T> for EosFluid<T> {
    fn stress(&self, f: &Mat3<T>) -> Mat3<T> {
        let j = f.determinant();
        let f_inv_t = f.inverse().transpose();
        // P = bulk_modulus * (J - 1) * J * F^{-T}
        f_inv_t * (self.bulk_modulus * (j - T::ONE) * j)
    }

    fn return_mapping(&mut self, f: Mat3<T>) -> Mat3<T> {
        // Strip rotation and shear: F -> I * J^{1/3}
        let j = f.determinant();
        let j_abs = j.abs();
        let scale = j_abs.powf(T::ONE / T::THREE);
        Mat3::identity() * scale
    }

    fn energy_density(&self, f: &Mat3<T>) -> T {
        let j = f.determinant();
        // Psi = bulk_modulus/2 * (J - 1)^2
        self.bulk_modulus * T::HALF * (j - T::ONE) * (j - T::ONE)
    }

    fn wave_speed(&self, density: T) -> T {
        (self.bulk_modulus / density).sqrt()
    }

    fn name(&self) -> &'static str {
        "EosFluid"
    }
}

// ---------------------------------------------------------------------------
// Material enum
// ---------------------------------------------------------------------------

/// Material enum that delegates to concrete constitutive models.
#[derive(Clone, Debug)]
pub enum Material<T: Float> {
    NeoHookean(NeoHookean<T>),
    FixedCorotated(FixedCorotated<T>),
    DruckerPrager(DruckerPrager<T>),
    EosFluid(EosFluid<T>),
}

impl<T: Float> ConstitutiveModel<T> for Material<T> {
    fn stress(&self, f: &Mat3<T>) -> Mat3<T> {
        match self {
            Material::NeoHookean(m) => m.stress(f),
            Material::FixedCorotated(m) => m.stress(f),
            Material::DruckerPrager(m) => m.stress(f),
            Material::EosFluid(m) => m.stress(f),
        }
    }

    fn return_mapping(&mut self, f: Mat3<T>) -> Mat3<T> {
        match self {
            Material::NeoHookean(m) => m.return_mapping(f),
            Material::FixedCorotated(m) => m.return_mapping(f),
            Material::DruckerPrager(m) => m.return_mapping(f),
            Material::EosFluid(m) => m.return_mapping(f),
        }
    }

    fn energy_density(&self, f: &Mat3<T>) -> T {
        match self {
            Material::NeoHookean(m) => m.energy_density(f),
            Material::FixedCorotated(m) => m.energy_density(f),
            Material::DruckerPrager(m) => m.energy_density(f),
            Material::EosFluid(m) => m.energy_density(f),
        }
    }

    fn wave_speed(&self, density: T) -> T {
        match self {
            Material::NeoHookean(m) => m.wave_speed(density),
            Material::FixedCorotated(m) => m.wave_speed(density),
            Material::DruckerPrager(m) => m.wave_speed(density),
            Material::EosFluid(m) => m.wave_speed(density),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Material::NeoHookean(m) => m.name(),
            Material::FixedCorotated(m) => m.name(),
            Material::DruckerPrager(m) => m.name(),
            Material::EosFluid(m) => m.name(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neohookean_stress_at_identity() {
        let nh = NeoHookean::<f64>::new(1.0, 1.0);
        let f = Mat3::<f64>::identity();
        let p = nh.stress(&f);

        // At F = I: J = 1, ln(J) = 0, F^{-T} = I
        // P = mu*(I - I) + lambda*0*I = 0
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    p.at(r, c).abs() < 1e-10,
                    "P({},{}) = {} should be 0",
                    r,
                    c,
                    p.at(r, c)
                );
            }
        }
    }

    #[test]
    fn neohookean_stress_under_uniaxial_stretch() {
        let mu = 100.0_f64;
        let lambda = 50.0_f64;
        let nh = NeoHookean::new(mu, lambda);

        // Uniaxial stretch: F = diag(1.1, 1.0, 1.0)
        let stretch = 1.1_f64;
        let f = Mat3::new(
            stretch, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        );
        let p = nh.stress(&f);
        let j = f.determinant();
        let ln_j = j.ln();

        // P_11 = mu*(F_11 - 1/F_11) + lambda*ln(J)/F_11
        let expected_p11 = mu * (stretch - 1.0 / stretch) + lambda * ln_j / stretch;
        assert!(
            (p.at(0, 0) - expected_p11).abs() < 1e-8,
            "P_11 = {}, expected {}",
            p.at(0, 0),
            expected_p11
        );

        // Off-diagonal should be zero for diagonal F
        assert!(p.at(0, 1).abs() < 1e-10);
        assert!(p.at(1, 0).abs() < 1e-10);
    }

    #[test]
    fn neohookean_from_youngs() {
        let e = 1000.0_f64;
        let nu = 0.3;
        let nh = NeoHookean::from_youngs(e, nu);

        let expected_mu = e / (2.0 * (1.0 + nu));
        let expected_lambda = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));

        assert!((nh.mu - expected_mu).abs() < 1e-10);
        assert!((nh.lambda - expected_lambda).abs() < 1e-10);
    }

    #[test]
    fn material_enum_delegation() {
        let nh = NeoHookean::<f64>::new(100.0, 50.0);
        let mat = Material::NeoHookean(nh.clone());

        let f = Mat3::new(
            1.1, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        );

        let p_direct = nh.stress(&f);
        let p_enum = mat.stress(&f);

        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (p_direct.at(r, c) - p_enum.at(r, c)).abs() < 1e-12,
                    "Mismatch at ({},{}): {} vs {}",
                    r,
                    c,
                    p_direct.at(r, c),
                    p_enum.at(r, c)
                );
            }
        }
    }

    #[test]
    fn neohookean_energy_at_identity() {
        let nh = NeoHookean::<f64>::new(1.0, 1.0);
        let f = Mat3::<f64>::identity();
        let psi = nh.energy_density(&f);
        // At F = I: tr(I) - 3 = 0, ln(1) = 0, so Psi = 0
        assert!(psi.abs() < 1e-10, "Energy at identity = {}", psi);
    }

    #[test]
    fn fixed_corotated_stress_at_identity() {
        let fc = FixedCorotated::<f64>::new(100.0, 50.0);
        let f = Mat3::<f64>::identity();
        let p = fc.stress(&f);

        // At F = I: R = I, J = 1
        // P = 2*mu*(I - I) + lambda*(1-1)*1*I = 0
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    p.at(r, c).abs() < 1e-8,
                    "FixedCorotated P({},{}) = {} should be 0",
                    r,
                    c,
                    p.at(r, c)
                );
            }
        }
    }

    #[test]
    fn eos_fluid_return_mapping() {
        let mut fluid = EosFluid::<f64>::new(1000.0, 7.0, 1000.0);

        // Start with some deformed F
        let f = Mat3::new(
            1.5, 0.3, 0.0,
            0.1, 0.9, 0.0,
            0.0, 0.0, 1.2,
        );

        let j = f.determinant();
        let f_mapped = fluid.return_mapping(f);

        // Should be isotropic: J^{1/3} * I
        let expected_scale = j.abs().powf(1.0 / 3.0);
        for r in 0..3 {
            for c in 0..3 {
                let expected = if r == c { expected_scale } else { 0.0 };
                assert!(
                    (f_mapped.at(r, c) - expected).abs() < 1e-10,
                    "EosFluid return_mapping({},{}) = {}, expected {}",
                    r,
                    c,
                    f_mapped.at(r, c),
                    expected
                );
            }
        }

        // Check J is preserved
        let j_mapped = f_mapped.determinant();
        assert!(
            (j_mapped - j.abs()).abs() < 1e-8,
            "J not preserved: {} vs {}",
            j_mapped,
            j.abs()
        );
    }
}
