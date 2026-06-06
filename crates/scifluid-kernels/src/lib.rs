use scifluid_core::{Float, SmoothingKernel, Vec3};

/// Cubic spline kernel (M4). Support radius: 2h.
///
/// 3D normalization: sigma = 1 / (pi * h^3)
///
/// W(q) = sigma * { 1 - 3/2 q^2 + 3/4 q^3,       0 <= q <= 1
///                 { 1/4 (2 - q)^3,                  1 <  q <= 2
///                 { 0,                               q > 2
pub struct CubicSpline;

/// Wendland C2 kernel. Support radius: 2h. Recommended default.
///
/// 3D normalization: sigma = 21 / (16 pi h^3)
///
/// W(q) = sigma * (1 - q/2)^4 * (1 + 2q),  0 <= q <= 2
pub struct WendlandC2;

/// Wendland C4 kernel. Support radius: 2h. Higher smoothness.
///
/// 3D normalization: sigma = 495 / (256 pi h^3)
///
/// W(q) = sigma * (1 - q/2)^6 * (35/12 q^2 + 3q + 1),  0 <= q <= 2
pub struct WendlandC4;

impl<T: Float> SmoothingKernel<T> for CubicSpline {
    fn w(&self, r: Vec3<T>, h: T) -> T {
        let r_len = r.length();
        let q = r_len / h;
        if q >= T::TWO {
            return T::ZERO;
        }
        let sigma = T::ONE / (T::PI * h * h * h);
        if q <= T::ONE {
            // 1 - 3/2 q^2 + 3/4 q^3
            sigma
                * (T::ONE - T::from_f64(1.5) * q * q + T::from_f64(0.75) * q * q * q)
        } else {
            // 1/4 (2 - q)^3
            let t = T::TWO - q;
            sigma * T::from_f64(0.25) * t * t * t
        }
    }

    fn grad_w(&self, r: Vec3<T>, h: T) -> Vec3<T> {
        let r_len = r.length();
        if r_len < T::EPSILON {
            return Vec3::zero();
        }
        let q = r_len / h;
        if q >= T::TWO {
            return Vec3::zero();
        }
        let sigma = T::ONE / (T::PI * h * h * h);
        let dw_dq = if q <= T::ONE {
            // -3q + 9/4 q^2
            sigma * (T::from_f64(-3.0) * q + T::from_f64(2.25) * q * q)
        } else {
            // -3/4 (2 - q)^2
            let t = T::TWO - q;
            sigma * T::from_f64(-0.75) * t * t
        };
        // grad W = (1/h) * dW/dq * (r / |r|)
        r * (dw_dq / (h * r_len))
    }

    fn lap_w(&self, r: Vec3<T>, h: T) -> T {
        let r_len = r.length();
        if r_len < T::EPSILON {
            return T::ZERO;
        }
        let q = r_len / h;
        if q >= T::TWO {
            return T::ZERO;
        }
        let sigma = T::ONE / (T::PI * h * h * h);
        let inv_h2 = T::ONE / (h * h);
        // Laplacian in 3D: d2W/dq2 + (2/q) dW/dq, scaled by 1/h^2
        let (d2w, dw) = if q <= T::ONE {
            // dW/dq = -3q + 9/4 q^2
            // d2W/dq2 = -3 + 9/2 q
            (
                sigma * (T::from_f64(-3.0) + T::from_f64(4.5) * q),
                sigma * (T::from_f64(-3.0) * q + T::from_f64(2.25) * q * q),
            )
        } else {
            // dW/dq = -3/4 (2-q)^2
            // d2W/dq2 = 3/2 (2-q)
            let t = T::TWO - q;
            (
                sigma * T::from_f64(1.5) * t,
                sigma * T::from_f64(-0.75) * t * t,
            )
        };
        inv_h2 * (d2w + T::TWO * dw / q)
    }

    fn support_radius(&self) -> T {
        T::TWO
    }

    fn name(&self) -> &'static str {
        "Cubic Spline (M4)"
    }
}

impl<T: Float> SmoothingKernel<T> for WendlandC2 {
    fn w(&self, r: Vec3<T>, h: T) -> T {
        let r_len = r.length();
        let q = r_len / h;
        if q >= T::TWO {
            return T::ZERO;
        }
        // sigma = 21 / (16 pi h^3)
        let sigma = T::from_f64(21.0 / (16.0 * std::f64::consts::PI)) / (h * h * h);
        let t = T::ONE - q * T::HALF;
        sigma * t.powi(4) * (T::ONE + T::TWO * q)
    }

    fn grad_w(&self, r: Vec3<T>, h: T) -> Vec3<T> {
        let r_len = r.length();
        if r_len < T::EPSILON {
            return Vec3::zero();
        }
        let q = r_len / h;
        if q >= T::TWO {
            return Vec3::zero();
        }
        // sigma = 21 / (16 pi h^3)
        let sigma = T::from_f64(21.0 / (16.0 * std::f64::consts::PI)) / (h * h * h);
        let t = T::ONE - q * T::HALF;
        // dW/dq = -5q * (1 - q/2)^3 * sigma
        let dw_dq = -sigma * T::from_f64(5.0) * q * t.powi(3);
        r * (dw_dq / (h * r_len))
    }

    fn lap_w(&self, r: Vec3<T>, h: T) -> T {
        let r_len = r.length();
        if r_len < T::EPSILON {
            return T::ZERO;
        }
        let q = r_len / h;
        if q >= T::TWO {
            return T::ZERO;
        }
        let sigma = T::from_f64(21.0 / (16.0 * std::f64::consts::PI)) / (h * h * h);
        let inv_h2 = T::ONE / (h * h);
        let t = T::ONE - q * T::HALF;
        // dW/dq = -5q sigma (1 - q/2)^3
        let dw = -sigma * T::from_f64(5.0) * q * t.powi(3);
        // d2W/dq2 = sigma * [-5 (1 - q/2)^3 + 5q * 3/2 (1 - q/2)^2]
        //         = sigma * (1 - q/2)^2 * [-5(1 - q/2) + 15q/2]
        //         = sigma * (1 - q/2)^2 * [-5 + 5q/2 + 15q/2]
        //         = sigma * (1 - q/2)^2 * [-5 + 10q]
        //         = sigma * 5 * (1 - q/2)^2 * (2q - 1)
        let d2w = sigma * T::from_f64(5.0) * t.powi(2) * (T::TWO * q - T::ONE);
        inv_h2 * (d2w + T::TWO * dw / q)
    }

    fn support_radius(&self) -> T {
        T::TWO
    }

    fn name(&self) -> &'static str {
        "Wendland C2"
    }
}

impl<T: Float> SmoothingKernel<T> for WendlandC4 {
    fn w(&self, r: Vec3<T>, h: T) -> T {
        let r_len = r.length();
        let q = r_len / h;
        if q >= T::TWO {
            return T::ZERO;
        }
        // sigma = 495 / (256 pi h^3)
        let sigma = T::from_f64(495.0 / (256.0 * std::f64::consts::PI)) / (h * h * h);
        let t = T::ONE - q * T::HALF;
        // (1 - q/2)^6 * (35/12 q^2 + 3q + 1)
        let poly = T::from_f64(35.0 / 12.0) * q * q + T::THREE * q + T::ONE;
        sigma * t.powi(6) * poly
    }

    fn grad_w(&self, r: Vec3<T>, h: T) -> Vec3<T> {
        let r_len = r.length();
        if r_len < T::EPSILON {
            return Vec3::zero();
        }
        let q = r_len / h;
        if q >= T::TWO {
            return Vec3::zero();
        }
        let sigma = T::from_f64(495.0 / (256.0 * std::f64::consts::PI)) / (h * h * h);
        let t = T::ONE - q * T::HALF;
        // dW/dq = -sigma * 7q/3 * (5q + 2) * (1 - q/2)^5
        // Derived via product rule on (1-q/2)^6 * (35/12 q^2 + 3q + 1)
        let dw_dq =
            -sigma * T::from_f64(7.0 / 3.0) * q * (T::from_f64(5.0) * q + T::TWO)
                * t.powi(5);
        r * (dw_dq / (h * r_len))
    }

    fn lap_w(&self, r: Vec3<T>, h: T) -> T {
        let r_len = r.length();
        if r_len < T::EPSILON {
            return T::ZERO;
        }
        let q = r_len / h;
        if q >= T::TWO {
            return T::ZERO;
        }
        let sigma = T::from_f64(495.0 / (256.0 * std::f64::consts::PI)) / (h * h * h);
        let inv_h2 = T::ONE / (h * h);
        let t = T::ONE - q * T::HALF;
        // dW/dq = -sigma * 7q/3 * (5q+2) * (1-q/2)^5
        let dw = -sigma * T::from_f64(7.0 / 3.0) * q
            * (T::from_f64(5.0) * q + T::TWO)
            * t.powi(5);
        // d2W/dq2 via product rule on dW/dq = -sigma * 7/3 * f(q) * g(q)
        // f(q) = q(5q+2) = 5q^2 + 2q,  f'(q) = 10q + 2
        // g(q) = (1-q/2)^5,  g'(q) = -5/2 (1-q/2)^4
        let f = q * (T::from_f64(5.0) * q + T::TWO);
        let f_prime = T::from_f64(10.0) * q + T::TWO;
        let g = t.powi(5);
        let g_prime = T::from_f64(-2.5) * t.powi(4);
        let d2w = -sigma * T::from_f64(7.0 / 3.0) * (f_prime * g + f * g_prime);
        inv_h2 * (d2w + T::TWO * dw / q)
    }

    fn support_radius(&self) -> T {
        T::TWO
    }

    fn name(&self) -> &'static str {
        "Wendland C4"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numerical integration of kernel over 3D sphere using midpoint rule.
    /// Should return ~1.0 for a properly normalized kernel.
    fn numerical_normalization<K: SmoothingKernel<f64>>(kernel: &K, h: f64) -> f64 {
        let support = kernel.support_radius() * h;
        let n = 100; // grid points per axis
        let dx = 2.0 * support / n as f64;
        let mut integral = 0.0;
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = -support + (ix as f64 + 0.5) * dx;
                    let y = -support + (iy as f64 + 0.5) * dx;
                    let z = -support + (iz as f64 + 0.5) * dx;
                    let r = Vec3::new(x, y, z);
                    integral += kernel.w(r, h) * dx * dx * dx;
                }
            }
        }
        integral
    }

    /// Check gradient consistency: grad_w should match finite-difference of w.
    fn gradient_finite_diff_check<K: SmoothingKernel<f64>>(kernel: &K, h: f64) {
        let eps = 1e-6;
        // Test at several distances
        for &dist in &[0.3 * h, 0.7 * h, 1.0 * h, 1.5 * h, 1.9 * h] {
            let r = Vec3::new(dist, 0.0, 0.0);
            let grad = kernel.grad_w(r, h);

            // Finite difference in x
            let r_plus = Vec3::new(dist + eps, 0.0, 0.0);
            let r_minus = Vec3::new(dist - eps, 0.0, 0.0);
            let dw_dx = (kernel.w(r_plus, h) - kernel.w(r_minus, h)) / (2.0 * eps);

            assert!(
                (grad.x - dw_dx).abs() < 1e-4,
                "kernel={}, dist={}, grad.x={}, fd={}",
                kernel.name(),
                dist,
                grad.x,
                dw_dx
            );
            // y and z components should be zero for r along x-axis
            assert!(grad.y.abs() < 1e-10);
            assert!(grad.z.abs() < 1e-10);
        }
    }

    /// Gradient antisymmetry: grad_w(r) = -grad_w(-r)
    fn gradient_antisymmetry<K: SmoothingKernel<f64>>(kernel: &K, h: f64) {
        let r = Vec3::new(0.5 * h, 0.3 * h, 0.7 * h);
        let g1 = kernel.grad_w(r, h);
        let g2 = kernel.grad_w(-r, h);
        assert!((g1.x + g2.x).abs() < 1e-10);
        assert!((g1.y + g2.y).abs() < 1e-10);
        assert!((g1.z + g2.z).abs() < 1e-10);
    }

    // ---- CubicSpline tests ----

    #[test]
    fn cubic_spline_normalization() {
        let integral = numerical_normalization(&CubicSpline, 0.1);
        assert!(
            (integral - 1.0).abs() < 0.02,
            "CubicSpline normalization: {}",
            integral
        );
    }

    #[test]
    fn cubic_spline_compact_support() {
        let h = 0.1_f64;
        let r_outside = Vec3::new(2.01 * h, 0.0, 0.0);
        assert_eq!(CubicSpline.w(r_outside, h), 0.0);
        assert_eq!(CubicSpline.grad_w(r_outside, h), Vec3::zero());
    }

    #[test]
    fn cubic_spline_symmetry() {
        let h = 0.1_f64;
        let r = Vec3::new(0.05, 0.03, 0.02);
        assert_eq!(CubicSpline.w(r, h), CubicSpline.w(-r, h));
    }

    #[test]
    fn cubic_spline_gradient_vs_fd() {
        gradient_finite_diff_check(&CubicSpline, 0.1);
    }

    #[test]
    fn cubic_spline_gradient_antisymmetry() {
        gradient_antisymmetry(&CubicSpline, 0.1);
    }

    // ---- WendlandC2 tests ----

    #[test]
    fn wendland_c2_normalization() {
        let integral = numerical_normalization(&WendlandC2, 0.1);
        assert!(
            (integral - 1.0).abs() < 0.02,
            "WendlandC2 normalization: {}",
            integral
        );
    }

    #[test]
    fn wendland_c2_compact_support() {
        let h = 0.1_f64;
        let r_outside = Vec3::new(2.01 * h, 0.0, 0.0);
        assert_eq!(WendlandC2.w(r_outside, h), 0.0);
        assert_eq!(WendlandC2.grad_w(r_outside, h), Vec3::zero());
    }

    #[test]
    fn wendland_c2_symmetry() {
        let h = 0.1_f64;
        let r = Vec3::new(0.05, 0.03, 0.02);
        assert_eq!(WendlandC2.w(r, h), WendlandC2.w(-r, h));
    }

    #[test]
    fn wendland_c2_gradient_vs_fd() {
        gradient_finite_diff_check(&WendlandC2, 0.1);
    }

    #[test]
    fn wendland_c2_gradient_antisymmetry() {
        gradient_antisymmetry(&WendlandC2, 0.1);
    }

    #[test]
    fn wendland_c2_positive_definite() {
        let h = 0.1_f64;
        // Wendland C2 should be >= 0 everywhere
        let n = 200;
        let support = 2.0 * h;
        let dx = 2.0 * support / n as f64;
        for ix in 0..n {
            let x = -support + (ix as f64 + 0.5) * dx;
            let r = Vec3::new(x, 0.0, 0.0);
            assert!(
                WendlandC2.w(r, h) >= 0.0,
                "Wendland C2 negative at q={}",
                x / h
            );
        }
    }

    // ---- WendlandC4 tests ----

    #[test]
    fn wendland_c4_normalization() {
        let integral = numerical_normalization(&WendlandC4, 0.1);
        assert!(
            (integral - 1.0).abs() < 0.02,
            "WendlandC4 normalization: {}",
            integral
        );
    }

    #[test]
    fn wendland_c4_compact_support() {
        let h = 0.1_f64;
        let r_outside = Vec3::new(2.01 * h, 0.0, 0.0);
        assert_eq!(WendlandC4.w(r_outside, h), 0.0);
        assert_eq!(WendlandC4.grad_w(r_outside, h), Vec3::zero());
    }

    #[test]
    fn wendland_c4_gradient_vs_fd() {
        gradient_finite_diff_check(&WendlandC4, 0.1);
    }

    #[test]
    fn wendland_c4_gradient_antisymmetry() {
        gradient_antisymmetry(&WendlandC4, 0.1);
    }

    // ---- Cross-kernel tests ----

    #[test]
    fn all_kernels_zero_at_origin_gradient() {
        let h = 0.1_f64;
        let origin = Vec3::zero();
        // All gradients at origin should be zero
        assert_eq!(CubicSpline.grad_w(origin, h), Vec3::zero());
        assert_eq!(WendlandC2.grad_w(origin, h), Vec3::zero());
        assert_eq!(WendlandC4.grad_w(origin, h), Vec3::zero());
    }

    #[test]
    fn all_kernels_maximum_at_origin() {
        let h = 0.1_f64;
        let origin = Vec3::zero();
        let nearby = Vec3::new(0.01 * h, 0.0, 0.0);
        // W(0) should be the maximum
        assert!(CubicSpline.w(origin, h) > CubicSpline.w(nearby, h));
        assert!(WendlandC2.w(origin, h) > WendlandC2.w(nearby, h));
        assert!(WendlandC4.w(origin, h) > WendlandC4.w(nearby, h));
    }

    #[test]
    fn support_radius_values() {
        assert_eq!(SmoothingKernel::<f64>::support_radius(&CubicSpline), 2.0);
        assert_eq!(SmoothingKernel::<f64>::support_radius(&WendlandC2), 2.0);
        assert_eq!(SmoothingKernel::<f64>::support_radius(&WendlandC4), 2.0);
    }

    #[test]
    fn kernels_work_with_f32() {
        let h = 0.1_f32;
        let r = Vec3::new(0.05_f32, 0.0, 0.0);
        assert!(CubicSpline.w(r, h) > 0.0);
        assert!(WendlandC2.w(r, h) > 0.0);
        assert!(WendlandC4.w(r, h) > 0.0);
    }
}
