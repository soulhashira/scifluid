use scifluid_core::{Float, Mat3, Vec3};

/// Compute the 3x3 SVD: F = U * diag(sigma) * V^T.
///
/// Uses the Jacobi rotation method:
/// 1. Compute A = F^T * F (symmetric positive semi-definite)
/// 2. Diagonalize A using Jacobi rotations -> A = V * D * V^T
/// 3. sigma = sqrt(D)
/// 4. U = F * V * diag(sigma)^{-1}
/// 5. Fix reflections to ensure det(U) > 0 and det(V) > 0.
///
/// Returns (U, sigma, V) where sigma is stored as Vec3 (diagonal values).
pub fn svd3<T: Float>(f: &Mat3<T>) -> (Mat3<T>, Vec3<T>, Mat3<T>) {
    let eps = T::from_f64(1e-10);

    // Step 1: Compute A = F^T * F (symmetric)
    let ft = f.transpose();
    let a = ft * *f;

    // Step 2: Jacobi eigenvalue decomposition of symmetric A
    // A = V * D * V^T
    let mut d = a;
    let mut v = Mat3::identity();

    // Jacobi iteration
    for _ in 0..64 {
        // Find the largest off-diagonal element
        let mut max_off = T::ZERO;
        let mut p = 0;
        let mut q = 1;

        for i in 0..3 {
            for j in (i + 1)..3 {
                let val = d.at(i, j).abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }

        if max_off < eps {
            break;
        }

        // Compute Jacobi rotation for element (p, q)
        let app = d.at(p, p);
        let aqq = d.at(q, q);
        let apq = d.at(p, q);

        let tau = (aqq - app) / (T::TWO * apq);
        let t = if tau >= T::ZERO {
            T::ONE / (tau + (T::ONE + tau * tau).sqrt())
        } else {
            -T::ONE / (-tau + (T::ONE + tau * tau).sqrt())
        };

        let c = T::ONE / (T::ONE + t * t).sqrt();
        let s = t * c;

        // Apply Jacobi rotation to D: D' = G^T * D * G
        let mut new_d = d;

        // Update diagonal elements
        *new_d.at_mut(p, p) = c * c * app - T::TWO * s * c * apq + s * s * aqq;
        *new_d.at_mut(q, q) = s * s * app + T::TWO * s * c * apq + c * c * aqq;
        *new_d.at_mut(p, q) = T::ZERO;
        *new_d.at_mut(q, p) = T::ZERO;

        // Update off-diagonal elements in rows/cols p and q
        for r in 0..3 {
            if r != p && r != q {
                let drp = d.at(r, p);
                let drq = d.at(r, q);
                *new_d.at_mut(r, p) = c * drp - s * drq;
                *new_d.at_mut(p, r) = c * drp - s * drq;
                *new_d.at_mut(r, q) = s * drp + c * drq;
                *new_d.at_mut(q, r) = s * drp + c * drq;
            }
        }

        d = new_d;

        // Accumulate rotation in V
        let mut new_v = v;
        for r in 0..3 {
            let vrp = v.at(r, p);
            let vrq = v.at(r, q);
            *new_v.at_mut(r, p) = c * vrp - s * vrq;
            *new_v.at_mut(r, q) = s * vrp + c * vrq;
        }
        v = new_v;
    }

    // Step 3: sigma = sqrt of eigenvalues (diagonal of d)
    // Eigenvalues might be negative due to numerical error, clamp to zero
    let s0 = d.at(0, 0).max(T::ZERO).sqrt();
    let s1 = d.at(1, 1).max(T::ZERO).sqrt();
    let s2 = d.at(2, 2).max(T::ZERO).sqrt();
    let mut sigma = Vec3::new(s0, s1, s2);

    // Step 4: U = F * V * diag(sigma)^{-1}
    let fv = *f * v;
    let mut u = Mat3::zero();

    for col in 0..3 {
        let s_val = match col {
            0 => sigma.x,
            1 => sigma.y,
            _ => sigma.z,
        };
        if s_val > eps {
            let inv_s = T::ONE / s_val;
            *u.at_mut(0, col) = fv.at(0, col) * inv_s;
            *u.at_mut(1, col) = fv.at(1, col) * inv_s;
            *u.at_mut(2, col) = fv.at(2, col) * inv_s;
        } else {
            // Singular value is zero; construct an orthonormal column
            // We'll fix this up after
            *u.at_mut(0, col) = if col == 0 { T::ONE } else { T::ZERO };
            *u.at_mut(1, col) = if col == 1 { T::ONE } else { T::ZERO };
            *u.at_mut(2, col) = if col == 2 { T::ONE } else { T::ZERO };
        }
    }

    // Step 5: Fix reflections
    // Ensure det(V) > 0
    let det_v = v.determinant();
    if det_v < T::ZERO {
        // Flip the last column of V and negate the last singular value
        *v.at_mut(0, 2) = -v.at(0, 2);
        *v.at_mut(1, 2) = -v.at(1, 2);
        *v.at_mut(2, 2) = -v.at(2, 2);
        sigma.z = -sigma.z;
    }

    // Recompute U from corrected V
    let fv = *f * v;
    u = Mat3::zero();
    for col in 0..3 {
        let s_val = match col {
            0 => sigma.x,
            1 => sigma.y,
            _ => sigma.z,
        };
        let abs_s = s_val.abs();
        if abs_s > eps {
            let inv_s = T::ONE / s_val;
            *u.at_mut(0, col) = fv.at(0, col) * inv_s;
            *u.at_mut(1, col) = fv.at(1, col) * inv_s;
            *u.at_mut(2, col) = fv.at(2, col) * inv_s;
        } else {
            *u.at_mut(0, col) = if col == 0 { T::ONE } else { T::ZERO };
            *u.at_mut(1, col) = if col == 1 { T::ONE } else { T::ZERO };
            *u.at_mut(2, col) = if col == 2 { T::ONE } else { T::ZERO };
        }
    }

    // Ensure det(U) > 0
    let det_u = u.determinant();
    if det_u < T::ZERO {
        // Flip last column of U and negate corresponding sigma
        *u.at_mut(0, 2) = -u.at(0, 2);
        *u.at_mut(1, 2) = -u.at(1, 2);
        *u.at_mut(2, 2) = -u.at(2, 2);
        sigma.z = -sigma.z;
    }

    // Make all singular values non-negative
    for col in 0..3 {
        let s_val = match col {
            0 => sigma.x,
            1 => sigma.y,
            _ => sigma.z,
        };
        if s_val < T::ZERO {
            match col {
                0 => sigma.x = -sigma.x,
                1 => sigma.y = -sigma.y,
                _ => sigma.z = -sigma.z,
            }
            // Flip corresponding column in U
            *u.at_mut(0, col) = -u.at(0, col);
            *u.at_mut(1, col) = -u.at(1, col);
            *u.at_mut(2, col) = -u.at(2, col);
        }
    }

    (u, sigma, v)
}

/// Polar decomposition F = R * S, where R is orthogonal and S is symmetric
/// positive semi-definite.
///
/// R = U * V^T, S = V * diag(sigma) * V^T
pub fn polar_decomposition<T: Float>(f: &Mat3<T>) -> (Mat3<T>, Mat3<T>) {
    let (u, sigma, v) = svd3(f);
    let r = u * v.transpose();
    let sigma_mat = Mat3::new(
        sigma.x, T::ZERO, T::ZERO,
        T::ZERO, sigma.y, T::ZERO,
        T::ZERO, T::ZERO, sigma.z,
    );
    let s = v * sigma_mat * v.transpose();
    (r, s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat3_approx_eq(a: &Mat3<f64>, b: &Mat3<f64>, tol: f64) -> bool {
        for r in 0..3 {
            for c in 0..3 {
                if (a.at(r, c) - b.at(r, c)).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn svd_identity() {
        let f = Mat3::<f64>::identity();
        let (u, sigma, v) = svd3(&f);

        // Sigma should be (1, 1, 1)
        assert!((sigma.x - 1.0).abs() < 1e-8, "sigma.x = {}", sigma.x);
        assert!((sigma.y - 1.0).abs() < 1e-8, "sigma.y = {}", sigma.y);
        assert!((sigma.z - 1.0).abs() < 1e-8, "sigma.z = {}", sigma.z);

        // U and V should be orthogonal with det = 1
        let det_u = u.determinant();
        let det_v = v.determinant();
        assert!((det_u - 1.0).abs() < 1e-8, "det(U) = {}", det_u);
        assert!((det_v - 1.0).abs() < 1e-8, "det(V) = {}", det_v);

        // U * diag(sigma) * V^T should reconstruct F
        let sigma_mat = Mat3::new(
            sigma.x, 0.0, 0.0,
            0.0, sigma.y, 0.0,
            0.0, 0.0, sigma.z,
        );
        let reconstructed = u * sigma_mat * v.transpose();
        assert!(
            mat3_approx_eq(&reconstructed, &f, 1e-8),
            "Reconstruction failed"
        );
    }

    #[test]
    fn svd_correctness() {
        // Test with a general matrix
        let f = Mat3::<f64>::new(
            1.0, 2.0, 0.5,
            0.3, 1.5, 0.7,
            0.1, 0.4, 2.0,
        );

        let (u, sigma, v) = svd3(&f);

        // Check U is orthogonal: U^T * U = I
        let utu = u.transpose() * u;
        let id = Mat3::<f64>::identity();
        assert!(
            mat3_approx_eq(&utu, &id, 1e-6),
            "U not orthogonal: U^T*U = {:?}",
            utu
        );

        // Check V is orthogonal: V^T * V = I
        let vtv = v.transpose() * v;
        assert!(
            mat3_approx_eq(&vtv, &id, 1e-6),
            "V not orthogonal: V^T*V = {:?}",
            vtv
        );

        // Check det(U) > 0 and det(V) > 0
        assert!(u.determinant() > 0.0, "det(U) = {}", u.determinant());
        assert!(v.determinant() > 0.0, "det(V) = {}", v.determinant());

        // Check sigma non-negative
        assert!(sigma.x >= 0.0);
        assert!(sigma.y >= 0.0);
        assert!(sigma.z >= 0.0);

        // Check reconstruction: U * diag(sigma) * V^T = F
        let sigma_mat = Mat3::new(
            sigma.x, 0.0, 0.0,
            0.0, sigma.y, 0.0,
            0.0, 0.0, sigma.z,
        );
        let reconstructed = u * sigma_mat * v.transpose();
        assert!(
            mat3_approx_eq(&reconstructed, &f, 1e-6),
            "Reconstruction failed:\n  F = {:?}\n  R = {:?}",
            f,
            reconstructed
        );
    }

    #[test]
    fn svd_diagonal_matrix() {
        let f = Mat3::<f64>::new(
            3.0, 0.0, 0.0,
            0.0, 2.0, 0.0,
            0.0, 0.0, 1.0,
        );

        let (u, sigma, v) = svd3(&f);

        // Singular values should match diagonal entries (in some order)
        let mut sigmas = [sigma.x, sigma.y, sigma.z];
        sigmas.sort_by(|a, b| b.partial_cmp(a).unwrap());
        assert!((sigmas[0] - 3.0).abs() < 1e-8);
        assert!((sigmas[1] - 2.0).abs() < 1e-8);
        assert!((sigmas[2] - 1.0).abs() < 1e-8);

        // U and V should have positive determinants
        assert!(u.determinant() > 0.0);
        assert!(v.determinant() > 0.0);

        // Reconstruction
        let sigma_mat = Mat3::new(
            sigma.x, 0.0, 0.0,
            0.0, sigma.y, 0.0,
            0.0, 0.0, sigma.z,
        );
        let reconstructed = u * sigma_mat * v.transpose();
        assert!(mat3_approx_eq(&reconstructed, &f, 1e-8));
    }

    #[test]
    fn polar_decomposition_test() {
        let f = Mat3::<f64>::new(
            1.0, 0.5, 0.0,
            0.0, 1.2, 0.1,
            0.0, 0.0, 0.9,
        );

        let (r, s) = polar_decomposition(&f);

        // R should be orthogonal
        let rtr = r.transpose() * r;
        let id = Mat3::<f64>::identity();
        assert!(mat3_approx_eq(&rtr, &id, 1e-6), "R not orthogonal");

        // det(R) should be +1
        assert!(
            (r.determinant() - 1.0).abs() < 1e-6,
            "det(R) = {}",
            r.determinant()
        );

        // S should be symmetric
        let st = s.transpose();
        assert!(mat3_approx_eq(&s, &st, 1e-6), "S not symmetric");

        // R * S should reconstruct F
        let reconstructed = r * s;
        assert!(
            mat3_approx_eq(&reconstructed, &f, 1e-6),
            "Polar decomposition failed"
        );
    }
}
