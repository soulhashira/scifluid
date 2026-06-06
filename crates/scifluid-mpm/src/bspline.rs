use scifluid_core::{Float, Vec3};

/// 1D quadratic B-spline weight at normalized distance `x`.
///
/// - |x| <= 0.5: N = 0.75 - x^2
/// - 0.5 < |x| <= 1.5: N = 0.5 * (1.5 - |x|)^2
/// - |x| > 1.5: N = 0
#[inline]
pub fn bspline_weight<T: Float>(x: T) -> T {
    let abs_x = x.abs();
    let half = T::HALF;
    let three_halves = T::from_f64(1.5);
    let three_quarters = T::from_f64(0.75);

    if abs_x <= half {
        three_quarters - x * x
    } else if abs_x <= three_halves {
        let t = three_halves - abs_x;
        half * t * t
    } else {
        T::ZERO
    }
}

/// 1D quadratic B-spline gradient at normalized distance `x`.
///
/// - |x| <= 0.5: N' = -2*x
/// - 0.5 < x <= 1.5: N' = x - 1.5
/// - -1.5 <= x < -0.5: N' = x + 1.5
/// - |x| > 1.5: N' = 0
#[inline]
pub fn bspline_grad<T: Float>(x: T) -> T {
    let abs_x = x.abs();
    let half = T::HALF;
    let three_halves = T::from_f64(1.5);

    if abs_x <= half {
        -T::TWO * x
    } else if abs_x <= three_halves {
        // For x > 0: N = 0.5*(1.5-x)^2, N' = -(1.5-x) = x - 1.5
        // For x < 0: N = 0.5*(1.5+x)^2, N' = (1.5+x) = x + 1.5
        x - three_halves * x.signum()
    } else {
        T::ZERO
    }
}

/// Compute 3D weight and gradient for a particle at `pos` relative to
/// grid node at `node_pos`, with cell spacing `dx`.
///
/// Returns `(weight, grad_weight)` where `grad_weight` is in world space
/// (divided by `dx`).
#[inline]
pub fn weight_and_grad<T: Float>(pos: Vec3<T>, node_pos: Vec3<T>, dx: T) -> (T, Vec3<T>) {
    let inv_dx = T::ONE / dx;
    let xi = (pos.x - node_pos.x) * inv_dx;
    let yi = (pos.y - node_pos.y) * inv_dx;
    let zi = (pos.z - node_pos.z) * inv_dx;

    let wx = bspline_weight(xi);
    let wy = bspline_weight(yi);
    let wz = bspline_weight(zi);

    let gx = bspline_grad(xi);
    let gy = bspline_grad(yi);
    let gz = bspline_grad(zi);

    let w = wx * wy * wz;
    let grad = Vec3::new(
        gx * inv_dx * wy * wz,
        wx * gy * inv_dx * wz,
        wx * wy * gz * inv_dx,
    );

    (w, grad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bspline_partition_of_unity() {
        // Place a particle at an arbitrary position and check that
        // the weights of the 27-node stencil sum to 1.
        let dx = 1.0_f64;
        let pos = Vec3::new(2.3, 1.7, 0.8);

        // Find the base node (floor of pos/dx - 0.5)
        let base_i = ((pos.x / dx) - 0.5).floor() as i32;
        let base_j = ((pos.y / dx) - 0.5).floor() as i32;
        let base_k = ((pos.z / dx) - 0.5).floor() as i32;

        let mut sum = 0.0;
        for di in 0..3 {
            for dj in 0..3 {
                for dk in 0..3 {
                    let ni = base_i + di;
                    let nj = base_j + dj;
                    let nk = base_k + dk;
                    let node_pos = Vec3::new(ni as f64 * dx, nj as f64 * dx, nk as f64 * dx);
                    let (w, _) = weight_and_grad(pos, node_pos, dx);
                    sum += w;
                }
            }
        }
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "Partition of unity violated: sum = {}",
            sum
        );
    }

    #[test]
    fn bspline_partition_of_unity_offset() {
        // Another position to check robustness
        let dx = 0.5_f64;
        let pos = Vec3::new(1.13, 0.87, 0.62);

        let base_i = ((pos.x / dx) - 0.5).floor() as i32;
        let base_j = ((pos.y / dx) - 0.5).floor() as i32;
        let base_k = ((pos.z / dx) - 0.5).floor() as i32;

        let mut sum = 0.0;
        for di in 0..3 {
            for dj in 0..3 {
                for dk in 0..3 {
                    let ni = base_i + di;
                    let nj = base_j + dj;
                    let nk = base_k + dk;
                    let node_pos = Vec3::new(ni as f64 * dx, nj as f64 * dx, nk as f64 * dx);
                    let (w, _) = weight_and_grad(pos, node_pos, dx);
                    sum += w;
                }
            }
        }
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "Partition of unity violated: sum = {}",
            sum
        );
    }

    #[test]
    fn bspline_gradient_consistency() {
        // Check that finite-difference of weight matches the gradient
        let dx = 1.0_f64;
        let node_pos = Vec3::new(2.0, 3.0, 1.0);
        let pos = Vec3::new(2.3, 3.1, 1.4);

        let (_, grad) = weight_and_grad(pos, node_pos, dx);

        let eps = 1e-6;
        for dim in 0..3 {
            let mut pos_plus = pos;
            let mut pos_minus = pos;
            match dim {
                0 => {
                    pos_plus.x += eps;
                    pos_minus.x -= eps;
                }
                1 => {
                    pos_plus.y += eps;
                    pos_minus.y -= eps;
                }
                2 => {
                    pos_plus.z += eps;
                    pos_minus.z -= eps;
                }
                _ => unreachable!(),
            }
            let (wp, _) = weight_and_grad(pos_plus, node_pos, dx);
            let (wm, _) = weight_and_grad(pos_minus, node_pos, dx);
            let fd_grad = (wp - wm) / (2.0 * eps);

            let analytic = match dim {
                0 => grad.x,
                1 => grad.y,
                2 => grad.z,
                _ => unreachable!(),
            };
            assert!(
                (fd_grad - analytic).abs() < 1e-5,
                "Gradient mismatch in dim {}: fd={}, analytic={}",
                dim,
                fd_grad,
                analytic
            );
        }
    }

    #[test]
    fn bspline_weight_at_node() {
        // Weight at the node itself should be 0.75
        assert!((bspline_weight(0.0_f64) - 0.75).abs() < 1e-15);
    }

    #[test]
    fn bspline_weight_symmetry() {
        let w_pos = bspline_weight(0.3_f64);
        let w_neg = bspline_weight(-0.3_f64);
        assert!((w_pos - w_neg).abs() < 1e-15);
    }

    #[test]
    fn bspline_weight_zero_beyond_support() {
        assert_eq!(bspline_weight(2.0_f64), 0.0);
        assert_eq!(bspline_weight(-2.0_f64), 0.0);
    }
}
