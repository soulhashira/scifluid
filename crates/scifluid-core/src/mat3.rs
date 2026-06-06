use crate::{Float, Vec3};
use std::ops::{Add, Mul, Sub};

/// 3x3 matrix stored as three column vectors.
///
/// Used for deformation gradients, rotation matrices, and stress tensors.
/// Column-major: `cols[0]` is the first column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3<T: Float> {
    pub cols: [Vec3<T>; 3],
}

impl<T: Float> Mat3<T> {
    /// Construct from three column vectors.
    #[inline]
    pub fn from_cols(c0: Vec3<T>, c1: Vec3<T>, c2: Vec3<T>) -> Self {
        Self { cols: [c0, c1, c2] }
    }

    /// Construct from individual elements (row-major input for readability).
    ///
    /// ```text
    /// | m00  m01  m02 |
    /// | m10  m11  m12 |
    /// | m20  m21  m22 |
    /// ```
    #[inline]
    pub fn new(
        m00: T, m01: T, m02: T,
        m10: T, m11: T, m12: T,
        m20: T, m21: T, m22: T,
    ) -> Self {
        Self {
            cols: [
                Vec3::new(m00, m10, m20),
                Vec3::new(m01, m11, m21),
                Vec3::new(m02, m12, m22),
            ],
        }
    }

    #[inline]
    pub fn zero() -> Self {
        Self {
            cols: [Vec3::zero(); 3],
        }
    }

    #[inline]
    pub fn identity() -> Self {
        Self::new(
            T::ONE, T::ZERO, T::ZERO,
            T::ZERO, T::ONE, T::ZERO,
            T::ZERO, T::ZERO, T::ONE,
        )
    }

    /// Access element at (row, col).
    #[inline]
    pub fn at(&self, row: usize, col: usize) -> T {
        match row {
            0 => self.cols[col].x,
            1 => self.cols[col].y,
            2 => self.cols[col].z,
            _ => panic!("Mat3 row index out of bounds: {}", row),
        }
    }

    /// Mutable access to element at (row, col).
    #[inline]
    pub fn at_mut(&mut self, row: usize, col: usize) -> &mut T {
        match row {
            0 => &mut self.cols[col].x,
            1 => &mut self.cols[col].y,
            2 => &mut self.cols[col].z,
            _ => panic!("Mat3 row index out of bounds: {}", row),
        }
    }

    /// Transpose.
    #[inline]
    pub fn transpose(&self) -> Self {
        Self::new(
            self.at(0, 0), self.at(1, 0), self.at(2, 0),
            self.at(0, 1), self.at(1, 1), self.at(2, 1),
            self.at(0, 2), self.at(1, 2), self.at(2, 2),
        )
    }

    /// Determinant.
    #[inline]
    pub fn determinant(&self) -> T {
        let a = self.at(0, 0);
        let b = self.at(0, 1);
        let c = self.at(0, 2);
        let d = self.at(1, 0);
        let e = self.at(1, 1);
        let f = self.at(1, 2);
        let g = self.at(2, 0);
        let h = self.at(2, 1);
        let i = self.at(2, 2);
        a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    }

    /// Trace (sum of diagonal elements).
    #[inline]
    pub fn trace(&self) -> T {
        self.at(0, 0) + self.at(1, 1) + self.at(2, 2)
    }

    /// Inverse. Panics if matrix is singular (det ≈ 0).
    pub fn inverse(&self) -> Self {
        let det = self.determinant();
        assert!(
            det.abs() > T::EPSILON,
            "Mat3::inverse: singular matrix (det = {})",
            det
        );
        let inv_det = det.recip();

        let a = self.at(0, 0);
        let b = self.at(0, 1);
        let c = self.at(0, 2);
        let d = self.at(1, 0);
        let e = self.at(1, 1);
        let f = self.at(1, 2);
        let g = self.at(2, 0);
        let h = self.at(2, 1);
        let i = self.at(2, 2);

        Self::new(
            (e * i - f * h) * inv_det,
            (c * h - b * i) * inv_det,
            (b * f - c * e) * inv_det,
            (f * g - d * i) * inv_det,
            (a * i - c * g) * inv_det,
            (c * d - a * f) * inv_det,
            (d * h - e * g) * inv_det,
            (b * g - a * h) * inv_det,
            (a * e - b * d) * inv_det,
        )
    }

    /// Matrix-vector multiply: M * v.
    #[inline]
    pub fn mul_vec(&self, v: Vec3<T>) -> Vec3<T> {
        self.cols[0] * v.x + self.cols[1] * v.y + self.cols[2] * v.z
    }

    /// Frobenius norm squared: sum of squared elements.
    #[inline]
    pub fn frobenius_norm_squared(&self) -> T {
        self.cols[0].length_squared() + self.cols[1].length_squared() + self.cols[2].length_squared()
    }

    /// Frobenius norm.
    #[inline]
    pub fn frobenius_norm(&self) -> T {
        self.frobenius_norm_squared().sqrt()
    }

    /// Scale all elements by a scalar.
    #[inline]
    pub fn scale(&self, s: T) -> Self {
        Self {
            cols: [self.cols[0] * s, self.cols[1] * s, self.cols[2] * s],
        }
    }

    /// Outer product of two Vec3: a * b^T.
    #[inline]
    pub fn outer(a: Vec3<T>, b: Vec3<T>) -> Self {
        Self {
            cols: [a * b.x, a * b.y, a * b.z],
        }
    }
}

// Mat3 * Mat3
impl<T: Float> Mul for Mat3<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            cols: [
                self.mul_vec(rhs.cols[0]),
                self.mul_vec(rhs.cols[1]),
                self.mul_vec(rhs.cols[2]),
            ],
        }
    }
}

// Mat3 + Mat3
impl<T: Float> Add for Mat3<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            cols: [
                self.cols[0] + rhs.cols[0],
                self.cols[1] + rhs.cols[1],
                self.cols[2] + rhs.cols[2],
            ],
        }
    }
}

// Mat3 - Mat3
impl<T: Float> Sub for Mat3<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            cols: [
                self.cols[0] - rhs.cols[0],
                self.cols[1] - rhs.cols[1],
                self.cols[2] - rhs.cols[2],
            ],
        }
    }
}

// Mat3 * scalar
impl<T: Float> Mul<T> for Mat3<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        self.scale(rhs)
    }
}

impl<T: Float> Default for Mat3<T> {
    fn default() -> Self {
        Self::identity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_multiply() {
        let i = Mat3::<f64>::identity();
        let m = Mat3::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
        let result = i * m;
        for r in 0..3 {
            for c in 0..3 {
                assert!((result.at(r, c) - m.at(r, c)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn transpose() {
        let m = Mat3::new(1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
        let t = m.transpose();
        assert_eq!(t.at(0, 1), m.at(1, 0));
        assert_eq!(t.at(1, 0), m.at(0, 1));
        assert_eq!(t.at(2, 0), m.at(0, 2));
    }

    #[test]
    fn determinant() {
        let m = Mat3::new(1.0_f64, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0);
        let det = m.determinant();
        assert!((det - 1.0).abs() < 1e-10);
    }

    #[test]
    fn inverse() {
        let m = Mat3::new(1.0_f64, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0);
        let inv = m.inverse();
        let product = m * inv;
        let id = Mat3::<f64>::identity();
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (product.at(r, c) - id.at(r, c)).abs() < 1e-10,
                    "M * M^-1 != I at ({}, {}): {} != {}",
                    r,
                    c,
                    product.at(r, c),
                    id.at(r, c)
                );
            }
        }
    }

    #[test]
    fn mul_vec() {
        let m = Mat3::<f64>::identity();
        let v = Vec3::new(1.0, 2.0, 3.0);
        let result = m.mul_vec(v);
        assert_eq!(result, v);
    }

    #[test]
    fn trace() {
        let m = Mat3::new(1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0);
        assert_eq!(m.trace(), 6.0);
    }

    #[test]
    fn outer_product() {
        let a = Vec3::new(1.0_f64, 2.0, 3.0);
        let b = Vec3::new(4.0, 5.0, 6.0);
        let m = Mat3::outer(a, b);
        // m[i][j] = a[i] * b[j]
        assert_eq!(m.at(0, 0), 4.0);
        assert_eq!(m.at(1, 0), 8.0);
        assert_eq!(m.at(0, 1), 5.0);
        assert_eq!(m.at(2, 2), 18.0);
    }

    #[test]
    fn frobenius_norm() {
        let m = Mat3::<f64>::identity();
        assert!((m.frobenius_norm() - 3.0_f64.sqrt()).abs() < 1e-10);
    }

    #[test]
    fn add_sub() {
        let a = Mat3::<f64>::identity();
        let b = Mat3::<f64>::identity();
        let sum = a + b;
        assert_eq!(sum.at(0, 0), 2.0);
        assert_eq!(sum.at(0, 1), 0.0);

        let diff = a - b;
        assert_eq!(diff.at(0, 0), 0.0);
    }
}
