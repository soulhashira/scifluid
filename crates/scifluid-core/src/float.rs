use std::fmt::{Debug, Display};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Trait bound for floating-point types used throughout scifluid.
///
/// Provides constants, math operations, and conversions needed by all
/// simulation code. Implemented for f32 and f64.
pub trait Float:
    Copy
    + Clone
    + Debug
    + Display
    + Send
    + Sync
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const TWO: Self;
    const THREE: Self;
    const HALF: Self;
    const PI: Self;
    const TAU: Self;
    const EPSILON: Self;
    const INFINITY: Self;
    const NEG_INFINITY: Self;

    fn from_f64(v: f64) -> Self;
    fn from_f32(v: f32) -> Self;
    fn from_usize(v: usize) -> Self;
    fn from_i32(v: i32) -> Self;
    fn to_f64(self) -> f64;
    fn to_f32(self) -> f32;
    fn to_i32(self) -> i32;
    fn to_usize(self) -> usize;

    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn cbrt(self) -> Self;
    fn recip(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn round(self) -> Self;
    fn fract(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    fn clamp(self, min: Self, max: Self) -> Self;
    fn powi(self, n: i32) -> Self;
    fn powf(self, n: Self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn log2(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tan(self) -> Self;
    fn asin(self) -> Self;
    fn acos(self) -> Self;
    fn atan2(self, other: Self) -> Self;
    fn signum(self) -> Self;

    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;

    /// Fused multiply-add: self * a + b
    fn mul_add(self, a: Self, b: Self) -> Self;
}

macro_rules! impl_float {
    ($ty:ty, $mod:ident) => {
        impl Float for $ty {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const TWO: Self = 2.0;
            const THREE: Self = 3.0;
            const HALF: Self = 0.5;
            const PI: Self = std::$mod::consts::PI;
            const TAU: Self = std::$mod::consts::TAU;
            const EPSILON: Self = <$ty>::EPSILON;
            const INFINITY: Self = <$ty>::INFINITY;
            const NEG_INFINITY: Self = <$ty>::NEG_INFINITY;

            #[inline]
            fn from_f64(v: f64) -> Self {
                v as Self
            }
            #[inline]
            fn from_f32(v: f32) -> Self {
                v as Self
            }
            #[inline]
            fn from_usize(v: usize) -> Self {
                v as Self
            }
            #[inline]
            fn from_i32(v: i32) -> Self {
                v as Self
            }
            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline]
            fn to_f32(self) -> f32 {
                self as f32
            }
            #[inline]
            fn to_i32(self) -> i32 {
                self as i32
            }
            #[inline]
            fn to_usize(self) -> usize {
                self as usize
            }

            #[inline]
            fn abs(self) -> Self {
                <$ty>::abs(self)
            }
            #[inline]
            fn sqrt(self) -> Self {
                <$ty>::sqrt(self)
            }
            #[inline]
            fn cbrt(self) -> Self {
                <$ty>::cbrt(self)
            }
            #[inline]
            fn recip(self) -> Self {
                <$ty>::recip(self)
            }
            #[inline]
            fn floor(self) -> Self {
                <$ty>::floor(self)
            }
            #[inline]
            fn ceil(self) -> Self {
                <$ty>::ceil(self)
            }
            #[inline]
            fn round(self) -> Self {
                <$ty>::round(self)
            }
            #[inline]
            fn fract(self) -> Self {
                <$ty>::fract(self)
            }
            #[inline]
            fn min(self, other: Self) -> Self {
                <$ty>::min(self, other)
            }
            #[inline]
            fn max(self, other: Self) -> Self {
                <$ty>::max(self, other)
            }
            #[inline]
            fn clamp(self, min: Self, max: Self) -> Self {
                <$ty>::clamp(self, min, max)
            }
            #[inline]
            fn powi(self, n: i32) -> Self {
                <$ty>::powi(self, n)
            }
            #[inline]
            fn powf(self, n: Self) -> Self {
                <$ty>::powf(self, n)
            }
            #[inline]
            fn exp(self) -> Self {
                <$ty>::exp(self)
            }
            #[inline]
            fn ln(self) -> Self {
                <$ty>::ln(self)
            }
            #[inline]
            fn log2(self) -> Self {
                <$ty>::log2(self)
            }
            #[inline]
            fn sin(self) -> Self {
                <$ty>::sin(self)
            }
            #[inline]
            fn cos(self) -> Self {
                <$ty>::cos(self)
            }
            #[inline]
            fn tan(self) -> Self {
                <$ty>::tan(self)
            }
            #[inline]
            fn asin(self) -> Self {
                <$ty>::asin(self)
            }
            #[inline]
            fn acos(self) -> Self {
                <$ty>::acos(self)
            }
            #[inline]
            fn atan2(self, other: Self) -> Self {
                <$ty>::atan2(self, other)
            }
            #[inline]
            fn signum(self) -> Self {
                <$ty>::signum(self)
            }

            #[inline]
            fn is_finite(self) -> bool {
                <$ty>::is_finite(self)
            }
            #[inline]
            fn is_nan(self) -> bool {
                <$ty>::is_nan(self)
            }

            #[inline]
            fn mul_add(self, a: Self, b: Self) -> Self {
                <$ty>::mul_add(self, a, b)
            }
        }
    };
}

impl_float!(f32, f32);
impl_float!(f64, f64);

#[cfg(test)]
mod tests {
    use super::*;

    fn test_float_ops<T: Float>() {
        assert_eq!(T::ZERO + T::ONE, T::ONE);
        assert_eq!(T::ONE + T::ONE, T::TWO);
        assert_eq!(T::TWO * T::HALF, T::ONE);
        assert!(T::from_f64(4.0).sqrt() == T::TWO);
        assert!(T::from_f64(8.0).cbrt() == T::TWO);
        assert!(T::PI > T::THREE);
        assert!(T::TAU > T::PI);
        assert!(T::EPSILON > T::ZERO);
        assert!(!T::ONE.is_nan());
        assert!(T::ONE.is_finite());
        assert!(!T::INFINITY.is_finite());
    }

    fn test_float_conversions<T: Float>() {
        let v = T::from_f64(3.14);
        assert!((v.to_f64() - 3.14).abs() < 0.001);
        assert_eq!(T::from_i32(42).to_i32(), 42);
        assert_eq!(T::from_usize(100).to_usize(), 100);
    }

    fn test_float_trig<T: Float>() {
        let zero = T::ZERO;
        let pi = T::PI;
        assert!((zero.sin()).abs() < T::EPSILON);
        assert!((zero.cos() - T::ONE).abs() < T::EPSILON);
        assert!((pi.sin()).abs() < T::from_f64(1e-6));
    }

    fn test_float_mul_add<T: Float>() {
        let a = T::from_f64(2.0);
        let b = T::from_f64(3.0);
        let c = T::from_f64(4.0);
        // a * b + c = 2*3 + 4 = 10
        let result = a.mul_add(b, c);
        assert!((result - T::from_f64(10.0)).abs() < T::EPSILON);
    }

    #[test]
    fn f64_ops() {
        test_float_ops::<f64>();
    }
    #[test]
    fn f32_ops() {
        test_float_ops::<f32>();
    }
    #[test]
    fn f64_conversions() {
        test_float_conversions::<f64>();
    }
    #[test]
    fn f32_conversions() {
        test_float_conversions::<f32>();
    }
    #[test]
    fn f64_trig() {
        test_float_trig::<f64>();
    }
    #[test]
    fn f32_trig() {
        test_float_trig::<f32>();
    }
    #[test]
    fn f64_mul_add() {
        test_float_mul_add::<f64>();
    }
    #[test]
    fn f32_mul_add() {
        test_float_mul_add::<f32>();
    }
}
