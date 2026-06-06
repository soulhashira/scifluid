use scifluid_core::Float;

/// Piecewise-linear color ramp over normalized particle lifetime.
pub struct ColorCurve<T: Float> {
    /// Sorted keyframes: (time_fraction in [0,1], [R, G, B, A]).
    pub keys: Vec<(T, [T; 4])>,
}

/// Piecewise-linear size ramp over normalized particle lifetime.
pub struct SizeCurve<T: Float> {
    /// Sorted keyframes: (time_fraction in [0,1], size).
    pub keys: Vec<(T, T)>,
}

impl<T: Float> ColorCurve<T> {
    /// Evaluate the color at a normalized time `t` in [0, 1].
    /// Linearly interpolates between keyframes.
    pub fn evaluate(&self, t: T) -> [T; 4] {
        if self.keys.is_empty() {
            return [T::ONE, T::ONE, T::ONE, T::ONE];
        }
        if self.keys.len() == 1 || t <= self.keys[0].0 {
            return self.keys[0].1;
        }
        let last = self.keys.len() - 1;
        if t >= self.keys[last].0 {
            return self.keys[last].1;
        }
        for i in 0..last {
            let (t0, c0) = self.keys[i];
            let (t1, c1) = self.keys[i + 1];
            if t >= t0 && t <= t1 {
                let span = t1 - t0;
                let frac = if span > T::EPSILON {
                    (t - t0) / span
                } else {
                    T::ZERO
                };
                return [
                    c0[0] + (c1[0] - c0[0]) * frac,
                    c0[1] + (c1[1] - c0[1]) * frac,
                    c0[2] + (c1[2] - c0[2]) * frac,
                    c0[3] + (c1[3] - c0[3]) * frac,
                ];
            }
        }
        self.keys[last].1
    }
}

impl<T: Float> SizeCurve<T> {
    /// Evaluate the size at a normalized time `t` in [0, 1].
    pub fn evaluate(&self, t: T) -> T {
        if self.keys.is_empty() {
            return T::ONE;
        }
        if self.keys.len() == 1 || t <= self.keys[0].0 {
            return self.keys[0].1;
        }
        let last = self.keys.len() - 1;
        if t >= self.keys[last].0 {
            return self.keys[last].1;
        }
        for i in 0..last {
            let (t0, s0) = self.keys[i];
            let (t1, s1) = self.keys[i + 1];
            if t >= t0 && t <= t1 {
                let span = t1 - t0;
                let frac = if span > T::EPSILON {
                    (t - t0) / span
                } else {
                    T::ZERO
                };
                return s0 + (s1 - s0) * frac;
            }
        }
        self.keys[last].1
    }
}
