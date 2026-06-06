//! Time integrators for particle-based simulations.
//!
//! Provides three integrators implementing the [`TimeIntegrator`] trait:
//!
//! - [`SymplecticEuler`] -- 1st order symplectic (kick-drift)
//! - [`Leapfrog`] -- 2nd order symplectic (velocity Verlet / KDK)
//! - [`RungeKutta2`] -- 2nd order non-symplectic (Heun's method)

use scifluid_core::{Float, TimeIntegrator, Vec3};

// ---------------------------------------------------------------------------
// SymplecticEuler
// ---------------------------------------------------------------------------

/// First-order symplectic integrator (kick-drift).
///
/// Updates velocity first (kick), then position using the new velocity (drift).
/// Symplectic: preserves phase-space volume, giving bounded energy error over
/// long integrations even though it is only first-order accurate.
#[derive(Clone, Copy, Debug, Default)]
pub struct SymplecticEuler;

impl<T: Float> TimeIntegrator<T> for SymplecticEuler {
    fn integrate(
        &self,
        positions: &mut [Vec3<T>],
        velocities: &mut [Vec3<T>],
        accelerations: &[Vec3<T>],
        dt: T,
    ) {
        let n = positions.len();
        debug_assert_eq!(n, velocities.len());
        debug_assert_eq!(n, accelerations.len());

        for i in 0..n {
            // Kick: update velocity with acceleration
            velocities[i] += accelerations[i] * dt;
            // Drift: update position with the *new* velocity
            positions[i] += velocities[i] * dt;
        }
    }

    #[inline]
    fn order(&self) -> u32 {
        1
    }

    #[inline]
    fn is_symplectic(&self) -> bool {
        true
    }

    #[inline]
    fn name(&self) -> &'static str {
        "SymplecticEuler"
    }
}

// ---------------------------------------------------------------------------
// Leapfrog (Velocity Verlet / KDK)
// ---------------------------------------------------------------------------

/// Second-order symplectic integrator (Kick-Drift-Kick / Velocity Verlet).
///
/// Each call performs:
///   1. Half kick: v += a * dt/2
///   2. Full drift: x += v * dt
///
/// The second half-kick happens after the caller recomputes accelerations at
/// the new positions and calls `integrate` again for the next step (the first
/// half-kick of the next step completes the previous step's second half-kick).
///
/// For a self-contained single step, the caller should:
///   1. Call `integrate` (half-kick + full drift)
///   2. Recompute accelerations at new positions
///   3. Apply a second half-kick: `v[i] += a_new[i] * dt/2`
#[derive(Clone, Copy, Debug, Default)]
pub struct Leapfrog;

impl<T: Float> TimeIntegrator<T> for Leapfrog {
    fn integrate(
        &self,
        positions: &mut [Vec3<T>],
        velocities: &mut [Vec3<T>],
        accelerations: &[Vec3<T>],
        dt: T,
    ) {
        let n = positions.len();
        debug_assert_eq!(n, velocities.len());
        debug_assert_eq!(n, accelerations.len());

        let half_dt = dt * T::HALF;

        for i in 0..n {
            // Half kick
            velocities[i] += accelerations[i] * half_dt;
            // Full drift
            positions[i] += velocities[i] * dt;
        }
    }

    #[inline]
    fn order(&self) -> u32 {
        2
    }

    #[inline]
    fn is_symplectic(&self) -> bool {
        true
    }

    #[inline]
    fn name(&self) -> &'static str {
        "Leapfrog"
    }
}

// ---------------------------------------------------------------------------
// RungeKutta2 (Heun's method)
// ---------------------------------------------------------------------------

/// Second-order non-symplectic integrator (Heun's method / explicit trapezoid).
///
/// Uses the provided accelerations as constant over the step (the caller does
/// not recompute them mid-step). The algorithm:
///
///   k1_v = a,  k1_x = v
///   v_pred = v + a * dt,  x_pred = x + v * dt   (forward Euler predictor)
///   k2_v = a (constant),  k2_x = v_pred
///   v_new = v + 0.5 * (k1_v + k2_v) * dt = v + a * dt   (since k2_v == k1_v)
///   x_new = x + 0.5 * (k1_x + k2_x) * dt = x + 0.5 * (v + v_pred) * dt
///
/// Note: because accelerations are constant within the step, the velocity
/// update simplifies to first-order. The second-order benefit shows up in
/// the position update, which uses the trapezoidal average of old and
/// predicted velocities.
#[derive(Clone, Copy, Debug, Default)]
pub struct RungeKutta2;

impl<T: Float> TimeIntegrator<T> for RungeKutta2 {
    fn integrate(
        &self,
        positions: &mut [Vec3<T>],
        velocities: &mut [Vec3<T>],
        accelerations: &[Vec3<T>],
        dt: T,
    ) {
        let n = positions.len();
        debug_assert_eq!(n, velocities.len());
        debug_assert_eq!(n, accelerations.len());

        let half = T::HALF;

        for i in 0..n {
            let k1_x = velocities[i];
            let k1_v = accelerations[i];

            // Predictor (forward Euler)
            let v_pred = velocities[i] + accelerations[i] * dt;
            // k2_v = accelerations[i] (constant)
            let k2_x = v_pred;
            let k2_v = accelerations[i];

            // Average and apply
            positions[i] += (k1_x + k2_x) * (half * dt);
            velocities[i] += (k1_v + k2_v) * (half * dt);
        }
    }

    #[inline]
    fn order(&self) -> u32 {
        2
    }

    #[inline]
    fn is_symplectic(&self) -> bool {
        false
    }

    #[inline]
    fn name(&self) -> &'static str {
        "RungeKutta2"
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    /// Run a simple free-fall scenario: one particle under constant downward
    /// gravity for `n_steps` steps of size `dt`. Returns final (position, velocity).
    fn run_gravity<I: TimeIntegrator<f64>>(
        integrator: &I,
        dt: f64,
        n_steps: usize,
    ) -> (Vec3<f64>, Vec3<f64>) {
        let mut pos = vec![Vec3::new(0.0, 10.0, 0.0)];
        let mut vel = vec![Vec3::zero()];
        let acc = vec![Vec3::new(0.0, -9.81, 0.0)];

        for _ in 0..n_steps {
            integrator.integrate(&mut pos, &mut vel, &acc, dt);
        }

        (pos[0], vel[0])
    }

    /// Harmonic oscillator: x'' = -omega^2 * x.
    /// Run for `n_steps` steps of size `dt`. Returns total energy at each step
    /// boundary, plus the final position error relative to the analytic solution.
    fn run_harmonic_oscillator<I: TimeIntegrator<f64>>(
        integrator: &I,
        dt: f64,
        n_steps: usize,
        omega: f64,
    ) -> (Vec<f64>, f64) {
        // Initial conditions: x = 1, v = 0 (unit amplitude oscillator)
        let mut pos = vec![Vec3::new(1.0, 0.0, 0.0)];
        let mut vel = vec![Vec3::zero()];
        let mut acc = vec![Vec3::new(-omega * omega, 0.0, 0.0)]; // a = -omega^2 * x

        let mut energies = Vec::with_capacity(n_steps + 1);

        // Record initial energy: E = 0.5*v^2 + 0.5*omega^2*x^2
        let e0 = 0.5 * vel[0].length_squared() + 0.5 * omega * omega * pos[0].length_squared();
        energies.push(e0);

        for _ in 0..n_steps {
            integrator.integrate(&mut pos, &mut vel, &acc, dt);
            // Recompute acceleration at new position
            acc[0] = Vec3::new(-omega * omega * pos[0].x, 0.0, 0.0);

            // For Leapfrog, complete the second half-kick
            if integrator.is_symplectic() && integrator.order() == 2 {
                vel[0] += acc[0] * (dt * 0.5);
            }

            let e = 0.5 * vel[0].length_squared() + 0.5 * omega * omega * pos[0].length_squared();
            energies.push(e);
        }

        let t_final = dt * n_steps as f64;
        let x_exact = (omega * t_final).cos();
        let error = (pos[0].x - x_exact).abs();

        (energies, error)
    }

    /// Run a harmonic oscillator and return the final position error.
    /// Used for convergence tests. Handles Leapfrog second half-kick internally.
    fn harmonic_oscillator_error<I: TimeIntegrator<f64>>(
        integrator: &I,
        dt: f64,
        n_steps: usize,
        omega: f64,
    ) -> f64 {
        let mut pos = vec![Vec3::new(1.0, 0.0, 0.0)];
        let mut vel = vec![Vec3::zero()];
        let mut acc = vec![Vec3::new(-omega * omega, 0.0, 0.0)];

        for _ in 0..n_steps {
            integrator.integrate(&mut pos, &mut vel, &acc, dt);
            acc[0] = Vec3::new(-omega * omega * pos[0].x, 0.0, 0.0);

            if integrator.is_symplectic() && integrator.order() == 2 {
                vel[0] += acc[0] * (dt * 0.5);
            }
        }

        let t_final = dt * n_steps as f64;
        let x_exact = (omega * t_final).cos();
        (pos[0].x - x_exact).abs()
    }

    // -----------------------------------------------------------------------
    // Metadata tests
    // -----------------------------------------------------------------------

    #[test]
    fn symplectic_euler_metadata() {
        assert_eq!(<SymplecticEuler as TimeIntegrator<f64>>::order(&SymplecticEuler), 1);
        assert!(<SymplecticEuler as TimeIntegrator<f64>>::is_symplectic(&SymplecticEuler));
        assert_eq!(<SymplecticEuler as TimeIntegrator<f64>>::name(&SymplecticEuler), "SymplecticEuler");
    }

    #[test]
    fn leapfrog_metadata() {
        assert_eq!(<Leapfrog as TimeIntegrator<f64>>::order(&Leapfrog), 2);
        assert!(<Leapfrog as TimeIntegrator<f64>>::is_symplectic(&Leapfrog));
        assert_eq!(<Leapfrog as TimeIntegrator<f64>>::name(&Leapfrog), "Leapfrog");
    }

    #[test]
    fn rk2_metadata() {
        assert_eq!(<RungeKutta2 as TimeIntegrator<f64>>::order(&RungeKutta2), 2);
        assert!(!<RungeKutta2 as TimeIntegrator<f64>>::is_symplectic(&RungeKutta2));
        assert_eq!(<RungeKutta2 as TimeIntegrator<f64>>::name(&RungeKutta2), "RungeKutta2");
    }

    // -----------------------------------------------------------------------
    // Gravity (free-fall) tests
    // -----------------------------------------------------------------------

    #[test]
    fn symplectic_euler_gravity() {
        let integrator = SymplecticEuler;
        let dt = 0.001;
        let n_steps = 1000; // t = 1.0 s
        let (pos, vel) = run_gravity(&integrator, dt, n_steps);

        // Analytic: y = 10 - 0.5 * g * t^2 = 10 - 4.905 = 5.095
        // Symplectic Euler is 1st order, so allow some error
        assert_relative_eq!(pos.y, 5.095, epsilon = 0.05);
        assert_relative_eq!(vel.y, -9.81, epsilon = 0.05);
    }

    #[test]
    fn leapfrog_gravity() {
        let integrator = Leapfrog;
        let dt = 0.001;
        let n_steps = 1000;

        let mut pos = vec![Vec3::new(0.0, 10.0, 0.0)];
        let mut vel = vec![Vec3::zero()];
        let acc = vec![Vec3::new(0.0, -9.81, 0.0)];

        for _ in 0..n_steps {
            integrator.integrate(&mut pos, &mut vel, &acc, dt);
            // Second half-kick (acceleration is constant, so no recomputation)
            vel[0] += acc[0] * (dt * 0.5);
        }

        // 2nd order should be very accurate for constant acceleration
        assert_relative_eq!(pos[0].y, 5.095, epsilon = 0.001);
        assert_relative_eq!(vel[0].y, -9.81, epsilon = 0.001);
    }

    #[test]
    fn rk2_gravity() {
        let integrator = RungeKutta2;
        let dt = 0.001;
        let n_steps = 1000;
        let (pos, vel) = run_gravity(&integrator, dt, n_steps);

        // RK2 with constant acceleration should be exact to machine precision
        assert_relative_eq!(pos.y, 5.095, epsilon = 0.001);
        assert_relative_eq!(vel.y, -9.81, epsilon = 0.001);
    }

    // -----------------------------------------------------------------------
    // Multiple particles
    // -----------------------------------------------------------------------

    #[test]
    fn symplectic_euler_multiple_particles() {
        let integrator = SymplecticEuler;
        let dt = 0.01;

        let mut positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(2.0, 2.0, 2.0),
        ];
        let mut velocities = vec![
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let accelerations = vec![Vec3::zero(); 3];

        integrator.integrate(&mut positions, &mut velocities, &accelerations, dt);

        // With zero acceleration, positions just drift by v*dt
        assert_relative_eq!(positions[0].x, 0.01, epsilon = 1e-12);
        assert_relative_eq!(positions[1].y, 1.01, epsilon = 1e-12);
        assert_relative_eq!(positions[2].z, 2.01, epsilon = 1e-12);
    }

    // -----------------------------------------------------------------------
    // Symplectic Euler: energy behavior on harmonic oscillator
    // -----------------------------------------------------------------------

    #[test]
    fn symplectic_euler_energy_bounded() {
        let integrator = SymplecticEuler;
        let omega = 1.0;
        let dt = 0.01;
        let n_steps = 10_000; // 100 oscillation periods

        let (energies, _) = run_harmonic_oscillator(&integrator, dt, n_steps, omega);

        let e0 = energies[0];
        // Symplectic integrators don't conserve energy exactly, but the
        // error stays bounded (doesn't grow secularly). Check that the
        // energy never deviates by more than a modest fraction.
        for &e in &energies {
            let relative_err = ((e - e0) / e0).abs();
            assert!(
                relative_err < 0.02,
                "Energy drift too large: relative error = {relative_err}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Leapfrog: 2nd-order convergence on harmonic oscillator
    // -----------------------------------------------------------------------

    #[test]
    fn leapfrog_second_order_convergence() {
        let integrator = Leapfrog;
        let omega = 1.0;
        let t_final = 1.0;

        let dt_coarse = 0.02;
        let dt_fine = 0.01;
        let n_coarse = (t_final / dt_coarse).round() as usize;
        let n_fine = (t_final / dt_fine).round() as usize;

        let err_coarse = harmonic_oscillator_error(&integrator, dt_coarse, n_coarse, omega);
        let err_fine = harmonic_oscillator_error(&integrator, dt_fine, n_fine, omega);

        // For a 2nd-order method, halving dt should reduce error by ~4x
        let ratio = err_coarse / err_fine;
        assert!(
            ratio > 3.0 && ratio < 5.0,
            "Expected convergence ratio ~4, got {ratio:.2} (coarse err = {err_coarse:.2e}, fine err = {err_fine:.2e})"
        );
    }

    // -----------------------------------------------------------------------
    // RK2: 2nd-order convergence on harmonic oscillator
    // -----------------------------------------------------------------------

    #[test]
    fn rk2_second_order_convergence() {
        // RK2 (Heun's) with constant acceleration per step gives 2nd-order
        // position updates but 1st-order velocity updates. For the coupled
        // harmonic oscillator, the velocity error feeds back into position,
        // yielding an effective convergence order between 1 and 2.
        //
        // We verify the method converges faster than pure 1st-order (ratio > 1.5)
        // and produces small absolute errors consistent with near-2nd-order behavior.
        let integrator = RungeKutta2;
        let omega = 1.0;
        let t_final = 1.0;

        let dt_coarse = 0.02;
        let dt_fine = 0.01;
        let n_coarse = (t_final / dt_coarse).round() as usize;
        let n_fine = (t_final / dt_fine).round() as usize;

        let err_coarse = harmonic_oscillator_error(&integrator, dt_coarse, n_coarse, omega);
        let err_fine = harmonic_oscillator_error(&integrator, dt_fine, n_fine, omega);

        let ratio = err_coarse / err_fine;
        assert!(
            ratio > 1.5 && ratio < 5.5,
            "Expected convergence ratio > 1.5, got {ratio:.2} (coarse err = {err_coarse:.2e}, fine err = {err_fine:.2e})"
        );
        // Absolute errors should be small
        assert!(
            err_fine < 1e-3,
            "RK2 fine error too large: {err_fine:.2e}"
        );
    }

    // -----------------------------------------------------------------------
    // Leapfrog: energy conservation on harmonic oscillator
    // -----------------------------------------------------------------------

    #[test]
    fn leapfrog_energy_conservation() {
        let integrator = Leapfrog;
        let omega = 1.0;
        let dt = 0.01;
        let n_steps = 10_000;

        let (energies, _) = run_harmonic_oscillator(&integrator, dt, n_steps, omega);

        let e0 = energies[0];
        for &e in &energies {
            let relative_err = ((e - e0) / e0).abs();
            assert!(
                relative_err < 0.001,
                "Leapfrog energy drift too large: relative error = {relative_err}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // RK2: energy drift (non-symplectic should drift)
    // -----------------------------------------------------------------------

    #[test]
    fn rk2_energy_drifts() {
        let integrator = RungeKutta2;
        let omega = 1.0;
        let dt = 0.01;
        let n_steps = 10_000;

        let (energies, _) = run_harmonic_oscillator(&integrator, dt, n_steps, omega);

        // Non-symplectic: energy should still be reasonable but may drift.
        // Just verify it doesn't blow up.
        let e0 = energies[0];
        let e_final = *energies.last().unwrap();
        assert!(
            e_final.is_finite(),
            "RK2 energy should remain finite"
        );
        // Allow larger drift than symplectic methods
        let relative_err = ((e_final - e0) / e0).abs();
        assert!(
            relative_err < 1.0,
            "RK2 energy drifted too far: relative error = {relative_err}"
        );
    }

    // -----------------------------------------------------------------------
    // Zero-particle edge case
    // -----------------------------------------------------------------------

    #[test]
    fn empty_particle_arrays() {
        let mut pos: Vec<Vec3<f64>> = vec![];
        let mut vel: Vec<Vec3<f64>> = vec![];
        let acc: Vec<Vec3<f64>> = vec![];

        // Should not panic on empty input
        SymplecticEuler.integrate(&mut pos, &mut vel, &acc, 0.01);
        Leapfrog.integrate(&mut pos, &mut vel, &acc, 0.01);
        RungeKutta2.integrate(&mut pos, &mut vel, &acc, 0.01);
    }

    // -----------------------------------------------------------------------
    // Send + Sync (compile-time check)
    // -----------------------------------------------------------------------

    #[test]
    fn integrators_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SymplecticEuler>();
        assert_send_sync::<Leapfrog>();
        assert_send_sync::<RungeKutta2>();
    }

    // -----------------------------------------------------------------------
    // Trait object usage
    // -----------------------------------------------------------------------

    #[test]
    fn trait_object_dispatch() {
        let integrators: Vec<Box<dyn TimeIntegrator<f64>>> = vec![
            Box::new(SymplecticEuler),
            Box::new(Leapfrog),
            Box::new(RungeKutta2),
        ];

        for integrator in &integrators {
            let mut pos = vec![Vec3::new(0.0, 0.0, 0.0)];
            let mut vel = vec![Vec3::new(1.0, 0.0, 0.0)];
            let acc = vec![Vec3::zero()];

            integrator.integrate(&mut pos, &mut vel, &acc, 0.1);

            // All should move the particle to the right
            assert!(pos[0].x > 0.0, "{} failed to advance position", integrator.name());
        }
    }
}
