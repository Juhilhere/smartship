/**
 * Exact Analytical & RK4 Damped Harmonic Oscillator Solver:
 *   x'' + 2 * zeta * omega0 * x' + omega0^2 * (x - target) = 0
 * Used to drive every UI displacement and cursor tracking motion with physical inertia
 * instead of arbitrary cubic-bezier easing.
 */
export interface OscillatorState {
  value: number;
  velocity: number;
}

export function stepHarmonicOscillator(
  state: OscillatorState,
  target: number,
  omega0: number,
  zeta: number,
  dt: number
): OscillatorState {
  const h = Math.min(dt, 0.032);
  const k = omega0 * omega0;
  const c = 2 * zeta * omega0;

  const accel = (x: number, v: number) => -k * (x - target) - c * v;

  const x1 = state.value;
  const v1 = state.velocity;
  const a1 = accel(x1, v1);

  const x2 = x1 + 0.5 * h * v1;
  const v2 = v1 + 0.5 * h * a1;
  const a2 = accel(x2, v2);

  const x3 = x1 + 0.5 * h * v2;
  const v3 = v1 + 0.5 * h * a2;
  const a3 = accel(x3, v3);

  const x4 = x1 + h * v3;
  const v4 = v1 + h * a3;
  const a4 = accel(x4, v4);

  return {
    value: x1 + (h / 6) * (v1 + 2 * v2 + 2 * v3 + v4),
    velocity: v1 + (h / 6) * (a1 + 2 * a2 + 2 * a3 + a4),
  };
}

/**
 * Exact closed-form response of an initially displaced damped harmonic oscillator
 * released from x(0) = x0, v(0) = 0 toward equilibrium x = 0.
 */
export function evaluateOscillatorDecay(
  t: number,
  x0: number,
  omega0: number,
  zeta: number
): number {
  if (t <= 0) return x0;
  if (zeta < 1) {
    const wd = omega0 * Math.sqrt(1 - zeta * zeta);
    return (
      x0 *
      Math.exp(-zeta * omega0 * t) *
      (Math.cos(wd * t) + (zeta / Math.sqrt(1 - zeta * zeta)) * Math.sin(wd * t))
    );
  }
  // Critically damped (zeta = 1)
  return x0 * (1 + omega0 * t) * Math.exp(-omega0 * t);
}
