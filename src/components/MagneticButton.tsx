import React, { useEffect, useRef } from 'react';
import { OscillatorState, stepHarmonicOscillator } from '../physics/harmonicOscillator';

interface MagneticButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  children: React.ReactNode;
  variant?: 'alabaster' | 'hairline';
  strength?: number;
}

/**
 * Magnetic button governed by a real 2D RK4 damped harmonic oscillator:
 *   x'' + 2*zeta*omega0*x' + omega0^2*(x - x_target) = 0
 */
export const MagneticButton: React.FC<MagneticButtonProps> = ({
  children,
  variant = 'alabaster',
  strength = 0.25,
  className = '',
  onClick,
  ...rest
}) => {
  const btnRef = useRef<HTMLButtonElement>(null);
  const targetRef = useRef({ x: 0, y: 0 });
  const stateX = useRef<OscillatorState>({ value: 0, velocity: 0 });
  const stateY = useRef<OscillatorState>({ value: 0, velocity: 0 });
  const rafRef = useRef<number | null>(null);
  const lastTimeRef = useRef<number>(performance.now());

  const ensureLoop = () => {
    if (rafRef.current !== null) return;
    lastTimeRef.current = performance.now();

    const tick = (now: number) => {
      const dt = Math.min((now - lastTimeRef.current) / 1000, 0.032);
      lastTimeRef.current = now;

      // Underdamped harmonic spring: omega0 = 24 rad/s, zeta = 0.56
      stateX.current = stepHarmonicOscillator(stateX.current, targetRef.current.x, 24, 0.56, dt);
      stateY.current = stepHarmonicOscillator(stateY.current, targetRef.current.y, 24, 0.56, dt);

      if (btnRef.current) {
        btnRef.current.style.transform = `translate3d(${stateX.current.value.toFixed(2)}px, ${stateY.current.value.toFixed(2)}px, 0)`;
      }

      const settled =
        Math.abs(stateX.current.value - targetRef.current.x) < 0.03 &&
        Math.abs(stateY.current.value - targetRef.current.y) < 0.03 &&
        Math.abs(stateX.current.velocity) < 0.2 &&
        Math.abs(stateY.current.velocity) < 0.2;

      if (settled) {
        rafRef.current = null;
      } else {
        rafRef.current = requestAnimationFrame(tick);
      }
    };

    rafRef.current = requestAnimationFrame(tick);
  };

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, []);

  const handleMouseMove = (e: React.MouseEvent<HTMLButtonElement>) => {
    const el = btnRef.current;
    if (!el || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const rect = el.getBoundingClientRect();
    targetRef.current = {
      x: (e.clientX - rect.left - rect.width / 2) * strength,
      y: (e.clientY - rect.top - rect.height / 2) * strength,
    };
    ensureLoop();
  };

  const handleMouseLeave = () => {
    targetRef.current = { x: 0, y: 0 };
    ensureLoop();
  };

  const base =
    'group relative inline-flex items-center justify-center gap-2 overflow-hidden rounded-full px-5 py-3 text-[11px] font-semibold tracking-[0.12em] uppercase transition-colors duration-200 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[#F5C478]';

  const variants = {
    alabaster:
      'bg-[#F8FAFC] text-[#030407] hover:bg-[#F5C478] shadow-[0_12px_32px_rgba(0,0,0,0.6)]',
    hairline:
      'border border-[#E2E8F0]/28 bg-[#070A10]/90 text-[#F8FAFC] backdrop-blur-md hover:border-[#F5C478] hover:text-[#F5C478]',
  }[variant];

  return (
    <button
      ref={btnRef}
      data-magnetic
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      onClick={onClick}
      className={`${base} ${variants} ${className}`}
      {...rest}
    >
      <span className="relative z-10 inline-flex items-center gap-2">{children}</span>
    </button>
  );
};
