import React, { useEffect, useRef, useState } from 'react';
import { OscillatorState, stepHarmonicOscillator } from '../physics/harmonicOscillator';

/**
 * Desktop reticle driven by an exact critically damped harmonic oscillator (zeta = 1.0, omega0 = 26 rad/s).
 * Sleeps automatically when settled so idle cursor incurs zero CPU wakeups.
 */
export const PrecisionCursor: React.FC = () => {
  const ringRef = useRef<HTMLDivElement>(null);
  const dotRef = useRef<HTMLDivElement>(null);
  const [enabled, setEnabled] = useState(false);
  const [locked, setLocked] = useState(false);
  const [pressed, setPressed] = useState(false);

  useEffect(() => {
    const finePointer = window.matchMedia('(hover: hover) and (pointer: fine)');
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    if (!finePointer.matches || reduced.matches) return;

    setEnabled(true);
    let mx = window.innerWidth / 2;
    let my = window.innerHeight / 2;
    let stateX: OscillatorState = { value: mx, velocity: 0 };
    let stateY: OscillatorState = { value: my, velocity: 0 };
    let lastTime = performance.now();
    let rafId = 0;

    const tick = (now: number) => {
      const dt = Math.min((now - lastTime) / 1000, 0.032);
      lastTime = now;

      stateX = stepHarmonicOscillator(stateX, mx, 26, 1.0, dt);
      stateY = stepHarmonicOscillator(stateY, my, 26, 1.0, dt);

      if (ringRef.current) {
        ringRef.current.style.transform = `translate3d(${stateX.value.toFixed(1)}px, ${stateY.value.toFixed(1)}px, 0)`;
      }

      const settled =
        Math.abs(stateX.value - mx) < 0.08 &&
        Math.abs(stateY.value - my) < 0.08 &&
        Math.abs(stateX.velocity) < 0.25 &&
        Math.abs(stateY.velocity) < 0.25;

      if (settled) {
        rafId = 0;
      } else {
        rafId = requestAnimationFrame(tick);
      }
    };

    const ensureLoop = () => {
      if (!rafId) {
        lastTime = performance.now();
        rafId = requestAnimationFrame(tick);
      }
    };

    const onMove = (e: PointerEvent) => {
      mx = e.clientX;
      my = e.clientY;
      if (dotRef.current) {
        dotRef.current.style.transform = `translate3d(${mx}px, ${my}px, 0)`;
      }
      const target = e.target as HTMLElement | null;
      const isInteractive = Boolean(target?.closest('a, button, [data-magnetic], input, select'));
      setLocked((prev) => (prev === isInteractive ? prev : isInteractive));
      ensureLoop();
    };

    const onDown = () => setPressed(true);
    const onUp = () => setPressed(false);

    window.addEventListener('pointermove', onMove, { passive: true });
    window.addEventListener('pointerdown', onDown, { passive: true });
    window.addEventListener('pointerup', onUp, { passive: true });

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerdown', onDown);
      window.removeEventListener('pointerup', onUp);
    };
  }, []);

  if (!enabled) return null;

  return (
    <div className="pointer-events-none fixed inset-0 z-[90] overflow-hidden" aria-hidden="true">
      <div ref={ringRef} className="fixed top-0 left-0 -ml-4 -mt-4">
        <div
          className={`flex h-8 w-8 items-center justify-center rounded-full border transition-transform duration-150 ${
            locked
              ? 'scale-150 border-[#F5C478]/80 bg-[#F5C478]/10'
              : 'scale-100 border-[#F8FAFC]/25'
          } ${pressed ? 'scale-75' : ''}`}
        />
      </div>
      <div
        ref={dotRef}
        className="fixed top-0 left-0 -ml-0.5 -mt-0.5 h-1 w-1 rounded-full bg-[#F8FAFC]"
      />
    </div>
  );
};
