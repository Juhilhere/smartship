import React, { useEffect, useState } from 'react';
import { evaluateOscillatorDecay } from '../physics/harmonicOscillator';

interface PreloaderProps {
  onComplete: () => void;
}

export const Preloader: React.FC<PreloaderProps> = ({ onComplete }) => {
  const [progress, setProgress] = useState(0);
  const [exiting, setExiting] = useState(false);

  useEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setProgress(100);
      setExiting(true);
      const t = window.setTimeout(onComplete, 140);
      return () => window.clearTimeout(t);
    }

    const start = performance.now();
    const duration = 0.65;
    let raf = 0;

    const step = (now: number) => {
      const t = (now - start) / 1000;
      // Critically damped harmonic oscillator relaxation toward equilibrium 100%
      const remaining = evaluateOscillatorDecay(t, 100, 10.2, 1.0);
      const pct = Math.min(100, Math.max(0, Math.round(100 - remaining)));
      setProgress(pct);

      if (t < duration) {
        raf = requestAnimationFrame(step);
      } else {
        setProgress(100);
        setExiting(true);
        window.setTimeout(onComplete, 380);
      }
    };

    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [onComplete]);

  return (
    <div
      className={`fixed inset-0 z-[100] flex flex-col justify-between bg-[#030407] p-6 transition-opacity duration-300 sm:p-12 ${
        exiting ? 'pointer-events-none opacity-0' : 'opacity-100'
      }`}
    >
      <div className="flex items-center justify-between font-mono text-[10px] tracking-[0.24em] text-[#94A3B8]">
        <span>SMARTSHIP</span>
        <span>SMARTSHIP.LIVE</span>
      </div>

      <div className="mx-auto flex w-full max-w-sm flex-col items-center">
        <div className="font-display text-5xl font-bold italic tracking-tight text-[#F8FAFC] tabular-nums sm:text-6xl">
          {String(progress).padStart(3, '0')}
        </div>
        <div className="mt-5 h-[1px] w-full bg-[#E2E8F0]/18">
          <div
            className="h-full bg-gradient-to-r from-[#7DD3FC] via-[#F8FAFC] to-[#F5C478]"
            style={{ width: `${progress}%` }}
          />
        </div>
      </div>

      <div className="flex items-center justify-between font-mono text-[10px] tracking-[0.22em] text-[#94A3B8]">
        <span>STEALTH</span>
        <span>TO BE RELEASED</span>
      </div>
    </div>
  );
};
