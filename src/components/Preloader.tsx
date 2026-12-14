import React, { useEffect, useRef, useState } from 'react';
import { evaluateOscillatorDecay } from '../physics/harmonicOscillator';

interface PreloaderProps {
  ready: boolean;
  onComplete: () => void;
}

export const Preloader: React.FC<PreloaderProps> = ({ ready, onComplete }) => {
  const [exiting, setExiting] = useState(false);
  const numRef = useRef<HTMLDivElement>(null);
  const barRef = useRef<HTMLDivElement>(null);
  const doneRef = useRef(false);
  const exitTimerRef = useRef<number | undefined>(undefined);

  useEffect(() => {
    return () => {
      if (exitTimerRef.current !== undefined) {
        window.clearTimeout(exitTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const setVisual = (pct: number) => {
      if (numRef.current) numRef.current.textContent = String(pct).padStart(3, '0');
      if (barRef.current) barRef.current.style.transform = `scaleX(${pct / 100})`;
    };

    const finish = () => {
      if (doneRef.current) return;
      doneRef.current = true;
      setVisual(100);
      setExiting(true);
      exitTimerRef.current = window.setTimeout(onComplete, 220);
    };

    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches || ready) {
      finish();
      return;
    }

    const start = performance.now();
    const safetyTimer = window.setTimeout(finish, 450);
    let raf = 0;

    const step = (now: number) => {
      const t = (now - start) / 1000;
      const remaining = evaluateOscillatorDecay(t, 100, 14.0, 1.0);
      setVisual(Math.min(96, Math.max(0, Math.round(100 - remaining))));
      if (!doneRef.current) {
        raf = requestAnimationFrame(step);
      }
    };

    raf = requestAnimationFrame(step);
    return () => {
      cancelAnimationFrame(raf);
      window.clearTimeout(safetyTimer);
    };
  }, [ready, onComplete]);

  return (
    <div
      className={`fixed inset-0 z-[100] flex flex-col justify-between bg-[#030407] p-6 transition-opacity duration-200 sm:p-12 ${
        exiting ? 'pointer-events-none opacity-0' : 'opacity-100'
      }`}
    >
      <div className="flex items-center justify-between font-mono text-[10px] tracking-[0.24em] text-[#94A3B8]">
        <span>SMARTSHIP</span>
        <span>SMARTSHIP.LIVE</span>
      </div>

      <div className="mx-auto flex w-full max-w-sm flex-col items-center">
        <div
          ref={numRef}
          className="font-display text-5xl font-bold italic tracking-tight text-[#F8FAFC] tabular-nums sm:text-6xl"
        >
          000
        </div>
        <div className="mt-5 h-[1px] w-full overflow-hidden bg-[#E2E8F0]/18">
          <div
            ref={barRef}
            className="h-full w-full origin-left bg-gradient-to-r from-[#7DD3FC] via-[#F8FAFC] to-[#F5C478]"
            style={{ transform: 'scaleX(0)' }}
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
