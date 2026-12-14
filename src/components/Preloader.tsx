import React, { useEffect, useRef, useState } from 'react';
import { evaluateOscillatorDecay } from '../physics/harmonicOscillator';

interface PreloaderProps {
  ready: boolean;
  onComplete: () => void;
}

export const Preloader: React.FC<PreloaderProps> = ({ ready, onComplete }) => {
  const [progress, setProgress] = useState(0);
  const [exiting, setExiting] = useState(false);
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
    const finish = () => {
      if (doneRef.current) return;
      doneRef.current = true;
      setProgress(100);
      setExiting(true);
      exitTimerRef.current = window.setTimeout(onComplete, 220);
    };

    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      finish();
      return;
    }

    if (ready) {
      finish();
      return;
    }

    const start = performance.now();
    const safetyTimer = window.setTimeout(finish, 450);
    let raf = 0;

    const step = (now: number) => {
      const t = (now - start) / 1000;
      const remaining = evaluateOscillatorDecay(t, 100, 14.0, 1.0);
      setProgress(Math.min(96, Math.max(0, Math.round(100 - remaining))));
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
        <div className="font-display text-5xl font-bold italic tracking-tight text-[#F8FAFC] tabular-nums sm:text-6xl">
          {String(progress).padStart(3, '0')}
        </div>
        <div className="mt-5 h-[1px] w-full bg-[#E2E8F0]/18">
          <div
            className="h-full bg-gradient-to-r from-[#7DD3FC] via-[#F8FAFC] to-[#F5C478] transition-[width] duration-150"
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
