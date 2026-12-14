import { useCallback, useEffect, useRef, useState } from 'react';
import { Footer } from './components/Footer';
import { HeroSection, ScrollTelemetryCallback } from './components/HeroSection';
import { Navbar } from './components/Navbar';
import { PrecisionCursor } from './components/PrecisionCursor';
import { Preloader } from './components/Preloader';
import { WebGLStage } from './components/WebGLStage';
import { evaluateOscillatorDecay } from './physics/harmonicOscillator';

export function App() {
  const [stageReady, setStageReady] = useState(false);
  const [booted, setBooted] = useState(false);
  const [pulseSignal, setPulseSignal] = useState(0);
  const mainRef = useRef<HTMLElement>(null);
  const scrollListenersRef = useRef<Set<ScrollTelemetryCallback>>(new Set());

  useEffect(() => {
    if (!booted) return;
    const root = mainRef.current;
    if (!root) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    const lines = Array.from(root.querySelectorAll<HTMLElement>('.hero-mask-line'));
    const fades = Array.from(root.querySelectorAll<HTMLElement>('.hero-fade'));
    const start = performance.now();
    let rafId = 0;

    const animate = (now: number) => {
      const elapsed = (now - start) / 1000;

      lines.forEach((el, idx) => {
        const t = Math.max(0, elapsed - idx * 0.06);
        const yPct = evaluateOscillatorDecay(t, 110, 16.0, 0.85);
        el.style.transform = `translate3d(0, ${yPct.toFixed(2)}%, 0)`;
      });

      fades.forEach((el, idx) => {
        const t = Math.max(0, elapsed - (0.05 + idx * 0.04));
        const offset = evaluateOscillatorDecay(t, 22, 14.5, 0.92);
        const alpha = Math.max(0, Math.min(1, 1 - Math.abs(offset) / 22));
        el.style.transform = `translate3d(0, ${offset.toFixed(2)}px, 0)`;
        el.style.opacity = alpha.toFixed(3);
      });

      if (elapsed < 0.85) {
        rafId = requestAnimationFrame(animate);
      } else {
        lines.forEach((el) => {
          el.style.transform = '';
        });
        fades.forEach((el) => {
          el.style.transform = '';
          el.style.opacity = '';
        });
      }
    };

    rafId = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(rafId);
  }, [booted]);

  const handlePulse = useCallback(() => {
    setPulseSignal((prev) => prev + 1);
  }, []);

  const handleStageReady = useCallback(() => {
    setStageReady(true);
  }, []);

  const handlePreloaderComplete = useCallback(() => {
    setBooted(true);
  }, []);

  const subscribeScrollTelemetry = useCallback((cb: ScrollTelemetryCallback) => {
    scrollListenersRef.current.add(cb);
    return () => {
      scrollListenersRef.current.delete(cb);
    };
  }, []);

  const handleScrollTelemetry = useCallback((progress: number, stretch: number) => {
    scrollListenersRef.current.forEach((cb) => cb(progress, stretch));
  }, []);

  return (
    <div className="relative min-h-screen bg-[#030407] text-[#F8FAFC]">
      {!booted && <Preloader ready={stageReady} onComplete={handlePreloaderComplete} />}

      <PrecisionCursor />

      <WebGLStage
        pulseSignal={pulseSignal}
        onScrollTelemetry={handleScrollTelemetry}
        onReady={handleStageReady}
      />

      <Navbar onPulse={handlePulse} />

      <main ref={mainRef} className="relative z-10">
        <HeroSection
          onPulse={handlePulse}
          subscribeScrollTelemetry={subscribeScrollTelemetry}
        />
      </main>

      <Footer />
    </div>
  );
}

export default App;
