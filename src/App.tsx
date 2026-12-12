import { useCallback, useEffect, useRef, useState } from 'react';
import { Footer } from './components/Footer';
import { HeroSection } from './components/HeroSection';
import { Navbar } from './components/Navbar';
import { PrecisionCursor } from './components/PrecisionCursor';
import { Preloader } from './components/Preloader';
import { WebGLStage } from './components/WebGLStage';
import { evaluateOscillatorDecay } from './physics/harmonicOscillator';

export function App() {
  const [booted, setBooted] = useState(false);
  const [pulseSignal, setPulseSignal] = useState(0);
  const [scrollState, setScrollState] = useState({ progress: 0, stretch: 1 });
  const mainRef = useRef<HTMLElement>(null);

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
        const t = Math.max(0, elapsed - idx * 0.08);
        const yPct = evaluateOscillatorDecay(t, 110, 12.5, 0.85);
        el.style.transform = `translate3d(0, ${yPct.toFixed(2)}%, 0)`;
      });

      fades.forEach((el, idx) => {
        const t = Math.max(0, elapsed - (0.08 + idx * 0.06));
        const offset = evaluateOscillatorDecay(t, 22, 11.0, 0.92);
        const alpha = Math.max(0, Math.min(1, 1 - Math.abs(offset) / 22));
        el.style.transform = `translate3d(0, ${offset.toFixed(2)}px, 0)`;
        el.style.opacity = alpha.toFixed(3);
      });

      if (elapsed < 1.35) {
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

  const handleScrollTelemetry = useCallback((progress: number, stretch: number) => {
    setScrollState((prev) =>
      Math.abs(prev.progress - progress) > 0.008 || Math.abs(prev.stretch - stretch) > 0.02
        ? { progress, stretch }
        : prev
    );
  }, []);

  return (
    <div className="relative min-h-screen bg-[#030407] text-[#F8FAFC]">
      {!booted && <Preloader onComplete={() => setBooted(true)} />}

      <PrecisionCursor />

      <WebGLStage pulseSignal={pulseSignal} onScrollTelemetry={handleScrollTelemetry} />

      <Navbar onPulse={handlePulse} />

      <main ref={mainRef} className="relative z-10">
        <HeroSection
          onPulse={handlePulse}
          scrollProgress={scrollState.progress}
          tidalStretch={scrollState.stretch}
        />
      </main>

      <Footer />
    </div>
  );
}

export default App;
