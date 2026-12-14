import React, { useEffect, useRef, useState } from 'react';
import { ArrowRight, Check } from 'lucide-react';
import { soundEngine } from '../audio/soundEngine';
import { MagneticButton } from './MagneticButton';

export type ScrollTelemetryCallback = (progress: number, tidalStretch: number) => void;

interface HeroSectionProps {
  onPulse: () => void;
  subscribeScrollTelemetry: (cb: ScrollTelemetryCallback) => () => void;
}

const STORAGE_KEY = 'smartship_release_notify_v1';

export const HeroSection: React.FC<HeroSectionProps> = ({
  onPulse,
  subscribeScrollTelemetry,
}) => {
  const [email, setEmail] = useState('');
  const [savedEmail, setSavedEmail] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const backdropRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const statusRef = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    try {
      const existing = localStorage.getItem(STORAGE_KEY);
      if (existing) setSavedEmail(existing);
    } catch {
      // Ignore storage limits
    }
  }, []);

  useEffect(() => {
    let lastStatus = '';
    return subscribeScrollTelemetry((scrollProgress, tidalStretch) => {
      const fadeProgress = Math.min(scrollProgress / 0.26, 1);
      const heroOpacity = Math.max(0, 1 - fadeProgress * 1.15);
      const liftPx = -fadeProgress * 36;

      if (backdropRef.current) {
        backdropRef.current.style.opacity = heroOpacity.toFixed(3);
      }
      if (contentRef.current) {
        contentRef.current.style.opacity = heroOpacity.toFixed(3);
        contentRef.current.style.pointerEvents = heroOpacity < 0.15 ? 'none' : 'auto';
        contentRef.current.style.transform = `translate3d(0, ${liftPx.toFixed(1)}px, 0)`;
      }
      if (statusRef.current) {
        const nextStatus =
          scrollProgress < 0.08
            ? 'Scroll to revolve in orbit · Move pointer across disk fluid'
            : scrollProgress < 0.85
            ? `POV Geodesic Inspiral · Tidal Gradient ${tidalStretch.toFixed(2)}×`
            : 'Inner Orbital Equilibrium';
        if (nextStatus !== lastStatus) {
          lastStatus = nextStatus;
          statusRef.current.textContent = nextStatus;
        }
      }
    });
  }, [subscribeScrollTelemetry]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    const trimmed = email.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(trimmed)) {
      setError('Enter a valid email address.');
      return;
    }

    try {
      localStorage.setItem(STORAGE_KEY, trimmed);
    } catch {
      // Non-fatal
    }

    soundEngine.playImpulse();
    onPulse();
    setSavedEmail(trimmed);
    setEmail('');
  };

  const handleReset = () => {
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Non-fatal
    }
    setSavedEmail(null);
    setError(null);
  };

  return (
    <section className="relative h-[300vh]">
      {/* Sticky full-viewport POV window gliding around the Kerr black hole horizon */}
      <div className="sticky top-0 flex h-screen flex-col justify-between px-4 pt-28 pb-8 sm:px-8 lg:px-12">
        <div
          ref={backdropRef}
          className="pointer-events-none absolute inset-0 z-0 transition-opacity duration-300"
          style={{
            opacity: 1,
            background:
              'radial-gradient(ellipse 58% 76% at 16% 52%, rgba(2,3,6,0.92) 0%, rgba(2,3,6,0.62) 44%, rgba(2,3,6,0) 82%)',
          }}
        />

        <div
          ref={contentRef}
          className="my-auto mx-auto w-full max-w-7xl"
          style={{
            opacity: 1,
            pointerEvents: 'auto',
            transform: 'translate3d(0, 0px, 0)',
          }}
        >
          <div className="relative z-10 max-w-xl rounded-3xl border border-[#E2E8F0]/14 bg-[#030407]/75 p-6 backdrop-blur-md sm:border-0 sm:bg-transparent sm:p-0 sm:backdrop-blur-none">
            <div className="hero-fade mb-5 inline-flex items-center gap-2.5 font-mono text-[10px] tracking-[0.26em] text-[#CBD5E1] uppercase">
              <span className="h-1.5 w-1.5 rounded-full bg-[#F5C478] animate-pulse" />
              <span>SMARTSHIP.LIVE · TO BE RELEASED</span>
            </div>

            <h1 className="font-display text-4xl leading-[1.06] font-bold tracking-[-0.02em] text-[#F8FAFC] sm:text-6xl lg:text-[4.75rem]">
              <span className="mask-line">
                <span className="hero-mask-line block">Beyond the</span>
              </span>
              <span className="mask-line mt-0.5">
                <span className="hero-mask-line flex flex-wrap items-baseline gap-x-3">
                  <em className="font-serif font-semibold italic text-[#F5C478]">
                    event
                  </em>
                  <span className="text-[#F8FAFC]">horizon.</span>
                </span>
              </span>
            </h1>

            <p className="hero-fade mt-5 max-w-md text-sm leading-[1.75] text-[#CBD5E1] sm:text-[15.5px]">
              Something unrevealed is taking form in silence. Scroll to revolve through the
              accretion field, or leave an address below.
            </p>

            <div className="hero-fade mt-8">
              {savedEmail ? (
                <div className="inline-flex flex-wrap items-center gap-3 rounded-full border border-[#F5C478]/45 bg-[#050810]/88 px-5 py-3 backdrop-blur-md">
                  <Check className="h-4 w-4 text-[#F5C478]" />
                  <span className="text-xs text-[#F8FAFC]">
                    Recorded for <strong className="font-medium">{savedEmail}</strong>
                  </span>
                  <button
                    type="button"
                    onClick={handleReset}
                    className="ml-2 font-mono text-[10px] tracking-wider text-[#94A3B8] underline underline-offset-4 hover:text-[#F8FAFC] cursor-pointer"
                  >
                    Change
                  </button>
                </div>
              ) : (
                <form
                  onSubmit={handleSubmit}
                  noValidate
                  className="flex max-w-md flex-col gap-2.5 sm:flex-row sm:items-center sm:rounded-full sm:border sm:border-[#E2E8F0]/22 sm:bg-[#050810]/85 sm:p-1.5 sm:backdrop-blur-md"
                >
                  <label htmlFor="release-email" className="sr-only">
                    Email address
                  </label>
                  <input
                    id="release-email"
                    type="email"
                    required
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="Enter your email"
                    className="w-full rounded-full border border-[#E2E8F0]/22 bg-[#050810]/85 px-4 py-3 text-sm text-[#F8FAFC] placeholder-[#94A3B8] outline-none sm:border-0 sm:bg-transparent sm:py-2"
                  />
                  <MagneticButton
                    type="submit"
                    variant="alabaster"
                    className="shrink-0 !px-5 !py-2.5 !text-[10px]"
                  >
                    <span>Notify Me</span>
                    <ArrowRight className="h-3.5 w-3.5" />
                  </MagneticButton>
                </form>
              )}

              {error && (
                <p role="alert" className="mt-2 font-mono text-[11px] text-[#F5C478]">
                  {error}
                </p>
              )}
            </div>
          </div>
        </div>

        {/* Minimal POV Descent Indicator along bottom edge of sticky window */}
        <div className="relative z-10 mx-auto flex w-full max-w-7xl items-center justify-between font-mono text-[10px] tracking-[0.2em] text-[#94A3B8] uppercase">
          <span ref={statusRef}>Scroll to revolve in orbit · Move pointer across disk fluid</span>
          <span className="hidden sm:inline text-[#CBD5E1]">SMARTSHIP.LIVE</span>
        </div>
      </div>
    </section>
  );
};
