import React, { useEffect, useRef, useState } from 'react';
import type { SmartShipEngine } from '../webgl/SmartShipEngine';

interface WebGLStageProps {
  pulseSignal: number;
  onScrollTelemetry: (progress: number, tidalStretch: number) => void;
  onReady: () => void;
}

export const WebGLStage: React.FC<WebGLStageProps> = ({
  pulseSignal,
  onScrollTelemetry,
  onReady,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<SmartShipEngine | null>(null);
  const telemetryRef = useRef(onScrollTelemetry);
  const readyRef = useRef(onReady);
  telemetryRef.current = onScrollTelemetry;
  readyRef.current = onReady;
  const [fallback, setFallback] = useState(false);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    let cancelled = false;
    // Defer WebGL compilation by 1 frame so initial DOM paints without blocking
    const rafId = requestAnimationFrame(async () => {
      if (cancelled) return;
      try {
        const { SmartShipEngine: Engine } = await import('../webgl/SmartShipEngine');
        if (cancelled) return;
        const engine = new Engine(
          el,
          { autoOrbit: true },
          (progress, stretch) => telemetryRef.current(progress, stretch),
          () => readyRef.current(),
          () => {
            if (!cancelled) {
              setFallback(true);
              readyRef.current();
            }
          }
        );
        engineRef.current = engine;
      } catch {
        if (!cancelled) {
          setFallback(true);
          readyRef.current();
        }
      }
    });

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (pulseSignal > 0) {
      engineRef.current?.triggerPulse();
    }
  }, [pulseSignal]);

  return (
    <div className="fixed inset-0 z-0 overflow-hidden bg-[#030407]">
      <div ref={containerRef} className="h-full w-full" />

      {fallback && (
        <div
          className="absolute inset-0"
          style={{
            background:
              'radial-gradient(circle at 60% 45%, rgba(245, 196, 120, 0.16), transparent 52%), radial-gradient(circle at 25% 75%, rgba(125, 211, 252, 0.09), transparent 55%), #030407',
          }}
        />
      )}

      <div
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            'radial-gradient(circle at 52% 48%, transparent 36%, rgba(3, 4, 7, 0.55) 100%)',
        }}
      />
    </div>
  );
};
