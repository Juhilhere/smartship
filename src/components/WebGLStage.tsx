import React, { useEffect, useRef, useState } from 'react';
import { SmartShipEngine } from '../webgl/SmartShipEngine';

interface WebGLStageProps {
  pulseSignal: number;
  onScrollTelemetry: (progress: number, tidalStretch: number) => void;
}

export const WebGLStage: React.FC<WebGLStageProps> = ({
  pulseSignal,
  onScrollTelemetry,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<SmartShipEngine | null>(null);
  const [fallback, setFallback] = useState(false);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    try {
      const engine = new SmartShipEngine(el, { autoOrbit: true }, onScrollTelemetry);
      engineRef.current = engine;
      return () => {
        engine.dispose();
        engineRef.current = null;
      };
    } catch {
      setFallback(true);
    }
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
