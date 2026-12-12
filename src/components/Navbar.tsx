import React, { useState } from 'react';
import { Sparkles, Volume2, VolumeX } from 'lucide-react';
import { soundEngine } from '../audio/soundEngine';

interface NavbarProps {
  onPulse: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({ onPulse }) => {
  const [soundOn, setSoundOn] = useState(false);

  const handleToggleSound = () => {
    setSoundOn(soundEngine.toggle());
  };

  return (
    <header className="pointer-events-none fixed inset-x-0 top-0 z-50 px-4 pt-5 sm:px-8 lg:px-12">
      <nav
        aria-label="Top Bar"
        className="mx-auto flex max-w-7xl items-center justify-between"
      >
        <button
          type="button"
          onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
          className="pointer-events-auto flex items-center gap-2.5 rounded-full border border-[#E2E8F0]/15 bg-[#04060B]/70 px-3.5 py-2 backdrop-blur-md transition-colors hover:border-[#F5C478]/50 cursor-pointer"
        >
          <span className="flex h-6 w-6 items-center justify-center rounded-full border border-[#F5C478]/45 bg-[#030407]">
            <svg viewBox="0 0 32 32" className="h-3.5 w-3.5" fill="none" aria-hidden="true">
              <circle cx="16" cy="16" r="4.5" stroke="#F8FAFC" strokeWidth="1.5" />
              <ellipse
                cx="16"
                cy="16"
                rx="11"
                ry="3.6"
                transform="rotate(-24 16 16)"
                stroke="#F5C478"
                strokeWidth="1.2"
              />
            </svg>
          </span>
          <span className="font-display text-sm font-bold tracking-[0.14em] text-[#F8FAFC]">
            SmartShip
          </span>
        </button>

        <div className="pointer-events-auto flex items-center gap-2">
          <button
            data-magnetic
            onClick={() => {
              soundEngine.playImpulse();
              onPulse();
            }}
            className="flex items-center gap-1.5 rounded-full border border-[#E2E8F0]/18 bg-[#04060B]/72 px-3.5 py-2 font-mono text-[10px] tracking-[0.16em] text-[#CBD5E1] backdrop-blur-md transition-colors hover:border-[#F5C478]/65 hover:text-[#F5C478] cursor-pointer"
          >
            <Sparkles className="h-3 w-3 text-[#F5C478]" />
            <span>SURGE</span>
          </button>

          <button
            data-magnetic
            onClick={handleToggleSound}
            aria-label={soundOn ? 'Mute ambient sound' : 'Enable ambient sound'}
            className={`flex items-center gap-1.5 rounded-full border px-3.5 py-2 font-mono text-[10px] tracking-[0.16em] backdrop-blur-md transition-colors cursor-pointer ${
              soundOn
                ? 'border-[#F5C478]/70 bg-[#F5C478]/15 text-[#F5C478]'
                : 'border-[#E2E8F0]/18 bg-[#04060B]/72 text-[#CBD5E1] hover:border-[#F8FAFC]/45 hover:text-[#F8FAFC]'
            }`}
          >
            {soundOn ? <Volume2 className="h-3 w-3" /> : <VolumeX className="h-3 w-3" />}
            <span>{soundOn ? 'AUDIO' : 'SOUND'}</span>
          </button>
        </div>
      </nav>
    </header>
  );
};
