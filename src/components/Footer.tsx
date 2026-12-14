import React, { Suspense, lazy, useState } from 'react';
import { BookOpen } from 'lucide-react';

const ProofsModal = lazy(() =>
  import('./ProofsModal').then((m) => ({ default: m.ProofsModal }))
);

const ACTIVE_FORMULAS = [
  '∂u/∂t + (u·∇)u = -∇p + ν∇²u + f(x,t) [1]',
  'u_θ = ∇×(ψ_θ ŷ) ⇒ ∇·u_θ ≡ 0 [2]',
  'd²x/dλ² = -(3/2)r_s h²x/r⁵ + (a_* r_s²/r³)(ŝ×d) [3]',
  'r_+ = (r_s/2)(1+√(1-a_*²)) · I_obs = g³B_λ(gT_eff) [4]',
  'd²x/dτ² = -(GM/r³)x - (3/2)r_s h²x/r⁵ + v×B_g(x) [5]',
  'tan(θ’/2) = √((1-β)/(1+β)) tan(θ/2) · ẍ + 2ζω₀ẋ + ω₀²x = 0 [6]',
];

export const Footer: React.FC = () => {
  const [proofsOpen, setProofsOpen] = useState(false);

  return (
    <>
      <footer className="relative z-10 border-t border-[#E2E8F0]/14 bg-[#030407]/96 px-4 py-4 sm:px-8 lg:px-12">
        <div className="mx-auto max-w-7xl space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-3">
              <span className="font-display text-sm font-bold tracking-[0.12em] text-[#F8FAFC]">
                SmartShip
              </span>
              <span className="font-mono text-[10px] tracking-[0.16em] text-[#94A3B8]">
                TO BE RELEASED
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-4 font-mono text-[10px] text-[#CBD5E1]">
              <button
                type="button"
                onClick={() => setProofsOpen(true)}
                className="inline-flex items-center gap-1.5 rounded-full border border-[#F5C478]/40 bg-[#F5C478]/10 px-3 py-1 text-[9.5px] tracking-wider text-[#F5C478] transition-colors hover:bg-[#F5C478] hover:text-[#030407] cursor-pointer"
              >
                <BookOpen className="h-3 w-3" />
                <span>PROOFS & REFERENCES [1–6]</span>
              </button>

              <a
                href="mailto:founder@smartship.live"
                className="transition-colors hover:text-[#F5C478]"
              >
                founder@smartship.live
              </a>
              <span className="text-[#94A3B8]">© {new Date().getFullYear()} SMARTSHIP</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-t border-[#E2E8F0]/8 pt-2 font-mono text-[9px] leading-relaxed tracking-wider text-[#94A3B8]/85">
            <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1">
              {ACTIVE_FORMULAS.map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setProofsOpen(true)}
                  className="text-left transition-colors hover:text-[#F5C478] sm:whitespace-nowrap cursor-pointer"
                >
                  {f}
                </button>
              ))}
            </div>
            <span className="text-[8.5px] leading-relaxed text-[#64748B]">
              [1] OpenAI ’26; Leray ’34; Stam ’99; Fedkiw ’01 · [2] Raissi–Perdikaris–Karniadakis ’19 (PINN) · [3] Schwarzschild ’16; Luminet ’79; James–Thorne ’15 · [4] Bardeen–Press–Teukolsky ’72; Shakura–Sunyaev ’73 · [5] Lense–Thirring ’18 · [6] Einstein ’05
            </span>
          </div>
        </div>
      </footer>

      {proofsOpen && (
        <Suspense fallback={null}>
          <ProofsModal open={proofsOpen} onClose={() => setProofsOpen(false)} />
        </Suspense>
      )}
    </>
  );
};
