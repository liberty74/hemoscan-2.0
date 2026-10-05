import clsx from "clsx";
import { useMemo, useState } from "react";
import { conformalSet, DEFAULT_ALPHA, levelPercent, TRUST } from "../../lib/trust";

/**
 * "Try it yourself": drag a model's probability and watch the conformal set
 * change. Uses the very thresholds the product uses (lib/trust.ts), so what a
 * visitor sees here is exactly how a cell would be labelled in a case.
 */

const BINARY: { role: string; positive: string; negative: string; pos: string; neg: string }[] = [
  { role: "leukemia", positive: "all", negative: "hem", pos: "ALL-like", neg: "норма" },
  { role: "anemia", positive: "Anemic", negative: "Healthy", pos: "анемический", neg: "норма" },
  { role: "sickle", positive: "sickle", negative: "normal", pos: "серповидный", neg: "норма" },
  { role: "oval", positive: "oval", negative: "normal", pos: "овальный", neg: "норма" },
];

export function TrustPlayground() {
  const [idx, setIdx] = useState(0);
  const [p, setP] = useState(0.62);
  const m = BINARY[idx];
  const model = TRUST.models[m.role];
  const level = model.conformal[DEFAULT_ALPHA];
  const set = conformalSet(m.role, { [m.positive]: p, [m.negative]: 1 - p });

  // Zone edges: the positive label joins the set at 1 - q_pos; the negative
  // label leaves it once 1 - p drops below 1 - q_neg, i.e. at p = q_neg.
  // With no overlap, only the top label is kept and the boundary is simply 0.5.
  const { a, b, ambiguousBand } = useMemo(() => {
    const enter = 1 - level.qhat[m.positive];
    const leave = level.qhat[m.negative];
    return enter < leave ? { a: enter, b: leave, ambiguousBand: true } : { a: 0.5, b: 0.5, ambiguousBand: false };
  }, [level, m]);

  const label = (c: string) => (c === m.positive ? m.pos : m.neg);
  const ambiguous = set?.ambiguous ?? false;

  return (
    <div className="rounded-xl border border-white/[0.06] bg-white/[0.035] p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-[15px] text-bone">Попробуйте сами</h3>
        <div className="flex flex-wrap gap-2">
          {BINARY.map((b, i) => (
            <button
              key={b.role}
              onClick={() => setIdx(i)}
              className={clsx(
                "rounded-full border px-3 py-1 text-[12px] transition-colors",
                i === idx ? "border-bone bg-bone text-carbon-canvas" : "border-white/15 text-fog hover:text-bone",
              )}
            >
              {TRUST.models[b.role].label}
            </button>
          ))}
        </div>
      </div>
      <p className="mt-2 max-w-[70ch] text-[13px] leading-relaxed text-fog">
        Двигайте вероятность, которую Keras-модель дала клетке, и смотрите, какое множество классов вернёт слой доверия на
        уровне {levelPercent(DEFAULT_ALPHA)}. Пороги — те же, что в продукте.
      </p>

      <div className="mt-6">
        <div className="relative h-11 overflow-hidden rounded-lg border border-white/[0.08]">
          <div className="absolute inset-y-0 left-0 bg-white/[0.06]" style={{ width: `${a * 100}%` }} />
          {ambiguousBand && (
            <div
              className="absolute inset-y-0 bg-[repeating-linear-gradient(135deg,rgba(255,255,255,0.10)_0_6px,transparent_6px_12px)]"
              style={{ left: `${a * 100}%`, width: `${(b - a) * 100}%` }}
            />
          )}
          <div className="absolute inset-y-0 right-0 bg-white/[0.12]" style={{ width: `${(1 - b) * 100}%` }} />
          <div className="absolute inset-y-0 w-[3px] -translate-x-1/2 bg-bone shadow-[0_0_12px_rgba(255,255,255,0.6)]" style={{ left: `${p * 100}%` }} />
          <div className="pointer-events-none absolute inset-0 flex items-center justify-between px-3 text-[11px] text-smoke">
            <span>уверенно: {m.neg}</span>
            {ambiguousBand && <span className="hidden sm:inline">модель не различает</span>}
            <span>уверенно: {m.pos}</span>
          </div>
        </div>
        <input
          type="range"
          min={0}
          max={1000}
          value={Math.round(p * 1000)}
          onChange={(e) => setP(Number(e.target.value) / 1000)}
          className="mt-3 w-full accent-[#f5f1ec]"
          aria-label={`Вероятность класса «${m.pos}»`}
        />
        <div className="mt-1 flex justify-between font-mono text-[11px] text-smoke">
          <span>P({m.pos}) = 0</span>
          <span className="text-bone">{p.toFixed(3).replace(".", ",")}</span>
          <span>1</span>
        </div>
      </div>

      <div className="mt-5 flex flex-wrap items-center gap-3">
        <span className="text-[13px] text-fog">Множество:</span>
        <span className="flex gap-1.5">
          {(set?.labels ?? []).map((c) => (
            <span
              key={c}
              className={clsx(
                "rounded border px-2 py-0.5 font-mono text-[12px]",
                c === set?.top ? "border-bone/70 text-bone" : "border-dashed border-white/30 text-fog",
              )}
            >
              {label(c)}
            </span>
          ))}
        </span>
        <span className={clsx("text-[13px]", ambiguous ? "text-bone" : "text-fog")}>
          {ambiguous
            ? "→ модель не может выбрать один класс: клетку смотрит врач"
            : `→ уверенный ответ на уровне ${levelPercent(DEFAULT_ALPHA)}`}
        </span>
      </div>
      <p className="mt-3 text-[12px] leading-relaxed text-smoke">
        Статус кейса от этого не меняется: слой доверия только подсказывает, где модели нельзя верить на слово.
      </p>
    </div>
  );
}
