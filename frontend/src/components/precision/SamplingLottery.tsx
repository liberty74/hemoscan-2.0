import { Dices } from "lucide-react";
import { useMemo, useState } from "react";
import {
  requiredSampleSize,
  simulateFieldEstimates,
  wilsonInterval,
} from "../../lib/precision";
import { formatInterval, formatShare } from "./IntervalBar";

const SINGLE_FIELDS = 40;

/**
 * "One field is a lottery" — an interactive demonstration with a KNOWN truth.
 *
 * Forty single-field estimates of the same share are scattered along the
 * axis; underneath, one pooled scan of N fields with its interval. The point a
 * non-specialist takes away in seconds: a single photograph can say almost
 * anything, a scan converges. It is a simulation of sampling error only and is
 * labelled as such.
 */
export function SamplingLottery({
  initialShare = 0.08,
  initialCellsPerField = 20,
  initialFields = 12,
  compact = false,
}: {
  initialShare?: number;
  initialCellsPerField?: number;
  initialFields?: number;
  compact?: boolean;
}) {
  const [share, setShare] = useState(initialShare);
  const [cellsPerField, setCellsPerField] = useState(initialCellsPerField);
  const [fields, setFields] = useState(initialFields);
  const [seed, setSeed] = useState(2026);

  const single = useMemo(
    () => simulateFieldEstimates(share, cellsPerField, SINGLE_FIELDS, seed),
    [share, cellsPerField, seed],
  );
  const pooled = useMemo(() => {
    const perField = simulateFieldEstimates(share, cellsPerField, fields, seed + 7919);
    const k = perField.reduce((sum, est) => sum + Math.round(est * cellsPerField), 0);
    const n = fields * cellsPerField;
    return { k, n, estimate: n ? k / n : 0, interval: wilsonInterval(k, n) };
  }, [share, cellsPerField, fields, seed]);

  const lowest = Math.min(...single);
  const highest = Math.max(...single);
  const neededCells = requiredSampleSize(share, 0.02);
  const neededFields = Math.ceil(neededCells / cellsPerField);

  // Axis spans a little beyond the widest thing drawn, so neither the scatter
  // nor the interval is clipped when the true share is small.
  const axisMax = Math.min(1, Math.max(0.1, highest, pooled.interval[1], share) * 1.15);
  const x = (v: number) => 24 + (v / axisMax) * 652;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => t * axisMax);

  return (
    <div className="rounded-lg border border-slate-elevated bg-graphite-card p-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="max-w-[60ch]">
          <h3 className="font-display text-[20px] leading-tight text-bone">Одно поле — лотерея</h3>
          <p className="mt-1 text-[13px] leading-relaxed text-fog">
            Истинная доля известна заранее. Каждая точка — ответ, который дал бы
            снимок одного поля. Полоса внизу — скан из {fields} полей с 95 %
            интервалом.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setSeed((s) => s + 1)}
          className="inline-flex items-center gap-2 rounded-md border border-slate-elevated px-3 py-1.5 text-[12px] text-fog hover:text-bone"
        >
          <Dices size={13} strokeWidth={1.5} />
          Новый мазок
        </button>
      </div>

      <div className={compact ? "mt-4 grid gap-4 sm:grid-cols-3" : "mt-5 grid gap-5 sm:grid-cols-3"}>
        <Slider
          label="Истинная доля"
          value={share}
          min={0.01}
          max={0.5}
          step={0.01}
          display={formatShare(share, 0)}
          onChange={setShare}
        />
        <Slider
          label="Клеток в одном поле"
          value={cellsPerField}
          min={5}
          max={200}
          step={5}
          display={String(cellsPerField)}
          onChange={setCellsPerField}
        />
        <Slider
          label="Полей в скане"
          value={fields}
          min={1}
          max={60}
          step={1}
          display={String(fields)}
          onChange={setFields}
        />
      </div>

      <svg viewBox="0 0 700 150" className="mt-5 w-full" role="img" aria-label="Разброс оценок одиночных полей и интервал скана">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={8} y2={128} stroke="var(--color-slate-elevated)" />
            <text x={x(t)} y={144} textAnchor="middle" fontSize={10} fill="var(--color-smoke)" fontFamily="var(--font-mono)">
              {(t * 100).toFixed(0)}%
            </text>
          </g>
        ))}
        <text x={24} y={16} fontSize={10} fill="var(--color-fog)" fontFamily="var(--font-sans)">
          ОДНО ПОЛЕ × {SINGLE_FIELDS}
        </text>
        {single.map((v, i) => (
          <circle
            key={i}
            cx={x(v)}
            cy={34 + ((i * 37) % 36)}
            r={4}
            fill="var(--color-fog)"
            fillOpacity={0.55}
            className="transition-all duration-500"
          />
        ))}
        <text x={24} y={94} fontSize={10} fill="var(--color-fog)" fontFamily="var(--font-sans)">
          СКАН · {pooled.n} КЛЕТОК
        </text>
        <rect
          x={x(pooled.interval[0])}
          y={103}
          width={Math.max(2, x(pooled.interval[1]) - x(pooled.interval[0]))}
          height={14}
          rx={7}
          fill="var(--color-pewter)"
          className="transition-all duration-500"
        />
        <rect x={x(pooled.estimate) - 1.5} y={99} width={3} height={22} rx={1.5} fill="var(--color-bone)" className="transition-all duration-500" />
        <line x1={x(share)} x2={x(share)} y1={8} y2={128} stroke="var(--color-bone)" strokeDasharray="3 4" />
        <text x={x(share) + 5} y={16} fontSize={10} fill="var(--color-bone)" fontFamily="var(--font-mono)">
          истина {formatShare(share, 0)}
        </text>
      </svg>

      <div className="mt-4 grid gap-3 sm:grid-cols-3">
        <Stat label="Одно поле говорит" value={`${formatShare(lowest, 0)} … ${formatShare(highest, 0)}`} />
        <Stat
          label={`Скан из ${fields} полей`}
          value={`${formatShare(pooled.estimate)} [${formatInterval(pooled.interval)}]`}
        />
        <Stat label="Для ±2 п.п. нужно" value={`${neededCells} клеток ≈ ${neededFields} полей`} />
      </div>

      <p className="mt-4 text-[11px] leading-relaxed text-smoke">
        Симуляция выборочной погрешности при известной истине. Реальный мазок
        добавляет неоднородность распределения клеток и ошибки классификатора —
        поэтому настоящий разброс одиночных полей ещё больше.
      </p>
    </div>
  );
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  display,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  display: string;
  onChange: (value: number) => void;
}) {
  return (
    <label className="block">
      <span className="flex items-baseline justify-between">
        <span className="label-caps">{label}</span>
        <span className="font-mono text-[12px] text-bone">{display}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="mt-2 w-full accent-[var(--color-bone)]"
      />
    </label>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-slate-elevated bg-obsidian/60 px-3.5 py-3">
      <div className="label-caps">{label}</div>
      <div className="mt-1 font-mono text-[14px] tabular-nums text-bone">{value}</div>
    </div>
  );
}
