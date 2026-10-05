import clsx from "clsx";
import { Link } from "react-router-dom";
import {
  caseTrustSummary,
  cellSets,
  DEFAULT_ALPHA,
  levelPercent,
  type ConformalSet,
  type TrustModel,
} from "../../lib/trust";
import type { AnemiaPatch, CellAnalysis } from "../../lib/types";

/*
 * Trust Layer views. Achromatic like the rest of the evidence surface: hue is
 * reserved for consensus status, and "the model can't tell" is information,
 * not a verdict. Ambiguity is drawn with a dashed outline instead of a colour.
 */

export function SetChips({ set }: { set: ConformalSet }) {
  return (
    <span className="inline-flex flex-wrap items-center gap-1.5">
      {set.labels.map((label) => (
        <span
          key={label}
          className={clsx(
            "rounded border px-1.5 py-0.5 font-mono text-[11px]",
            label === set.top ? "border-pewter text-bone" : "border-dashed border-iron-peak text-fog",
          )}
        >
          {label}
        </span>
      ))}
    </span>
  );
}

/** Per-cell block under the evidence table. */
export function CellTrust({ cell }: { cell: CellAnalysis }) {
  const sets = cellSets(cell);
  if (!sets.length) return null;
  return (
    <div className="mt-5 rounded-lg border border-slate-elevated p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="label-caps">Слой доверия · Keras · {levelPercent(DEFAULT_ALPHA)}</span>
        <Link to="/validation#trust" className="text-[11px] text-smoke hover:text-fog">
          Как это посчитано →
        </Link>
      </div>
      <ul className="mt-3 space-y-2.5">
        {sets.map((set) => (
          <li key={set.role} className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
            <span className="w-[170px] shrink-0 text-[12px] text-fog">{set.label}</span>
            <SetChips set={set} />
            <span className="text-[12px] text-smoke">
              {set.ambiguous
                ? "модель не различает эти классы на этом уровне — нужна оценка врача"
                : "однозначно на этом уровне"}
            </span>
            {set.pooled.length > 0 && (
              <span className="basis-full text-[11px] text-smoke">
                Для класса {set.pooled.join(", ")} мало калибровочных клеток: использован общий порог, гарантия
                по этому классу не заявляется.
              </span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Case-level summary: how much of the case the calibrated models could call. */
export function CaseTrustCard({ cells, patches = [] }: { cells: CellAnalysis[]; patches?: AnemiaPatch[] }) {
  const rows = caseTrustSummary(cells, patches);
  if (!rows.length) return null;
  return (
    <div className="rounded-lg border border-slate-elevated bg-graphite-card p-5">
      <h3 className="font-display text-[20px] text-bone">Уверенность ИИ</h3>
      <p className="mt-1 text-[12px] leading-relaxed text-smoke">
        Конформные множества Keras-стека на уровне {levelPercent(DEFAULT_ALPHA)}. Неоднозначная клетка — та, где модель
        не может выбрать один класс; для анемии счёт идёт по патчам мазка.
      </p>
      <ul className="mt-4 space-y-3.5">
        {rows.map((row) => {
          const share = row.total ? row.ambiguous / row.total : 0;
          return (
            <li key={row.role}>
              <div className="flex items-baseline justify-between gap-3 text-[12px]">
                <span className="text-fog">{row.label}</span>
                <span className="font-mono text-bone">
                  {row.ambiguous} из {row.total}
                  <span className="text-smoke"> неоднозначны</span>
                </span>
              </div>
              <div className="mt-1.5 h-[5px] overflow-hidden rounded-full bg-slate-elevated">
                <div className="h-full rounded-full bg-pewter" style={{ width: `${share * 100}%` }} />
              </div>
            </li>
          );
        })}
      </ul>
      <Link to="/validation#trust" className="mt-4 inline-block text-[12px] text-voltage-blue hover:underline">
        Как это посчитано →
      </Link>
    </div>
  );
}

/** Reliability diagram: accuracy against confidence per bin, bar width ∝ count. */
export function ReliabilityDiagram({ model, size = 180 }: { model: TrustModel; size?: number }) {
  const pad = 22;
  const inner = size - pad * 1.5;
  const x = (v: number) => pad + v * inner;
  const y = (v: number) => size - pad - v * inner;
  const bins = model.reliability.bins;
  const maxCount = Math.max(1, ...bins.map((b) => b.count));
  return (
    <svg
      viewBox={`0 0 ${size} ${size}`}
      className="h-auto w-full max-w-[220px]"
      role="img"
      aria-label={`Диаграмма надёжности: ECE ${model.reliability.ece.toFixed(3)}`}
    >
      <rect x={x(0)} y={y(1)} width={inner} height={inner} fill="none" stroke="var(--color-slate-elevated)" />
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="var(--color-iron-peak)" strokeDasharray="3 3" />
      {bins.map((b) =>
        b.count === 0 ? null : (
          <g key={b.lower}>
            <rect
              x={x(b.lower) + 1}
              y={y(b.accuracy)}
              width={Math.max(1, (b.upper - b.lower) * inner - 2)}
              height={Math.max(0, y(0) - y(b.accuracy))}
              fill="var(--color-pewter)"
              opacity={0.25 + 0.6 * Math.sqrt(b.count / maxCount)}
            />
            <line
              x1={x(b.lower) + 1}
              x2={x(b.upper) - 1}
              y1={y(b.mean_confidence)}
              y2={y(b.mean_confidence)}
              stroke="var(--color-bone)"
              strokeWidth={1.2}
            />
          </g>
        ),
      )}
      <text x={x(0)} y={size - 6} fontSize={9} fill="var(--color-smoke)">
        0
      </text>
      <text x={x(1)} y={size - 6} fontSize={9} fill="var(--color-smoke)" textAnchor="end">
        уверенность 1
      </text>
      <text x={4} y={y(1) + 8} fontSize={9} fill="var(--color-smoke)">
        1
      </text>
    </svg>
  );
}
