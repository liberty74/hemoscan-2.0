import type { Interval } from "../../lib/precision";

/**
 * A share drawn with the uncertainty it carries.
 *
 * The filled band is the confidence interval, the white tick the point
 * estimate. Achromatic on purpose: hue is reserved for consensus status, and
 * an interval is not a verdict.
 */
export function IntervalBar({
  share,
  interval,
  target,
  height = 10,
}: {
  share: number | null;
  interval: Interval;
  /** Optional marker, e.g. a grading boundary, drawn as a dashed line. */
  target?: number;
  height?: number;
}) {
  const [low, high] = interval;
  const pct = (v: number) => `${Math.max(0, Math.min(1, v)) * 100}%`;
  return (
    <div
      className="relative w-full overflow-hidden rounded-full bg-slate-elevated"
      style={{ height }}
      role="img"
      aria-label={
        share == null
          ? "Оценка не определена"
          : `Оценка ${(share * 100).toFixed(1)}%, интервал ${(low * 100).toFixed(1)}–${(high * 100).toFixed(1)}%`
      }
    >
      <div
        className="absolute inset-y-0 rounded-full"
        style={{
          left: pct(low),
          width: `calc(${pct(high)} - ${pct(low)})`,
          background: share == null ? "var(--color-iron-peak)" : "var(--color-pewter)",
        }}
      />
      {target != null && (
        <div
          className="absolute inset-y-0 border-l border-dashed border-fog/60"
          style={{ left: pct(target) }}
        />
      )}
      {share != null && (
        <div
          className="absolute inset-y-[-2px] w-[2px] rounded-full bg-bone"
          style={{ left: `calc(${pct(share)} - 1px)` }}
        />
      )}
    </div>
  );
}

export const formatShare = (value: number | null, digits = 1) =>
  value == null ? "—" : `${(value * 100).toFixed(digits)}%`;

export const formatInterval = ([low, high]: Interval, digits = 1) =>
  `${(low * 100).toFixed(digits)}–${(high * 100).toFixed(digits)}%`;
