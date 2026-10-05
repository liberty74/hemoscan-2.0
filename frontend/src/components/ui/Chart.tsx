import {
  cloneElement,
  isValidElement,
  useLayoutEffect,
  useRef,
  useState,
  type ReactElement,
  type ReactNode,
} from "react";
import { CartesianGrid, Line, LineChart, Tooltip, XAxis, YAxis } from "recharts";

/**
 * Chart chrome shared by every plot.
 *
 * Constraints inherited from the design system and the visualization method:
 *  · at most TWO series per chart — a third neutral cannot be both bright
 *    enough for 3:1 contrast and far enough from #a4a19b to stay
 *    distinguishable (measured ΔE 8.8–13.2, floor is 15). A third dimension
 *    becomes a second chart;
 *  · never a second y-axis;
 *  · identity is carried by lightness + legend + direct labels, never by hue,
 *    because hue is reserved for consensus status;
 *  · grid and axes are recessive; marks are thin.
 */

export const SERIES = ["var(--color-series-1)", "var(--color-series-2)"] as const;

const AXIS = {
  stroke: "var(--color-pewter)",
  fontSize: 11,
  fontFamily: "var(--font-mono)",
};

export function ChartFrame({
  title,
  hint,
  legend,
  height = 220,
  children,
}: {
  title: string;
  hint?: string;
  legend?: { label: string; color: string; dashed?: boolean }[];
  height?: number;
  children: ReactNode;
}) {
  return (
    <div className="rounded-lg border border-slate-elevated bg-graphite-card p-5">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-[14px] font-medium text-bone">{title}</h3>
          {hint && <p className="mt-1 max-w-[56ch] text-[11px] text-smoke">{hint}</p>}
        </div>
        {/* A legend is always present for two series — identity is never
            left to colour alone. */}
        {legend && legend.length > 0 && (
          <div className="flex flex-wrap gap-3.5">
            {legend.map((entry) => (
              <span key={entry.label} className="flex items-center gap-1.5 text-[11px] text-fog">
                <svg width="14" height="2" aria-hidden>
                  <line
                    x1="0"
                    y1="1"
                    x2="14"
                    y2="1"
                    stroke={entry.color}
                    strokeWidth="2"
                    strokeDasharray={entry.dashed ? "3 2" : undefined}
                  />
                </svg>
                {entry.label}
              </span>
            ))}
          </div>
        )}
      </div>
      <Measured height={height}>{children}</Measured>
    </div>
  );
}

/**
 * Give the chart real pixel dimensions.
 *
 * Recharts' ResponsiveContainer hands width/height to its direct child. Here
 * the child is DualLine, which never forwarded them to LineChart — so every
 * Time Machine and Lab Radar chart rendered as an empty frame. It also waits
 * for a ResizeObserver callback before drawing anything, which never comes in
 * print, PDF export or a hidden tab. Measuring synchronously on mount and
 * passing the size explicitly fixes both.
 */
function Measured({ height, children }: { height: number; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const update = () => setWidth(Math.floor(element.getBoundingClientRect().width));
    update();
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(update) : null;
    observer?.observe(element);
    window.addEventListener("resize", update);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", update);
    };
  }, []);
  return (
    <div ref={ref} style={{ height }}>
      {width > 0 && isValidElement(children)
        ? cloneElement(children as ReactElement<{ width?: number; height?: number }>, { width, height })
        : null}
    </div>
  );
}

function ChartTooltip({
  active,
  payload,
  label,
  unit,
}: {
  active?: boolean;
  payload?: { name: string; value: number; color: string; dataKey: string }[];
  label?: string;
  unit?: string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-md border border-iron-peak bg-obsidian px-3 py-2 shadow-lg">
      <div className="mb-1.5 font-mono text-[11px] text-fog">{label}</div>
      {payload.map((entry) => (
        <div key={entry.dataKey} className="flex items-center gap-2.5 text-[11px]">
          <span
            className="h-0.5 w-3 shrink-0"
            style={{ backgroundColor: entry.color }}
          />
          <span className="text-fog">{entry.name}</span>
          <span className="ml-auto font-mono tabular-nums text-bone">
            {typeof entry.value === "number" ? entry.value.toFixed(entry.value % 1 === 0 ? 0 : 2) : entry.value}
            {unit}
          </span>
        </div>
      ))}
    </div>
  );
}

/** Two-series line chart. Never more; never a second axis. */
export function DualLine({
  data,
  xKey,
  series,
  unit,
  width,
  height,
}: {
  data: Record<string, unknown>[];
  xKey: string;
  series: { key: string; label: string; dashed?: boolean }[];
  unit?: string;
  /** Supplied by ChartFrame. */
  width?: number;
  height?: number;
}) {
  return (
    <LineChart
      width={width}
      height={height}
      data={data}
      margin={{ top: 4, right: 8, bottom: 0, left: -18 }}
    >
      <CartesianGrid stroke="var(--color-slate-elevated)" vertical={false} />
      <XAxis dataKey={xKey} tickLine={false} axisLine={false} tick={AXIS} />
      <YAxis tickLine={false} axisLine={false} tick={AXIS} width={44} />
      <Tooltip
        content={<ChartTooltip unit={unit} />}
        cursor={{ stroke: "var(--color-pewter)", strokeWidth: 1 }}
      />
      {series.slice(0, 2).map((s, i) => (
        <Line
          key={s.key}
          type="monotone"
          dataKey={s.key}
          name={s.label}
          stroke={SERIES[i]}
          strokeWidth={2}
          strokeDasharray={s.dashed ? "4 3" : undefined}
          dot={false}
          activeDot={{ r: 4, strokeWidth: 0 }}
        />
      ))}
    </LineChart>
  );
}
