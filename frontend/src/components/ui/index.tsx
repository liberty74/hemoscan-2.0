import clsx from "clsx";
import { AlertTriangle, Info } from "lucide-react";
import type { ReactNode } from "react";
import { RESEARCH_ONLY_NOTICE, statusOf } from "../../lib/consensus";
import type { ConsensusStatus } from "../../lib/types";

/* --------------------------------------------------------------- surfaces */

export function Card({
  children,
  className,
  padded = true,
}: {
  children: ReactNode;
  className?: string;
  padded?: boolean;
}) {
  return (
    <div
      className={clsx(
        "rounded-lg border border-slate-elevated bg-graphite-card",
        padded && "p-5",
        className,
      )}
    >
      {children}
    </div>
  );
}

export function SectionTitle({
  children,
  hint,
  right,
}: {
  children: ReactNode;
  hint?: string;
  right?: ReactNode;
}) {
  return (
    <div className="mb-4 flex items-end justify-between gap-4">
      <div>
        <h2 className="font-display text-[20px] leading-tight text-bone">{children}</h2>
        {hint && <p className="mt-1 text-[13px] text-fog">{hint}</p>}
      </div>
      {right}
    </div>
  );
}

export function Label({ children }: { children: ReactNode }) {
  return <div className="label-caps">{children}</div>;
}

/* ---------------------------------------------------------------- actions */

export function Button({
  children,
  onClick,
  variant = "ghost",
  type = "button",
  disabled,
  className,
  title,
}: {
  children: ReactNode;
  onClick?: () => void;
  variant?: "ghost" | "solid" | "quiet";
  type?: "button" | "submit";
  disabled?: boolean;
  className?: string;
  title?: string;
}) {
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      title={title}
      className={clsx(
        "inline-flex items-center justify-center gap-2 rounded-md px-4 py-2 text-[13px] font-medium transition-colors",
        "disabled:cursor-not-allowed disabled:opacity-40",
        // Deliberately achromatic. A coloured CTA would compete with the
        // consensus status, which is the only hue allowed on screen.
        variant === "ghost" &&
          "border border-bone/70 text-bone hover:bg-slate-elevated",
        variant === "solid" &&
          "bg-bone text-carbon-canvas hover:bg-pure-white",
        variant === "quiet" &&
          "border border-slate-elevated text-fog hover:border-pewter hover:text-bone",
        className,
      )}
    >
      {children}
    </button>
  );
}

export function TextLink({ children, onClick }: { children: ReactNode; onClick?: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="text-[13px] font-medium text-voltage-blue hover:underline"
    >
      {children}
    </button>
  );
}

/* ----------------------------------------------------------------- inputs */

export function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: ReactNode;
}) {
  return (
    <label className="block">
      <span className="label-caps">{label}</span>
      <div className="mt-1.5">{children}</div>
      {hint && <p className="mt-1.5 text-[12px] text-smoke">{hint}</p>}
    </label>
  );
}

export const inputClass =
  "w-full rounded-md border border-iron-peak bg-graphite-card px-3 py-2 text-[14px] text-bone placeholder:text-smoke focus:border-voltage-blue focus:outline-none";

/* ------------------------------------------------- consensus status badge */

/**
 * The single component in the codebase allowed to render consensus colour.
 * It takes a typed status — never a free string — so no caller can invent a
 * label or attach a colour to something that is not a consensus decision.
 */
export function StatusBadge({
  status,
  size = "md",
  withNotice = false,
}: {
  status: ConsensusStatus | null;
  size?: "sm" | "md" | "lg";
  withNotice?: boolean;
}) {
  const s = statusOf(status);
  return (
    <div className="inline-flex flex-col gap-1.5">
      <span
        className={clsx(
          "inline-flex items-center gap-2 rounded-md border font-medium uppercase tracking-[0.05em]",
          size === "sm" && "px-2 py-0.5 text-[10px]",
          size === "md" && "px-2.5 py-1 text-[11px]",
          size === "lg" && "px-3.5 py-1.5 text-[13px]",
        )}
        style={{ color: s.fg, backgroundColor: s.bg, borderColor: s.border }}
      >
        <span
          className="inline-block rounded-full"
          style={{
            backgroundColor: s.fg,
            width: size === "lg" ? 8 : 6,
            height: size === "lg" ? 8 : 6,
          }}
        />
        {s.label}
      </span>
      {withNotice && (
        <span className="max-w-[52ch] text-[11px] leading-snug text-smoke">
          {RESEARCH_ONLY_NOTICE}
        </span>
      )}
    </div>
  );
}

/* --------------------------------------------------------- neutral badges */

export function Chip({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "neutral" | "outline";
}) {
  return (
    <span
      className={clsx(
        "inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium uppercase tracking-[0.05em]",
        tone === "neutral" && "bg-slate-elevated text-fog",
        tone === "outline" && "border border-iron-peak text-fog",
      )}
    >
      {children}
    </span>
  );
}

/* ------------------------------------------------------------ evidence UI */

/**
 * A model score is never shown alone. Score, the threshold it was judged
 * against, and the model that produced it always travel together
 * (intended_use.md §7.2).
 */
export function EvidenceTriple({
  score,
  threshold,
  model,
  positive,
  compact = false,
}: {
  score: number | null | undefined;
  threshold?: number;
  model?: string;
  positive?: boolean;
  compact?: boolean;
}) {
  if (score == null) {
    return <span className="font-mono text-[12px] text-smoke">—</span>;
  }
  const crossed = threshold != null && score >= threshold;
  return (
    <span className="inline-flex items-baseline gap-1.5">
      <span
        className="font-mono text-[13px] tabular-nums"
        style={{
          color: positive ?? crossed ? "var(--color-bone)" : "var(--color-fog)",
          fontWeight: (positive ?? crossed) ? 500 : 400,
        }}
      >
        {score.toFixed(score < 0.01 ? 4 : 2)}
      </span>
      {threshold != null && (
        <span className="font-mono text-[11px] text-smoke">/ {threshold}</span>
      )}
      {!compact && model && (
        <span className="font-mono text-[10px] text-smoke">{model}</span>
      )}
    </span>
  );
}

/* ------------------------------------------------------------------ notes */

export function Notice({
  children,
  tone = "info",
}: {
  children: ReactNode;
  tone?: "info" | "limitation";
}) {
  const Icon = tone === "limitation" ? AlertTriangle : Info;
  return (
    <div className="flex gap-2.5 rounded-md border border-slate-elevated bg-obsidian/60 px-3.5 py-3">
      <Icon size={15} className="mt-0.5 shrink-0 text-fog" strokeWidth={1.5} />
      <div className="text-[12px] leading-relaxed text-fog">{children}</div>
    </div>
  );
}

/* ----------------------------------------------------------------- tables */

export function Table({ children }: { children: ReactNode }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-left">{children}</table>
    </div>
  );
}

export function Th({ children, className }: { children?: ReactNode; className?: string }) {
  return (
    <th
      className={clsx(
        "border-b border-slate-elevated pb-2 pr-4 text-[11px] font-medium uppercase tracking-[0.05em] text-fog",
        className,
      )}
    >
      {children}
    </th>
  );
}

export function Td({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <td className={clsx("border-b border-slate-elevated py-2.5 pr-4 text-[13px]", className)}>
      {children}
    </td>
  );
}

/* ------------------------------------------------------------------ state */

export function Loading({ label = "Загрузка" }: { label?: string }) {
  return (
    <div className="flex items-center gap-2.5 py-10 text-[13px] text-fog">
      <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-fog" />
      {label}…
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-slate-elevated py-10 text-center text-[13px] text-smoke">
      {children}
    </div>
  );
}

export function MockTag() {
  return (
    <span
      title="Этот экран работает на демо-данных: соответствующего эндпоинта в бэкенде пока нет."
      className="inline-flex items-center rounded-md border border-iron-peak px-2 py-0.5 font-mono text-[10px] uppercase tracking-[0.08em] text-smoke"
    >
      demo data
    </span>
  );
}
