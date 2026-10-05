import { AlertTriangle, CircleCheck, CircleDot, Info, ScanEye } from "lucide-react";
import type { ReactNode } from "react";
import {
  QUALITY_POLICY,
  ZONE_LABEL,
  type GateFinding,
  type GateReport,
} from "../../lib/qualityGate";
import { Chip } from "../ui";

/**
 * Quality Gate verdict for one photograph.
 *
 * Achromatic by design: the only hue in the product belongs to the consensus
 * status, and "is this photo usable" is not a clinical verdict. Severity is
 * carried by icon, weight and wording instead.
 */
export function QualityGatePanel({
  report,
  loading,
  error,
  compact = false,
  title = "Quality Gate",
  source = "browser",
}: {
  report: GateReport | null;
  loading?: boolean;
  error?: string | null;
  compact?: boolean;
  title?: string;
  source?: "browser" | "server";
}) {
  if (loading) {
    return (
      <Shell title={title}>
        <div className="flex items-center gap-2.5 py-3 text-[13px] text-fog">
          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-fog" />
          Измеряем резкость, экспозицию, шум и окраску…
        </div>
      </Shell>
    );
  }
  if (error) {
    return (
      <Shell title={title}>
        <p className="text-[12px] text-fog">{error}</p>
      </Shell>
    );
  }
  if (!report) return null;

  const m = report.metrics;
  const p = QUALITY_POLICY;
  const rows: { label: string; value: string; ratio: number; mark: number; note: string }[] = [
    {
      label: "Резкость",
      value: m.blur_reliable ? (1 - m.crete_blur).toFixed(2) : "ненадёжно",
      ratio: 1 - m.crete_blur,
      mark: 1 - p.blur.warn_above,
      note: "1 − размытие по Crete et al. 2007",
    },
    {
      label: "Засветка",
      value: `${(m.highlight_fraction * 100).toFixed(1)}%`,
      ratio: 1 - Math.min(1, m.highlight_fraction / p.exposure.highlight_fail_fraction),
      mark: 1 - p.exposure.highlight_warn_fraction / p.exposure.highlight_fail_fraction,
      note: "доля пикселей в насыщении",
    },
    {
      label: "Контраст",
      value: m.luma_p99_minus_p1.toFixed(0),
      ratio: Math.min(1, m.luma_p99_minus_p1 / 160),
      mark: p.contrast.warn_below / 160,
      note: "диапазон яркости p99 − p1",
    },
    {
      label: "Шум",
      value: `σ ${m.immerkaer_sigma.toFixed(1)}`,
      ratio: 1 - Math.min(1, m.immerkaer_sigma / p.noise.fail_above),
      mark: 1 - p.noise.warn_above / p.noise.fail_above,
      note: "оценка Immerkær 1996",
    },
    {
      label: "Окраска",
      value: m.colourfulness.toFixed(0),
      ratio: Math.min(1, m.colourfulness / 50),
      mark: p.stain.warn_below / 50,
      note: "цветность Hasler–Süsstrunk 2003",
    },
    {
      label: "Клетки в поле",
      value: `${(m.cell_coverage * 100).toFixed(0)}%`,
      ratio: m.cell_coverage,
      mark: p.field.crowded_coverage_above,
      note: ZONE_LABEL[report.field_zone],
    },
  ];

  return (
    <Shell
      title={title}
      right={<Chip tone="outline">{source === "browser" ? "в браузере" : "на сервере"}</Chip>}
    >
      <div className="flex items-center gap-5">
        <ScoreRing score={report.score} />
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-[15px] text-bone">
            <VerdictIcon verdict={report.verdict} />
            {report.verdict_label}
          </div>
          <p className="mt-1 text-[12px] text-fog">
            Зона мазка: {ZONE_LABEL[report.field_zone]} · {report.image.width_px}×{report.image.height_px} px
          </p>
        </div>
      </div>

      {!compact && (
        <div className="mt-5 space-y-2.5">
          {rows.map((row) => (
            <div key={row.label} className="grid grid-cols-[110px_1fr_88px] items-center gap-3" title={row.note}>
              <span className="text-[12px] text-fog">{row.label}</span>
              <div className="relative h-1.5 rounded-full bg-slate-elevated">
                <div
                  className="absolute inset-y-0 left-0 rounded-full bg-fog"
                  style={{ width: `${Math.max(2, Math.min(100, row.ratio * 100))}%` }}
                />
                <div
                  className="absolute inset-y-[-3px] w-px bg-bone/70"
                  style={{ left: `${Math.max(0, Math.min(100, row.mark * 100))}%` }}
                />
              </div>
              <span className="text-right font-mono text-[11px] tabular-nums text-bone">{row.value}</span>
            </div>
          ))}
        </div>
      )}

      {report.findings.length > 0 && (
        <ul className="mt-5 space-y-2">
          {report.findings.map((finding) => (
            <FindingRow key={finding.code} finding={finding} />
          ))}
        </ul>
      )}

      <p className="mt-4 text-[11px] leading-relaxed text-smoke">
        Оценивается снимок, а не клетки и не пациент. Пороги {report.policy_version} предварительные и
        откалиброваны на домене BCCD; для новой камеры нужна своя калибровка.
      </p>
    </Shell>
  );
}

function Shell({ title, right, children }: { title: string; right?: ReactNode; children: ReactNode }) {
  return (
    <div className="rounded-lg border border-slate-elevated bg-graphite-card p-5">
      <div className="mb-4 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <ScanEye size={15} strokeWidth={1.5} className="text-fog" />
          <span className="label-caps">{title}</span>
        </div>
        {right}
      </div>
      {children}
    </div>
  );
}

function VerdictIcon({ verdict }: { verdict: GateReport["verdict"] }) {
  if (verdict === "accept") return <CircleCheck size={16} strokeWidth={1.75} className="text-bone" />;
  if (verdict === "retake_recommended") return <CircleDot size={16} strokeWidth={1.75} className="text-bone" />;
  return <AlertTriangle size={16} strokeWidth={1.75} className="text-bone" />;
}

function FindingRow({ finding }: { finding: GateFinding }) {
  const Icon = finding.severity === "critical" ? AlertTriangle : finding.severity === "warning" ? CircleDot : Info;
  return (
    <li className="flex gap-2.5 rounded-md border border-slate-elevated bg-obsidian/60 px-3 py-2.5">
      <Icon
        size={14}
        strokeWidth={1.75}
        className={finding.severity === "info" ? "mt-0.5 shrink-0 text-smoke" : "mt-0.5 shrink-0 text-bone"}
      />
      <div className="min-w-0">
        <div className={finding.severity === "critical" ? "text-[12px] font-medium text-bone" : "text-[12px] text-bone"}>
          {finding.message}
        </div>
        <div className="mt-0.5 text-[11px] text-fog">{finding.advice}</div>
      </div>
      <code className="ml-auto shrink-0 self-start text-[9px] text-smoke">{finding.code}</code>
    </li>
  );
}

function ScoreRing({ score }: { score: number }) {
  const radius = 26;
  const circumference = 2 * Math.PI * radius;
  return (
    <svg width={68} height={68} viewBox="0 0 68 68" role="img" aria-label={`Качество снимка ${score} из 100`}>
      <circle cx={34} cy={34} r={radius} fill="none" stroke="var(--color-slate-elevated)" strokeWidth={5} />
      <circle
        cx={34}
        cy={34}
        r={radius}
        fill="none"
        stroke="var(--color-bone)"
        strokeWidth={5}
        strokeLinecap="round"
        strokeDasharray={`${(score / 100) * circumference} ${circumference}`}
        transform="rotate(-90 34 34)"
        className="transition-all duration-700"
      />
      <text x={34} y={39} textAnchor="middle" fontSize={17} fill="var(--color-bone)" fontFamily="var(--font-mono)">
        {score}
      </text>
    </svg>
  );
}
