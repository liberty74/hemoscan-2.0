import { Gauge } from "lucide-react";
import { useMemo } from "react";
import { precisionReport } from "../../lib/precision";
import type { PrecisionStatus, ProportionEntry, SignalSummary } from "../../lib/precision";
import type { CaseBundle } from "../../lib/types";
import { Card, Chip, Notice, SectionTitle } from "../ui";
import { IntervalBar, formatInterval, formatShare } from "./IntervalBar";
import { SamplingLottery } from "./SamplingLottery";

const STATUS_TEXT: Record<PrecisionStatus, string> = {
  adequate: "точность достаточна",
  wide: "грубая оценка",
  insufficient: "данных недостаточно",
};

/**
 * Case tab «Точность»: every share in the case with the interval it deserves.
 *
 * Derived from the sealed bundle in the browser (the same computation the
 * API exposes as /precision), so it works identically in demo mode. It never
 * changes the consensus colour — a wide interval is a statement about the
 * sample, not a new verdict.
 */
export function PrecisionPanel({ bundle }: { bundle: CaseBundle }) {
  const report = useMemo(() => precisionReport(bundle), [bundle]);
  const formula = report.wbc_formula;
  const rare = report.rare_event;

  return (
    <div className="space-y-6">
      <Card>
        <div className="flex flex-wrap items-start gap-5">
          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg border border-slate-elevated bg-obsidian">
            <Gauge size={20} strokeWidth={1.5} className="text-bone" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="label-caps">Precision Engine</span>
              <Chip tone="outline">{STATUS_TEXT[report.overall.status]}</Chip>
            </div>
            <p className="mt-2 max-w-[80ch] font-display text-[20px] leading-snug text-bone">
              {report.overall.headline}
            </p>
            <p className="mt-2 max-w-[80ch] text-[12px] leading-relaxed text-smoke">
              95 % интервалы Уилсона для долей, точный интервал Гарвуда для счёта.
              Сигналы двух стеков показаны раздельно и как safety union — вероятности
              не усредняются. Статус консенсуса этот расчёт не меняет.
            </p>
          </div>
        </div>
      </Card>

      <div className="grid gap-6 lg:grid-cols-[1fr_380px]">
        <div className="space-y-6">
          <Card>
            <SectionTitle
              hint={`Знаменатель строгого консенсуса: ${formula.denominator} клеток. Цель: ±${Math.round(report.target_half_width * 100)} п.п.`}
            >
              Лейкоцитарная формула с интервалами
            </SectionTitle>
            <div className="space-y-3.5">
              {formula.classes.map((row) => (
                <ShareRow key={row.class} label={row.class} entry={row} />
              ))}
            </div>
            <div className="mt-5 grid gap-3 sm:grid-cols-3">
              <Metric label="WBC в этом поле" value={String(formula.wbc_in_this_field)} />
              <Metric
                label={`Ещё полей до ${formula.manual_differential_cells} клеток`}
                value={formula.additional_fields_for_manual_standard == null ? "—" : `≈${formula.additional_fields_for_manual_standard}`}
              />
              <Metric
                label="Клеток для цели"
                value={String(formula.cells_needed_for_target)}
              />
            </div>
            <p className="mt-3 text-[11px] leading-relaxed text-smoke">
              Даже классический подсчёт 100 клеток даёт заметную выборочную
              погрешность (Rümke, 1975): например, 30 % по 100 клеткам — это
              интервал примерно 22–40 %.
            </p>
          </Card>

          <Card>
            <SectionTitle hint="Доля клеток, на которых модель сформировала сигнал. Это не число больных клеток.">
              Модельные сигналы
            </SectionTitle>
            <div className="space-y-5">
              {[...report.rbc_signals, ...report.wbc_signals].map((signal) => (
                <SignalBlock key={signal.signal} signal={signal} />
              ))}
            </div>
          </Card>
        </div>

        <div className="space-y-4">
          <Card>
            <SectionTitle>Что снимок мог пропустить</SectionTitle>
            <p className="text-[13px] leading-relaxed text-fog">
              Осмотрено <span className="font-mono text-bone">{rare.rbc_examined}</span> эритроцитов.
              Форма, которая встречается у{" "}
              <span className="font-mono text-bone">{formatShare(rare.max_undetected_share)}</span>{" "}
              клеток и чаще, с 95 % вероятностью попала бы в выборку. Более редкие
              формы этот снимок пропустить может.
            </p>
            <dl className="mt-4 space-y-2 text-[12px]">
              <Row label="Увидеть форму с частотой 1 %" value={`${rare.cells_needed_to_see_1_percent} клеток`} />
              <Row label="Увидеть форму с частотой 0,1 %" value={`${rare.cells_needed_to_see_0_1_percent} клеток`} />
            </dl>
          </Card>

          <Card>
            <SectionTitle>Тромбоциты</SectionTitle>
            <div className="font-mono text-[26px] tabular-nums text-bone">{report.platelets.count}</div>
            <p className="mt-1 text-[12px] text-fog">
              95 % интервал счёта (Пуассон):{" "}
              <span className="font-mono text-bone">
                {report.platelets.interval[0].toFixed(1)}–{report.platelets.interval[1].toFixed(1)}
              </span>
            </p>
            <p className="mt-2 text-[11px] leading-relaxed text-smoke">
              {report.platelets.count < 20
                ? "Малый счёт: оценка количества тромбоцитов по одному полю не делается."
                : `Относительная погрешность ±${Math.round((report.platelets.relative_half_width ?? 0) * 100)} %.`}
            </p>
          </Card>

          <Notice tone="limitation">
            Интервалы описывают только выборочную погрешность. Ошибки
            классификатора и неоднородность мазка они не учитывают: реальная
            неопределённость по одному полю больше расчётной.
          </Notice>
        </div>
      </div>

      <SamplingLottery
        initialCellsPerField={Math.max(5, Math.min(200, Math.round((report.cell_counts.RBC || 20) / 5) * 5))}
      />
    </div>
  );
}

function ShareRow({ label, entry }: { label: string; entry: ProportionEntry }) {
  return (
    <div className="grid grid-cols-[96px_1fr_auto] items-center gap-3">
      <span className="truncate text-[12px] text-fog">{label}</span>
      <IntervalBar share={entry.share} interval={entry.interval} />
      <span className="w-[176px] text-right font-mono text-[11px] tabular-nums">
        <span className="text-bone">{formatShare(entry.share)}</span>{" "}
        <span className="text-smoke">[{formatInterval(entry.interval)}]</span>
      </span>
    </div>
  );
}

function SignalBlock({ signal }: { signal: SignalSummary }) {
  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-[13px] text-bone">{signal.label}</span>
        <span className="font-mono text-[11px] text-smoke">
          {signal.union.count} из {signal.union.denominator} клеток
        </span>
      </div>
      <div className="mt-2 space-y-2">
        <ShareRow label="Любой стек" entry={signal.union} />
        <ShareRow label="PyTorch" entry={signal.per_brain.pytorch_brain} />
        <ShareRow label="Keras" entry={signal.per_brain.keras_brain} />
      </div>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-slate-elevated bg-obsidian/60 px-3.5 py-3">
      <div className="label-caps">{label}</div>
      <div className="mt-1 font-mono text-[18px] tabular-nums text-bone">{value}</div>
    </div>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between gap-4 border-b border-slate-elevated pb-2 last:border-0">
      <dt className="text-fog">{label}</dt>
      <dd className="text-right font-mono text-bone">{value}</dd>
    </div>
  );
}
