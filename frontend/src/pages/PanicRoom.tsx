import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ShieldAlert } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Page } from "../components/layout/AppShell";
import {
  Button,
  Card,
  Chip,
  Empty,
  EvidenceTriple,
  Label,
  Loading,
  Notice,
  SectionTitle,
  StatusBadge,
} from "../components/ui";
import { CellCrop, SmearCanvas } from "../components/ui/SmearCanvas";
import { api } from "../lib/api";
import { caseImage } from "../lib/caseImages";
import { useArtifactUrl } from "../lib/useArtifact";
import { relative } from "../lib/format";
import type { AlertTimelineEvent, AlertTimelineOut } from "../lib/types";
import { useSession } from "../store/session";

const CHANNEL: Record<string, string> = { telegram: "Telegram", email: "почта" };

function clock(at: string): string {
  return new Date(at).toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit" });
}

function minutes(value: number | null): string {
  if (value === null) return "—";
  return value < 1 ? "< 1 мин" : `${Math.round(value)} мин`;
}

function describe(event: AlertTimelineEvent): string {
  const where = `${CHANNEL[event.channel ?? ""] ?? event.channel} ${event.recipient ?? ""}`.trim();
  switch (event.kind) {
    case "raised":
      return `Тревога поднята · ${event.detail ?? ""}`;
    case "notified":
      return event.level ? `Эскалация ${event.level}: ${where}` : `Смене: ${where}`;
    case "notify_failed":
      return `Не доставлено: ${where}${event.detail ? ` — ${event.detail}` : ""}`;
    case "acknowledged":
      return `Подтверждено: ${event.actor ?? "сотрудник"}${event.detail ? ` · «${event.detail}»` : ""}`;
    case "resolved":
      return `Закрыто решением врача: ${event.actor ?? "врач"}`;
  }
}

/** Plan §8: who was told, when, and how long until a person looked. */
function AlertJournal({ timeline }: { timeline: AlertTimelineOut }) {
  const notified = timeline.events.some((e) => e.kind === "notified" || e.kind === "notify_failed");
  return (
    <Card>
      <SectionTitle hint="Кому и когда ушло уведомление, кто подтвердил.">Журнал тревоги</SectionTitle>
      <ol className="space-y-2 text-[12px]">
        {timeline.events.map((event, index) => (
          <li key={index} className="flex gap-3">
            <span className="w-11 shrink-0 font-mono text-[11px] tabular-nums text-smoke">{clock(event.at)}</span>
            <span className={event.kind === "notify_failed" ? "text-bone" : "text-fog"}>{describe(event)}</span>
          </li>
        ))}
      </ol>
      <dl className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-elevated pt-3 text-[12px]">
        <div>
          <dt className="text-smoke">До первого сообщения</dt>
          <dd className="font-mono text-bone">{minutes(timeline.minutes_to_first_notice)}</dd>
        </div>
        <div>
          <dt className="text-smoke">До подтверждения</dt>
          <dd className="font-mono text-bone">{minutes(timeline.minutes_to_acknowledge)}</dd>
        </div>
      </dl>
      {!notified && (
        <p className="mt-3 text-[11px] leading-relaxed text-smoke">
          Уведомления в Telegram и на почту не отправлялись: на сервере они выключены
          (HEMOSCAN_NOTIFY_ENABLED).
        </p>
      )}
    </Card>
  );
}

/**
 * Critical review mode.
 *
 * Opens on any unresolved critical alert. Acknowledging records that a human
 * has seen it — it never resolves it. Resolution happens only through a
 * submitted review on the case, which is why the primary action here links
 * into the review panel rather than offering a dismiss button.
 */
export function PanicRoom() {
  const queryClient = useQueryClient();
  const { can } = useSession();
  const [note, setNote] = useState("");
  // Declared before any early return — hooks must not sit behind a branch.
  const [selected, setSelected] = useState<string | null>(null);

  const alerts = useQuery({ queryKey: ["alerts"], queryFn: () => api.listAlerts() });
  const cases = useQuery({ queryKey: ["cases"], queryFn: () => api.listCases() });

  // The case behind the highest-priority unresolved critical alert. Fetching a
  // fixed case ID here would show one case's cells while describing another's
  // alert — the kind of mismatch this screen exists to prevent.
  const firstCritical = (alerts.data?.items ?? []).find(
    (a) => a.severity === "critical" && a.status !== "resolved",
  );
  const focusCaseId =
    cases.data?.items.find((c) => c.id === firstCritical?.case_pk)?.case_id ?? "";

  const bundle = useQuery({
    queryKey: ["bundle", focusCaseId],
    queryFn: () => api.getBundle(focusCaseId),
    enabled: Boolean(focusCaseId),
  });

  const resolvedImage = caseImage(
    focusCaseId,
    bundle.data?.artifacts.find((a) => a.kind === "source_image")?.artifact_id,
  );
  const { url: smearUrl } = useArtifactUrl(
    focusCaseId,
    resolvedImage.artifactId,
    resolvedImage.url,
  );
  const smearImage = { ...resolvedImage, url: smearUrl };

  // Who was told and who looked. Polled: the notifier and colleagues change
  // it while this screen is open.
  const timeline = useQuery({
    queryKey: ["alert-timeline", firstCritical?.id],
    queryFn: () => api.getAlertTimeline(firstCritical!.id),
    enabled: Boolean(firstCritical?.id),
    refetchInterval: 30_000,
  });

  const acknowledge = useMutation({
    mutationFn: (alertId: string) => api.acknowledgeAlert(alertId, note),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["alerts"] });
      void queryClient.invalidateQueries({ queryKey: ["alert-timeline"] });
    },
  });

  if (alerts.isLoading || bundle.isLoading) {
    return (
      <Page title="Panic Room">
        <Loading />
      </Page>
    );
  }

  const critical = (alerts.data?.items ?? []).filter(
    (a) => a.severity === "critical" && a.status !== "resolved",
  );

  if (critical.length === 0) {
    return (
      <Page title="Panic Room" subtitle="Открытых критических сигналов нет.">
        <Empty>Очередь критических тревог пуста</Empty>
      </Page>
    );
  }

  const primary = critical[0];
  const primaryCase = cases.data?.items.find((c) => c.id === primary.case_pk);
  const cells = bundle.data?.cells_analysis ?? [];

  // Ranked by the highest ALL-like probability either stack produced, so the
  // most suspicious cell is always first regardless of which brain saw it.
  const suspiciousWbc = cells
    .filter((c) => c.canonical_type === "WBC")
    .map((cell) => {
      const scores = cell.expert_assessments
        .filter((a) => a.expert_role === "leukemia")
        .map((a) => a.scores.all ?? 0);
      return { cell, best: Math.max(0, ...scores), scores };
    })
    .sort((a, b) => b.best - a.best);

  // The most suspicious cell is pre-selected until the reviewer picks another.
  const activeCell = selected ?? suspiciousWbc[0]?.cell.cell_id ?? null;

  return (
    <div className="min-h-screen" style={{ backgroundColor: "var(--color-carbon-canvas)" }}>
      {/* A full-width band, not a toast: a Red case takes over the screen. */}
      <div
        className="border-b px-8 py-5"
        style={{
          borderColor: "var(--color-consensus-red)",
          backgroundColor: "var(--color-consensus-red-dim)",
        }}
      >
        <div className="mx-auto flex max-w-[1360px] flex-wrap items-center gap-4">
          <ShieldAlert size={22} strokeWidth={1.75} style={{ color: "var(--color-consensus-red)" }} />
          <div>
            <div
              className="text-[15px] font-medium uppercase tracking-[0.1em]"
              style={{ color: "var(--color-consensus-red)" }}
            >
              Critical case · требуется ручная проверка
            </div>
            <div className="mt-0.5 text-[12px] text-fog">
              {critical.length} открытых критических сигнала · автоматическое
              закрытие запрещено
            </div>
          </div>
          {primaryCase && (
            <Link
              to={`/app/cases/${primaryCase.case_id}`}
              className="ml-auto rounded-md border border-bone/70 px-4 py-2 text-[13px] font-medium text-bone hover:bg-slate-elevated"
            >
              Открыть кейс и подписать решение
            </Link>
          )}
        </div>
      </div>

      <div className="mx-auto max-w-[1360px] px-8 py-8">
        <div className="mb-6">
          <h1 className="font-display text-[32px] leading-tight text-bone">
            {primaryCase?.case_id ?? "Критический кейс"}
          </h1>
          <p className="mt-2 max-w-[70ch] text-[13px] leading-relaxed text-fog">
            {primary.message}
          </p>
        </div>

        <div className="grid gap-6 lg:grid-cols-[1fr_420px]">
          <div className="space-y-6">
            <div>
              <SectionTitle hint="Отсортированы по максимальной вероятности любого из двух стеков.">
                Наиболее подозрительные WBC
              </SectionTitle>
              <div className="space-y-2">
                {suspiciousWbc.slice(0, 8).map(({ cell, best, scores }) => {
                  const isFlagged = best >= 0.5;
                  return (
                    <button
                      key={cell.cell_id}
                      onClick={() => setSelected(cell.cell_id)}
                      className="flex w-full items-center gap-4 rounded-lg border p-3 text-left transition-colors hover:bg-slate-elevated"
                      style={{
                        borderColor: isFlagged
                          ? "var(--color-consensus-red)"
                          : "var(--color-slate-elevated)",
                        backgroundColor:
                          activeCell === cell.cell_id
                            ? "var(--color-slate-elevated)"
                            : "var(--color-graphite-card)",
                      }}
                    >
                      <CellCrop cell={cell} size={56} imageUrl={smearImage.url} />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2.5">
                          <span className="font-mono text-[14px] text-bone">{cell.display_id}</span>
                          <StatusBadge
                            status={cell.fused_cell_status as "Green" | "Yellow" | "Red"}
                            size="sm"
                          />
                        </div>
                        <div className="mt-1.5 flex flex-wrap gap-3 text-[11px]">
                          <span className="text-smoke">
                            PyTorch{" "}
                            <EvidenceTriple score={scores[0]} threshold={0.5} compact />
                          </span>
                          <span className="text-smoke">
                            Keras <EvidenceTriple score={scores[1]} threshold={0.5} compact />
                          </span>
                        </div>
                      </div>
                      <div className="shrink-0 text-right">
                        <Label>P(ALL-like) max</Label>
                        <div
                          className="font-mono text-[20px] tabular-nums"
                          style={{
                            color: isFlagged
                              ? "var(--color-consensus-red)"
                              : "var(--color-fog)",
                          }}
                        >
                          {best.toFixed(2)}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div>
              <SectionTitle hint="Помеченные объекты выделены; остальные — тонкой линией.">
                Карта клеток
              </SectionTitle>
              <SmearCanvas
                cells={cells}
                selectedId={activeCell}
                onSelect={setSelected}
                className="aspect-[16/10]"
                imageUrl={smearImage.url}
                synthetic={!smearImage.detectionsAreReal}
              />
            </div>
          </div>

          {/* ------------------------------------------------------- rail */}
          <div className="space-y-4">
            <Card>
              <SectionTitle>Согласие стеков</SectionTitle>
              <dl className="space-y-2.5 text-[12px]">
                {[
                  ["Оба стека завершились", bundle.data?.consensus_summary.both_brains_completed ? "да" : "нет"],
                  ["Техническое согласие", bundle.data?.consensus_summary.technical_agreement],
                  ["Качество решения", bundle.data?.consensus_summary.decision_quality],
                  ["Деградированный консенсус", bundle.data?.consensus_summary.degraded_consensus ? "да" : "нет"],
                ].map(([label, value]) => (
                  <div key={label as string} className="flex justify-between border-b border-slate-elevated pb-2 last:border-0">
                    <dt className="text-fog">{label}</dt>
                    <dd className="font-mono text-bone">{String(value)}</dd>
                  </div>
                ))}
              </dl>
              <p className="mt-3 text-[11px] leading-relaxed text-smoke">
                Совпадение стеков — техническое подтверждение между фреймворками,
                а не независимое клиническое подтверждение.
              </p>
            </Card>

            <Card>
              <SectionTitle>Качество образца</SectionTitle>
              <dl className="space-y-2 text-[12px]">
                {Object.entries(bundle.data?.quality_summary.cell_counts ?? {}).map(([k, v]) => (
                  <div key={k} className="flex justify-between border-b border-slate-elevated pb-2 last:border-0">
                    <dt className="text-fog">{k}</dt>
                    <dd className="font-mono text-bone">{v}</dd>
                  </div>
                ))}
              </dl>
              {(bundle.data?.quality_summary.warnings ?? []).map((w) => (
                <div key={w.code} className="mt-2.5">
                  <Notice tone="limitation">{w.message}</Notice>
                </div>
              ))}
            </Card>

            {can("alert:acknowledge") && primary.status === "open" && (
              <Card>
                <SectionTitle hint="Фиксирует, что человек увидел тревогу. Не закрывает её.">
                  Подтвердить получение
                </SectionTitle>
                <textarea
                  className="min-h-[72px] w-full resize-y rounded-md border border-iron-peak bg-graphite-card px-3 py-2 text-[13px] text-bone placeholder:text-smoke focus:border-voltage-blue focus:outline-none"
                  placeholder="Комментарий (необязательно)"
                  value={note}
                  onChange={(e) => setNote(e.target.value)}
                />
                <Button
                  variant="quiet"
                  className="mt-3 w-full"
                  disabled={acknowledge.isPending}
                  onClick={() => acknowledge.mutate(primary.id)}
                >
                  {acknowledge.isPending ? "Отправка…" : "Подтвердить получение"}
                </Button>
                <p className="mt-3 text-[11px] leading-relaxed text-smoke">
                  Тревога будет закрыта только после подачи врачебного решения по
                  кейсу — со ссылкой на это решение.
                </p>
              </Card>
            )}

            {timeline.data && <AlertJournal timeline={timeline.data} />}

            <Card>
              <SectionTitle>Другие критические</SectionTitle>
              <div className="space-y-2">
                {critical.slice(1).map((alert) => {
                  const relatedCase = cases.data?.items.find((c) => c.id === alert.case_pk);
                  return (
                    <Link
                      key={alert.id}
                      to={relatedCase ? `/app/cases/${relatedCase.case_id}` : "#"}
                      className="block rounded-md border border-slate-elevated p-3 hover:bg-slate-elevated"
                    >
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-[12px] text-bone">
                          {relatedCase?.case_id ?? alert.case_pk}
                        </span>
                        {alert.status === "acknowledged" && <Chip>подтверждена</Chip>}
                        <span className="ml-auto font-mono text-[10px] text-smoke">
                          {relative(alert.created_at)}
                        </span>
                      </div>
                      <p className="mt-1.5 line-clamp-2 text-[11px] text-fog">{alert.message}</p>
                    </Link>
                  );
                })}
                {critical.length === 1 && <Empty>Больше открытых критических нет</Empty>}
              </div>
            </Card>
          </div>
        </div>
      </div>
    </div>
  );
}
