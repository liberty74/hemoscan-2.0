import { useQuery } from "@tanstack/react-query";
import { ArrowUpRight, Clock, Gauge, ScanEye, Waves } from "lucide-react";
import { Link } from "react-router-dom";
import { Page } from "../components/layout/AppShell";
import { Card, Chip, Empty, Loading, Notice, SectionTitle, StatusBadge } from "../components/ui";
import { api } from "../lib/api";
import { statusOf } from "../lib/consensus";
import { percent, relative } from "../lib/format";
import { useSession } from "../store/session";
import type { ConsensusStatus, OpsMetricsOut } from "../lib/types";

const ORDER: ConsensusStatus[] = ["Red", "Yellow", "Green", "NoResult"];

export function Dashboard() {
  const { can } = useSession();
  const cases = useQuery({ queryKey: ["cases"], queryFn: () => api.listCases() });
  // An ML engineer reaches this screen through `case:read` but holds neither
  // alert nor task rights, so these two would 403 on every visit.
  const alerts = useQuery({
    queryKey: ["alerts"],
    queryFn: () => api.listAlerts(),
    enabled: can("alert:read"),
  });
  const tasks = useQuery({
    queryKey: ["tasks"],
    queryFn: () => api.listTasks(),
    enabled: can("task:read"),
  });
  const health = useQuery({ queryKey: ["health"], queryFn: () => api.health() });
  const ops = useQuery({
    queryKey: ["ops"],
    queryFn: () => api.opsMetrics(),
    enabled: can("system_metrics:read"),
    refetchInterval: 60_000,
  });
  const radar = useQuery({
    queryKey: ["radar"],
    queryFn: () => api.labRadar(),
    enabled: can("lab_radar:read"),
  });

  if (cases.isLoading) {
    return (
      <Page title="Обзор смены">
        <Loading />
      </Page>
    );
  }

  const items = cases.data?.items ?? [];
  const counts = ORDER.map((status) => ({
    status,
    count: items.filter((c) => c.consensus_status === status).length,
  }));
  const awaiting = items.filter(
    (c) => c.lifecycle_status === "ready_for_review" || c.lifecycle_status === "under_review",
  );
  const analyzing = items.filter((c) => c.lifecycle_status === "analyzing");
  // The case a reviewer most needs to see first; the precision shortcut opens it.
  const focusCase =
    items.find((c) => c.consensus_status === "Red")?.case_id ?? items[0]?.case_id ?? null;
  const criticalAlerts = (alerts.data?.items ?? []).filter(
    (a) => a.severity === "critical" && a.status !== "resolved",
  );

  return (
    <Page
      title="Обзор смены"
      subtitle="Очередь кейсов, критические сигналы и состояние инференс-конвейера."
      actions={
        <Link
          to="/app/new"
          className="rounded-md border border-bone/70 px-4 py-2 text-[13px] font-medium text-bone hover:bg-slate-elevated"
        >
          Новый анализ
        </Link>
      }
    >
      {/* --------------------------------------------------- status tiles */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {counts.map(({ status, count }) => {
          const s = statusOf(status);
          return (
            <Card key={status} className="relative overflow-hidden">
              <div
                className="absolute inset-y-0 left-0 w-[3px]"
                style={{ backgroundColor: s.fg }}
              />
              <div className="pl-2">
                <StatusBadge status={status} size="sm" />
                <div className="mt-3 font-mono text-[38px] leading-none tabular-nums text-bone">
                  {count}
                </div>
                <p className="mt-2 max-w-[34ch] text-[11px] leading-snug text-smoke">
                  {status === "Green" ? "Ручная интерпретация всё равно обязательна" : s.action}
                </p>
              </div>
            </Card>
          );
        })}
      </div>

      <div className="mt-3">
        <Notice>
          Статус — приоритет рабочего процесса, выведенный из модельных сигналов
          детерминированным Consensus Engine. Это не диагноз и не шкала тяжести
          заболевания.
        </Notice>
      </div>

      {/* ------------------------------------------------ 2.0 tool strip */}
      <div className="mt-6 grid gap-3 md:grid-cols-3">
        {[
          {
            to: "/app/live",
            icon: Waves,
            title: "LIVE · кровоток",
            text: "Скорость крови в капилляре по видео, с живым кимографом",
          },
          {
            to: "/app/new",
            icon: ScanEye,
            title: "Проверить снимок до анализа",
            text: "Quality Gate отсекает размытый, засвеченный или пустой кадр",
          },
          {
            to: focusCase ? `/app/cases/${focusCase}?tab=precision` : "/app/cases",
            icon: Gauge,
            title: "Точность кейса",
            text: "95 % интервалы и сколько клеток не хватает для вывода",
          },
        ].map((tool) => (
          <Link
            key={tool.title}
            to={tool.to}
            className="group flex items-start gap-3.5 rounded-lg border border-slate-elevated bg-graphite-card p-4 transition-colors hover:border-pewter"
          >
            <tool.icon size={18} strokeWidth={1.5} className="mt-0.5 shrink-0 text-fog group-hover:text-bone" />
            <span className="min-w-0">
              <span className="flex items-center gap-2 text-[13px] text-bone">
                {tool.title}
                <span className="rounded border border-iron-peak px-1.5 font-mono text-[9px] uppercase tracking-[0.08em] text-smoke">
                  2.0
                </span>
              </span>
              <span className="mt-1 block text-[12px] leading-snug text-smoke">{tool.text}</span>
            </span>
          </Link>
        ))}
      </div>

      {/* ----------------------------------------------- critical + queue */}
      <div className="mt-8 grid gap-6 lg:grid-cols-[1.35fr_1fr]">
        <div>
          <SectionTitle
            hint="Открытые критические сигналы. Закрываются только поданным ревью."
            right={
              criticalAlerts.length > 0 ? (
                <Link to="/app/panic" className="text-[13px] text-voltage-blue hover:underline">
                  Panic Room →
                </Link>
              ) : undefined
            }
          >
            Критические тревоги
          </SectionTitle>

          {criticalAlerts.length === 0 ? (
            <Empty>Открытых критических тревог нет</Empty>
          ) : (
            <div className="space-y-2">
              {criticalAlerts.map((alert) => {
                const relatedCase = items.find((c) => c.id === alert.case_pk);
                return (
                  <Link
                    key={alert.id}
                    to={relatedCase ? `/app/cases/${relatedCase.case_id}` : "/app/panic"}
                    className="block rounded-lg border bg-graphite-card p-4 transition-colors hover:bg-slate-elevated"
                    style={{ borderColor: "var(--color-consensus-red)" }}
                  >
                    <div className="flex items-start justify-between gap-4">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2.5">
                          <StatusBadge status={alert.consensus_status} size="sm" />
                          <span className="font-mono text-[12px] text-fog">
                            {relatedCase?.case_id ?? alert.case_pk}
                          </span>
                          {alert.status === "acknowledged" && <Chip>подтверждена</Chip>}
                        </div>
                        <p className="mt-2 text-[13px] leading-relaxed text-bone">
                          {alert.message}
                        </p>
                      </div>
                      <span className="shrink-0 font-mono text-[11px] text-smoke">
                        {relative(alert.created_at)}
                      </span>
                    </div>
                  </Link>
                );
              })}
            </div>
          )}

          <div className="mt-8">
            <SectionTitle hint="Кейсы, ожидающие решения врача.">
              Очередь ручной проверки
            </SectionTitle>
            {awaiting.length === 0 ? (
              <Empty>Очередь пуста</Empty>
            ) : (
              <div className="divide-y divide-slate-elevated overflow-hidden rounded-lg border border-slate-elevated">
                {awaiting.map((c) => (
                  <Link
                    key={c.id}
                    to={`/app/cases/${c.case_id}`}
                    className="flex items-center gap-4 bg-graphite-card px-4 py-3 transition-colors hover:bg-slate-elevated"
                  >
                    <StatusBadge status={c.consensus_status} size="sm" />
                    <span className="font-mono text-[12px] text-bone">{c.case_id}</span>
                    <span className="font-mono text-[11px] text-smoke">{c.patient_pseudonym}</span>
                    <span className="ml-auto font-mono text-[11px] text-smoke">
                      {relative(c.created_at)}
                    </span>
                    <ArrowUpRight size={14} className="text-fog" strokeWidth={1.5} />
                  </Link>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* --------------------------------------------------- side rail */}
        <div className="space-y-6">
          <Card>
            <SectionTitle>Конвейер</SectionTitle>
            <dl className="space-y-3 text-[13px]">
              {[
                ["В обработке", analyzing.length],
                ["Глубина очереди", health.data?.queue_depth ?? "—"],
                ["Открытых задач", tasks.data?.total ?? 0],
                ["Всего кейсов", cases.data?.total ?? 0],
              ].map(([label, value]) => (
                <div key={String(label)} className="flex justify-between border-b border-slate-elevated pb-2.5 last:border-0">
                  <dt className="text-fog">{label}</dt>
                  <dd className="font-mono tabular-nums text-bone">{value}</dd>
                </div>
              ))}
            </dl>

            <div className="mt-4 space-y-1.5">
              {[
                ["PostgreSQL", health.data?.database],
                ["Redis", health.data?.redis],
                ["HemoVault (S3)", health.data?.object_storage],
              ].map(([label, ok]) => (
                <div key={String(label)} className="flex items-center gap-2 text-[11px]">
                  <span
                    className="h-1.5 w-1.5 rounded-full"
                    style={{ backgroundColor: ok ? "var(--color-fog)" : "var(--color-smoke)" }}
                  />
                  <span className="text-fog">{label}</span>
                  <span className="ml-auto font-mono text-smoke">
                    {ok ? "доступен" : "нет связи"}
                  </span>
                </div>
              ))}
            </div>
          </Card>

          {can("system_metrics:read") && ops.data && <SystemCard ops={ops.data} />}

          {/* Real aggregates, or nothing. These four figures were hardcoded
              constants that looked like measurements of this laboratory. */}
          {can("lab_radar:read") && (
            <Card>
              <SectionTitle>Качество за {radar.data?.window_days ?? 14} дней</SectionTitle>
              {radar.data && radar.data.total_cases > 0 ? (
                <>
                  <dl className="space-y-3 text-[13px]">
                    {[
                      ["Кейсов", String(radar.data.total_cases)],
                      ["С опубликованным бандлом", String(radar.data.graded_cases)],
                      [
                        "Нечитаемых кропов",
                        String(radar.data.by_microscope.reduce((n, m) => n + m.unreadable_crops, 0)),
                      ],
                      [
                        "Расхождение стеков",
                        radar.data.by_microscope.length
                          ? percent(
                              radar.data.by_microscope.reduce(
                                (n, m) => n + m.discordance_pct * m.cases,
                                0,
                              ) / Math.max(radar.data.total_cases, 1),
                            )
                          : "—",
                      ],
                    ].map(([label, value]) => (
                      <div key={label} className="flex justify-between border-b border-slate-elevated pb-2.5 last:border-0">
                        <dt className="text-fog">{label}</dt>
                        <dd className="font-mono tabular-nums text-bone">{value}</dd>
                      </div>
                    ))}
                  </dl>
                  <Link
                    to="/app/radar"
                    className="mt-4 inline-block text-[12px] text-voltage-blue hover:underline"
                  >
                    Открыть Lab Radar →
                  </Link>
                </>
              ) : (
                <Empty>За период кейсов не было</Empty>
              )}
            </Card>
          )}

          <Card>
            <SectionTitle>Последние решения</SectionTitle>
            <div className="space-y-3">
              {items
                .filter((c) => c.lifecycle_status === "closed")
                .slice(0, 4)
                .map((c) => (
                  <div key={c.id} className="flex items-center gap-2.5 text-[12px]">
                    <Clock size={12} className="text-smoke" strokeWidth={1.5} />
                    <Link
                      to={`/app/cases/${c.case_id}`}
                      className="font-mono text-fog hover:text-bone"
                    >
                      {c.case_id}
                    </Link>
                    <span className="ml-auto font-mono text-smoke">
                      {relative(c.updated_at)}
                    </span>
                  </div>
                ))}
            </div>
          </Card>
        </div>
      </div>
    </Page>
  );
}

function seconds(value: number | null): string {
  if (value === null) return "—";
  return value < 120 ? `${Math.round(value)} сек` : `${Math.round(value / 60)} мин`;
}

/**
 * Operations panel (plan §14.3): queue, run time, failures and disk, from the
 * server's rows. A stuck run, a failure or low disk is shown in plain words —
 * on a clinical system a silent backlog is a patient waiting.
 */
function SystemCard({ ops }: { ops: OpsMetricsOut }) {
  const problems = ops.stuck_running + ops.queued_over_30_min;
  return (
    <Card>
      <SectionTitle hint={`За ${ops.window_hours} ч`}>Система</SectionTitle>
      <dl className="space-y-3 text-[13px]">
        {[
          ["Готово анализов", ops.completed_in_window],
          ["С ошибкой", ops.failure_rate === null ? ops.failed_in_window : `${ops.failed_in_window} (${percent(ops.failure_rate * 100)})`],
          ["Время анализа, медиана", seconds(ops.run_time.median_seconds)],
          ["Время анализа, 95 %", seconds(ops.run_time.p95_seconds)],
          ["Ожидание в очереди", seconds(ops.queue_wait.median_seconds)],
          ["Свободно на диске", `${ops.disk.free_gb} / ${ops.disk.total_gb} ГБ`],
        ].map(([label, value]) => (
          <div key={String(label)} className="flex justify-between border-b border-slate-elevated pb-2.5 last:border-0">
            <dt className="text-fog">{label}</dt>
            <dd className="font-mono tabular-nums text-bone">{value}</dd>
          </div>
        ))}
      </dl>
      {(problems > 0 || ops.disk.low || !ops.queue_ok) && (
        <div className="mt-4 space-y-1 text-[12px] text-consensus-red">
          {!ops.queue_ok && <p>Нет связи с очередью анализов.</p>}
          {ops.stuck_running > 0 && <p>Анализов дольше 30 минут: {ops.stuck_running}</p>}
          {ops.queued_over_30_min > 0 && <p>Ждут в очереди дольше 30 минут: {ops.queued_over_30_min}</p>}
          {ops.disk.low && <p>На диске меньше 10 % свободного места.</p>}
        </div>
      )}
      {ops.recent_failures.length > 0 && (
        <div className="mt-4 space-y-2">
          <span className="label-caps">Последние ошибки</span>
          {ops.recent_failures.slice(0, 3).map((f) => (
            <div key={f.analysis_id} className="text-[11px]">
              <Link to={`/app/cases/${f.case_id}`} className="font-mono text-bone hover:underline">
                {f.case_id}
              </Link>
              <span className="ml-2 text-smoke">попыток: {f.attempts}</span>
              <code className="mt-0.5 block truncate text-smoke" title={f.error}>{f.error}</code>
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}
