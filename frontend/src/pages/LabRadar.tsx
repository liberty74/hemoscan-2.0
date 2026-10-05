import { useQuery } from "@tanstack/react-query";
import { Page } from "../components/layout/AppShell";
import { IntervalBar } from "../components/precision/IntervalBar";
import { Card, Empty, Label, Loading, Notice, SectionTitle, StatusBadge, Table, Td, Th } from "../components/ui";
import { ChartFrame, DualLine, SERIES } from "../components/ui/Chart";
import { api } from "../lib/api";
import { percent } from "../lib/format";

/**
 * Laboratory quality panel, computed from the cases the laboratory ran.
 *
 * Every figure comes from GET /api/analytics/lab-radar, which derives it from
 * stored rows and sealed bundles. This screen used to render invented numbers
 * from the browser; on a system whose claim is that every model output is
 * traceable, a fabricated quality chart is the worst thing it could show.
 */
const REASON_LABELS: Record<string, string> = {
  cell_overlapped: "клетки наложились",
  poor_crop: "плохой кроп",
  detector_false_object: "детектор принял не клетку",
  model_false_positive: "ложный сигнал модели",
  model_false_negative: "модель пропустила",
  insufficient_material: "мало материала",
  staining_artefact: "артефакт окраски",
  agrees_with_model: "согласен с моделью",
  other: "другое",
};

export function LabRadar() {
  const radar = useQuery({ queryKey: ["radar"], queryFn: () => api.labRadar() });

  if (radar.isLoading || !radar.data) {
    return (
      <Page title="Lab Radar">
        <Loading />
      </Page>
    );
  }

  const data = radar.data;
  const unreadableShare = (row: { unreadable_crops: number; graded_cases: number }) =>
    row.graded_cases ? row.unreadable_crops / row.graded_cases : 0;
  const worst = [...data.by_microscope].sort(
    (a, b) => unreadableShare(b) - unreadableShare(a),
  )[0];

  // Latency only exists once alerts have actually been closed by a review.
  const hasLatency = data.review_latency.length > 0;

  return (
    <Page
      title="Lab Radar"
      subtitle={`Контроль качества лаборатории за ${data.window_days} дней: оборудование, расхождение стеков и время проверки.`}
    >
      {data.total_cases === 0 ? (
        <Empty>
          За выбранный период кейсов нет. Панель заполнится, как только через
          лабораторию пройдут анализы.
        </Empty>
      ) : (
        <>
          <div className="mb-5 grid gap-3 sm:grid-cols-3">
            {[
              ["Кейсов за период", String(data.total_cases)],
              ["С опубликованным бандлом", String(data.graded_cases)],
              ["Микроскопов в работе", String(data.by_microscope.length)],
            ].map(([label, value]) => (
              <Card key={label}>
                <Label>{label}</Label>
                <div className="mt-1 font-mono text-[26px] tabular-nums text-bone">
                  {value}
                </div>
              </Card>
            ))}
          </div>

          {/* ------------------------------------------------------- headline */}
          {worst && worst.unreadable_crops > 0 && (
            <Card className="mb-6">
              <Label>Требует внимания</Label>
              <p className="mt-2 max-w-[80ch] text-[14px] leading-relaxed text-bone">
                На микроскопе <span className="font-mono">{worst.microscope}</span>{" "}
                за {worst.cases} образцов зафиксировано {worst.unreadable_crops}{" "}
                нечитаемых кропов. Возможна проблема фокусировки, окраски или
                подготовки мазка.
              </p>
              <p className="mt-2 text-[12px] text-smoke">
                Это техническая метрика оборудования, а не клинический вывод.
              </p>
            </Card>
          )}

          {/* --------------------------------------------------------- charts */}
          <div className="grid gap-4 lg:grid-cols-2">
            <ChartFrame
              title="Кейсы по дням"
              hint="Сколько кейсов прошло через лабораторию и сколько кропов оказались нечитаемыми."
              legend={[
                { label: "кейсов", color: SERIES[0] },
                { label: "нечитаемых кропов", color: SERIES[1], dashed: true },
              ]}
            >
              <DualLine
                data={data.daily as unknown as Record<string, unknown>[]}
                xKey="day"
                series={[
                  { key: "cases", label: "кейсов" },
                  { key: "unreadable_crops", label: "нечитаемых кропов", dashed: true },
                ]}
              />
            </ChartFrame>

            <ChartFrame
              title="Распределение статусов"
              hint="Red и Yellow — приоритет ручной проверки, а не тяжесть заболевания."
              legend={[
                { label: "Red", color: SERIES[0] },
                { label: "Yellow", color: SERIES[1], dashed: true },
              ]}
            >
              <DualLine
                data={data.daily as unknown as Record<string, unknown>[]}
                xKey="day"
                series={[
                  { key: "red", label: "Red" },
                  { key: "yellow", label: "Yellow", dashed: true },
                ]}
              />
            </ChartFrame>

            <ChartFrame
              title="Время до подтверждения кейса"
              hint="Минуты от поднятой тревоги до закрывающего её врачебного решения."
              legend={[
                { label: "критические", color: SERIES[0] },
                { label: "обычные", color: SERIES[1], dashed: true },
              ]}
            >
              {hasLatency ? (
                <DualLine
                  data={data.review_latency as unknown as Record<string, unknown>[]}
                  xKey="day"
                  series={[
                    { key: "critical_minutes", label: "критические" },
                    { key: "standard_minutes", label: "обычные", dashed: true },
                  ]}
                />
              ) : (
                <Empty>
                  Ни одна тревога ещё не закрыта врачебным решением — измерять
                  нечего.
                </Empty>
              )}
            </ChartFrame>
          </div>

          {/* ------------------------------------------------ drift alarms */}
          <div className="mt-6 rounded-lg border border-slate-elevated bg-graphite-card px-5 py-4">
            <SectionTitle hint="Последние 7 дней против 28 дней до них, по каждому микроскопу и оператору. Тревога — когда доля вышла за верхнюю границу контрольной карты (3 стандартные ошибки) при достаточном числе кейсов.">
              Дрейф качества
            </SectionTitle>
            {(data.drift?.length ?? 0) === 0 ? (
              <p className="text-[12px] text-fog">
                Отклонений нет: ни один прибор и ни один оператор не вышел за свою обычную долю сбоев, расхождений
                стеков и нечитаемых клеток.
              </p>
            ) : (
              <ul className="space-y-2.5">
                {data.drift!.map((alarm) => (
                  <li key={`${alarm.scope_type}-${alarm.scope}-${alarm.metric}`} className="text-[12px]">
                    <div className="text-bone">{alarm.message}</div>
                    <div className="mt-0.5 font-mono text-[11px] tabular-nums text-smoke">
                      {alarm.recent_events}/{alarm.recent_cases} против {alarm.baseline_events}/{alarm.baseline_cases} ·
                      граница {Math.round(alarm.upper_limit * 100)} %
                    </div>
                  </li>
                ))}
              </ul>
            )}
            <p className="mt-3 text-[11px] leading-relaxed text-smoke">
              Это сигнал о процессе в лаборатории — приборе, окраске, съёмке. Статусы кейсов он не меняет и о
              пациентах ничего не говорит.
            </p>
          </div>

          {/* ------------------------------------------ physician agreement */}
          {(data.review_agreement?.length ?? 0) > 0 && (
            <div className="mt-6 rounded-lg border border-slate-elevated bg-graphite-card px-5 pt-4">
              <div className="pb-2">
                <SectionTitle hint="Главная метрика пилота: как часто врач, посмотрев кейс, подтверждает сигнал системы. Решения «мало материала» и «технический сбой» учтены, но в долю не входят.">
                  Согласие врача и системы
                </SectionTitle>
              </div>
              <Table>
                <thead>
                  <tr>
                    <Th>Статус системы</Th>
                    <Th>Проверено</Th>
                    <Th>Подтвердил</Th>
                    <Th>Не подтвердил</Th>
                    <Th>Мало материала · сбой</Th>
                    <Th>Доля подтверждений, 95 % интервал</Th>
                  </tr>
                </thead>
                <tbody>
                  {data.review_agreement!.map((row) => (
                    <tr key={row.status}>
                      <Td>
                        <StatusBadge status={row.status} size="sm" />
                      </Td>
                      <Td className="font-mono text-[12px] tabular-nums text-fog">{row.reviewed}</Td>
                      <Td className="font-mono text-[12px] tabular-nums text-fog">{row.confirmed}</Td>
                      <Td className="font-mono text-[12px] tabular-nums text-fog">{row.not_confirmed}</Td>
                      <Td className="font-mono text-[12px] tabular-nums text-fog">
                        {row.insufficient_material + row.technical_failure}
                      </Td>
                      <Td className="min-w-[240px]">
                        {row.confirm_rate == null || !row.confirm_interval ? (
                          <span className="text-[12px] text-smoke">нет решённых ревью</span>
                        ) : (
                          <div className="flex items-center gap-3">
                            <div className="w-[120px]">
                              <IntervalBar share={row.confirm_rate} interval={row.confirm_interval} height={8} />
                            </div>
                            <span className="font-mono text-[12px] tabular-nums text-bone">
                              {percent(row.confirm_rate * 100)}
                            </span>
                            <span className="font-mono text-[11px] tabular-nums text-smoke">
                              {Math.round(row.confirm_interval[0] * 100)}–{Math.round(row.confirm_interval[1] * 100)} %
                            </span>
                          </div>
                        )}
                      </Td>
                    </tr>
                  ))}
                </tbody>
              </Table>
              {(data.rejection_reasons?.length ?? 0) > 0 && (
                <div className="border-t border-slate-elevated py-4">
                  <Label>Почему врач не подтвердил сигнал</Label>
                  <ul className="mt-3 space-y-2">
                    {(() => {
                      const max = Math.max(...data.rejection_reasons!.map((r) => r.count));
                      return data.rejection_reasons!.map((r) => (
                        <li key={r.reason} className="flex items-center gap-3 text-[12px]">
                          <span className="w-[210px] shrink-0 text-fog">{REASON_LABELS[r.reason] ?? r.reason}</span>
                          <span className="h-[6px] rounded-full bg-pewter" style={{ width: `${(r.count / max) * 220}px` }} />
                          <span className="font-mono tabular-nums text-smoke">{r.count}</span>
                        </li>
                      ));
                    })()}
                  </ul>
                </div>
              )}
              <p className="pb-4 text-[11px] leading-relaxed text-smoke">
                Для Green «подтвердил» означает, что врач нашёл то, что система не отметила, — это пропуск, и он
                попадает в очередь Active Learning. Статус кейса ревью не меняет: берётся цвет, который врач видел в
                момент проверки.
              </p>
            </div>
          )}

          {/* ---------------------------------------------------- microscopes */}
          <div className="mt-6 rounded-lg border border-slate-elevated bg-graphite-card px-5 pt-4">
            <div className="pb-2">
              <SectionTitle hint="Метрики по оборудованию за отчётный период.">
                Показатели по микроскопам
              </SectionTitle>
            </div>
            <Table>
              <thead>
                <tr>
                  <Th>Микроскоп</Th>
                  <Th>Кейсов</Th>
                  <Th>Нечитаемых кропов</Th>
                  <Th>Расхождение стеков</Th>
                  <Th>Доля Red</Th>
                  <Th>Оценка</Th>
                </tr>
              </thead>
              <tbody>
                {data.by_microscope.map((row) => {
                  const poor = unreadableShare(row) > 0.1 || row.discordance_pct > 25;
                  return (
                    <tr key={row.microscope}>
                      <Td className="font-mono text-[12px] text-bone">{row.microscope}</Td>
                      <Td className="font-mono text-[12px] tabular-nums text-fog">{row.cases}</Td>
                      <Td className="font-mono text-[12px] tabular-nums text-fog">
                        {row.unreadable_crops}
                      </Td>
                      <Td className="font-mono text-[12px] tabular-nums text-fog">
                        {percent(row.discordance_pct)}
                      </Td>
                      <Td className="font-mono text-[12px] tabular-nums text-fog">
                        {percent(row.red_pct)}
                      </Td>
                      <Td>
                        {/* Neutral wording and neutral colour: this is equipment
                            maintenance, not a consensus status. */}
                        <span className={poor ? "text-[12px] text-bone" : "text-[12px] text-smoke"}>
                          {poor ? "требует обслуживания" : "в пределах нормы"}
                        </span>
                      </Td>
                    </tr>
                  );
                })}
              </tbody>
            </Table>
            <p className="py-4 text-[11px] text-smoke">
              Оценка оборудования намеренно не использует цвета консенсуса: они
              зарезервированы за клиническим статусом кейса. Качество кропов
              считается только по кейсам с опубликованным Case Bundle.
            </p>
          </div>

          <div className="mt-5">
            <Notice>
              Все значения вычислены по кейсам этой лаборатории. Пустой график
              означает, что таких событий ещё не было, — оценочных величин здесь
              не показывается.
            </Notice>
          </div>
        </>
      )}
    </Page>
  );
}
