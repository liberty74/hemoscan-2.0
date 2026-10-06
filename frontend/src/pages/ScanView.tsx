import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import { Page } from "../components/layout/AppShell";
import { IntervalBar, formatInterval, formatShare } from "../components/precision/IntervalBar";
import { Card, Chip, Empty, Loading, Notice, SectionTitle, StatusBadge, Table, Td, Th } from "../components/ui";
import { api } from "../lib/api";
import { absolute } from "../lib/format";

const LIFECYCLE: Record<string, string> = {
  created: "создан",
  analyzing: "анализ выполняется",
  ready_for_review: "ждёт проверки",
  under_review: "на проверке",
  closed: "закрыт",
  failed: "анализ не завершён",
};

/**
 * One slide scanned as many fields (plan §2, §6). Each field is an ordinary
 * case with its own evidence; this page shows the status the server derives
 * from all of them and the white-cell formula pooled across them.
 */
export function ScanView() {
  const { scanId = "" } = useParams();
  const scan = useQuery({
    queryKey: ["scan", scanId],
    queryFn: () => api.getScan(scanId),
    // fields are still being analysed: keep the derived status current
    refetchInterval: (q) => (q.state.data && q.state.data.status_final ? false : 5000),
  });

  if (scan.isLoading) {
    return (
      <Page title="Скан">
        <Loading />
      </Page>
    );
  }
  if (!scan.data) {
    return (
      <Page title="Скан">
        <Empty>Скан не найден</Empty>
      </Page>
    );
  }
  const s = scan.data;
  const formula = s.pooled_wbc_formula;

  return (
    <Page
      title={s.scan_id}
      subtitle={`Образец ${s.sample_id} · пациент ${s.patient_pseudonym} · микроскоп ${s.microscope_id} · ${absolute(s.created_at)}`}
    >
      <div className="grid gap-6 lg:grid-cols-[1fr_380px]">
        <div className="space-y-6">
          <Card>
            <SectionTitle hint={s.rules}>Статус скана</SectionTitle>
            <div className="flex flex-wrap items-center gap-3">
              <StatusBadge status={s.status ?? s.provisional_status} size="lg" />
              {!s.status_final && <Chip>предварительно</Chip>}
              <span className="text-[12px] text-fog">
                полей {s.fields.length}
                {s.closed_at ? ` · скан закрыт ${absolute(s.closed_at)}` : " · скан ещё принимает поля"}
              </span>
            </div>
            <ul className="mt-3 space-y-1 text-[12px] text-fog">
              {s.reasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
          </Card>

          <div className="rounded-lg border border-slate-elevated bg-graphite-card px-5 pt-4">
            <SectionTitle hint="Каждое поле — отдельный кейс со своим Case Bundle, тревогами и решением врача.">
              Поля
            </SectionTitle>
            <Table>
              <thead>
                <tr>
                  <Th>Поле</Th>
                  <Th>Кейс</Th>
                  <Th>Статус</Th>
                  <Th>Этап кейса</Th>
                  <Th>Клетки в поле</Th>
                  <Th>Столик XYZ, шаги</Th>
                </tr>
              </thead>
              <tbody>
                {s.fields.map((f) => (
                  <tr key={f.field_index}>
                    <Td className="font-mono text-[12px] text-bone">{f.field_index}</Td>
                    <Td>
                      <Link to={`/app/cases/${f.case_id}`} className="font-mono text-[12px] text-voltage-blue hover:underline">
                        {f.case_id}
                      </Link>
                    </Td>
                    <Td>
                      {f.consensus_status ? <StatusBadge status={f.consensus_status} size="sm" /> : <span className="text-[12px] text-smoke">—</span>}
                    </Td>
                    <Td className="text-[12px] text-fog">{LIFECYCLE[f.lifecycle_status] ?? f.lifecycle_status}</Td>
                    <Td className="font-mono text-[12px] text-fog">
                      {f.cell_counts ? `RBC ${f.cell_counts.RBC ?? 0} · WBC ${f.cell_counts.WBC ?? 0} · PLT ${f.cell_counts.Platelets ?? 0}` : "—"}
                    </Td>
                    <Td className="font-mono text-[12px] text-fog">{f.stage_xyz_steps ? f.stage_xyz_steps.join(" / ") : "—"}</Td>
                  </tr>
                ))}
              </tbody>
            </Table>
            {s.fields.length === 0 && <div className="pb-4"><Empty>Полей пока нет</Empty></div>}
          </div>
        </div>

        <div className="space-y-6">
          <Card>
            <SectionTitle hint="Сумма строгих консенсусных формул всех проанализированных полей, 95 % интервалы Уилсона.">
              Лейкоцитарная формула по всему скану
            </SectionTitle>
            {formula.denominator === 0 ? (
              <Empty>Ни одного лейкоцита с общим подтипом пока нет</Empty>
            ) : (
              <>
                <div className="space-y-3">
                  {formula.classes.map((row) => (
                    <div key={row.class}>
                      <div className="flex items-baseline justify-between text-[12px]">
                        <span className="text-bone">{row.class}</span>
                        <span className="font-mono tabular-nums text-fog">
                          {row.count} · {formatShare(row.share)} · {formatInterval(row.interval)}
                        </span>
                      </div>
                      <IntervalBar share={row.share} interval={row.interval} height={8} />
                    </div>
                  ))}
                </div>
                <dl className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-elevated pt-3 text-[12px]">
                  <div>
                    <dt className="text-smoke">Знаменатель</dt>
                    <dd className="font-mono text-bone">{formula.denominator}</dd>
                  </div>
                  <div>
                    <dt className="text-smoke">Полей в расчёте</dt>
                    <dd className="font-mono text-bone">{formula.fields_pooled}</dd>
                  </div>
                  <div>
                    <dt className="text-smoke">Клеток для ±5 %</dt>
                    <dd className="font-mono text-bone">{formula.cells_needed_for_target}</dd>
                  </div>
                  <div>
                    <dt className="text-smoke">Ещё полей до цели</dt>
                    <dd className="font-mono text-bone">{formula.additional_fields_for_target ?? "—"}</dd>
                  </div>
                </dl>
              </>
            )}
            <p className="mt-3 text-[11px] leading-relaxed text-smoke">
              Интервалы описывают только выборочную погрешность. Клетки ALL-подобных сигналов в формулу не входят:
              {` ${formula.excluded_all_like_count}`}.
            </p>
          </Card>
          <Notice tone="limitation">{s.research_only_notice}</Notice>
        </div>
      </div>
    </Page>
  );
}
