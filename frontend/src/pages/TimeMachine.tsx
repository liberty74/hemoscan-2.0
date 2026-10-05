import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Page } from "../components/layout/AppShell";
import { Card, Empty, Label, Loading, Notice, SectionTitle, StatusBadge, Table, Td, Th } from "../components/ui";
import { ChartFrame, DualLine, SERIES } from "../components/ui/Chart";
import { api } from "../lib/api";
import type { TimelinePoint } from "../lib/types";

/**
 * Patient history, assembled from that patient's own cases.
 *
 * Two measures never share one chart with two y-scales. Hb and MCV move on
 * comparable scales and sit together; the model signal is a separate plot
 * rather than a second axis.
 *
 * CBC values are optional context the laboratory may not have entered, so a
 * gap in a line means "not recorded" — it is never filled in with an estimate.
 */
export function TimeMachine() {
  const [pseudonym, setPseudonym] = useState<string | undefined>(undefined);
  const timeline = useQuery({
    queryKey: ["timeline", pseudonym ?? "default"],
    queryFn: () => api.patientTimeline(pseudonym),
  });

  if (timeline.isLoading) {
    return (
      <Page title="Time Machine">
        <Loading />
      </Page>
    );
  }

  const data = timeline.data;
  const points = data?.points ?? [];
  const available = data?.available ?? [];
  const chartData = points.map((p) => ({ ...p, date: shortDate(p.date) }));

  // Trends need two points that both carry the measure; one reading is not a
  // direction, and asserting one would be an interpretation the data cannot
  // support.
  const trend = (key: "hb" | "mcv" | "oval_pct", unit: string) => {
    const withValue = points.filter((p) => p[key] !== null);
    if (withValue.length < 2) return null;
    const first = withValue[0][key]!;
    const last = withValue[withValue.length - 1][key]!;
    return `${first} → ${last} ${unit}`;
  };

  if (available.length === 0) {
    return (
      <Page title="Time Machine" subtitle="История исследований по пациенту.">
        <Empty>
          В организации ещё нет пациентов с завершёнными кейсами. История
          появится после первого анализа.
        </Empty>
      </Page>
    );
  }

  return (
    <Page
      title="Time Machine"
      subtitle={`Пациент ${data?.pseudonym ?? "—"} · исследований: ${points.length}`}
      actions={
        available.length > 1 ? (
          <select
            value={data?.pseudonym ?? ""}
            onChange={(e) => setPseudonym(e.target.value)}
            className="rounded-md border border-slate-elevated bg-graphite-card px-3 py-2 font-mono text-[12px] text-bone"
          >
            {available.map((option) => (
              <option key={option} value={option}>
                {option}
              </option>
            ))}
          </select>
        ) : undefined
      }
    >
      {points.length < 2 && (
        <div className="mb-5">
          <Notice tone="limitation">
            У этого пациента {points.length === 1 ? "одно исследование" : "нет исследований"}.
            Динамику можно оценивать минимум по двум точкам — графики ниже
            показывают только то, что уже измерено.
          </Notice>
        </div>
      )}

      {/* ------------------------------------------------------- timeline */}
      <Card className="mb-6">
        <SectionTitle hint="Статус каждого исследования и его дата.">
          Хронология
        </SectionTitle>
        <div className="relative">
          <div className="absolute left-0 right-0 top-[13px] h-px bg-slate-elevated" />
          <div className="relative flex justify-between">
            {points.map((point, index) => {
              // An imported result has no case to open and no smear behind it.
              // It is drawn hollow and left unlinked so it cannot be read as
              // something HemoScan examined.
              const imported = point.kind === "prior_study";
              return (
                <div
                  key={point.case_id ?? `${point.date}-${index}`}
                  className="flex flex-col items-center gap-2.5"
                  style={{ width: `${100 / Math.max(points.length, 1)}%` }}
                >
                  <span
                    className="h-[9px] w-[9px] rounded-full ring-4"
                    style={{
                      backgroundColor: imported
                        ? "transparent"
                        : `var(--color-consensus-${(point.status ?? "noresult").toLowerCase()})`,
                      boxShadow: imported
                        ? "inset 0 0 0 1.5px var(--color-smoke)"
                        : undefined,
                      // The ring is the surface colour, giving each marker a 2px
                      // gap from the rail rather than sitting on top of it.
                      ["--tw-ring-color" as string]: "var(--color-graphite-card)",
                    }}
                  />
                  {imported ? (
                    <span className="text-[10px] text-smoke" title={point.source ?? undefined}>
                      импорт
                    </span>
                  ) : (
                    <StatusBadge status={point.status} size="sm" />
                  )}
                  {imported ? (
                    <span className="font-mono text-[10px] text-smoke">
                      {shortDate(point.date)}
                    </span>
                  ) : (
                    <Link
                      to={`/app/cases/${point.case_id}`}
                      className="font-mono text-[10px] text-smoke hover:text-fog"
                    >
                      {shortDate(point.date)}
                    </Link>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </Card>

      {/* ---------------------------------------------------------- charts */}
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartFrame
          title="Гемоглобин и MCV"
          hint="Обе величины на сопоставимых шкалах, поэтому делят одну ось. Второй оси не бывает."
          legend={[
            { label: "Hb, г/л", color: SERIES[0] },
            { label: "MCV, фл", color: SERIES[1], dashed: true },
          ]}
        >
          {hasAny(points, "hb", "mcv") ? (
            <DualLine
              data={chartData as unknown as Record<string, unknown>[]}
              xKey="date"
              series={[
                { key: "hb", label: "Hb, г/л" },
                { key: "mcv", label: "MCV, фл", dashed: true },
              ]}
            />
          ) : (
            <Empty>ОАК для этих кейсов не вносился</Empty>
          )}
        </ChartFrame>

        <ChartFrame
          title="Доля oval-кандидатов"
          hint="Отдельный график, а не вторая ось: шкала процента несопоставима с г/л."
          legend={[{ label: "oval, %", color: SERIES[0] }]}
        >
          {hasAny(points, "oval_pct") ? (
            <DualLine
              data={chartData as unknown as Record<string, unknown>[]}
              xKey="date"
              series={[{ key: "oval_pct", label: "oval, %" }]}
              unit="%"
            />
          ) : (
            <Empty>Нет опубликованных бандлов с разбором эритроцитов</Empty>
          )}
        </ChartFrame>

        <ChartFrame
          title="Лейкоциты и тромбоциты"
          legend={[
            { label: "WBC, 10⁹/л", color: SERIES[0] },
            { label: "PLT, 10⁹/л", color: SERIES[1], dashed: true },
          ]}
        >
          {hasAny(points, "wbc", "plt") ? (
            <DualLine
              data={chartData as unknown as Record<string, unknown>[]}
              xKey="date"
              series={[
                { key: "wbc", label: "WBC, 10⁹/л" },
                { key: "plt", label: "PLT, 10⁹/л", dashed: true },
              ]}
            />
          ) : (
            <Empty>ОАК для этих кейсов не вносился</Empty>
          )}
        </ChartFrame>

        <ChartFrame
          title="ALL-like сигнал"
          hint="Число WBC-кропов, где хотя бы один стек превысил порог."
          legend={[{ label: "клеток", color: SERIES[0] }]}
        >
          {hasAny(points, "all_like") ? (
            <DualLine
              data={chartData as unknown as Record<string, unknown>[]}
              xKey="date"
              series={[{ key: "all_like", label: "клеток" }]}
            />
          ) : (
            <Empty>Нет опубликованных бандлов</Empty>
          )}
        </ChartFrame>
      </div>

      {/* ----------------------------------------------------- table view */}
      <div className="mt-6 rounded-lg border border-slate-elevated bg-graphite-card px-5 pt-4">
        <Table>
          <thead>
            <tr>
              <Th>Дата</Th>
              <Th>Кейс</Th>
              <Th>Статус</Th>
              <Th>Hb</Th>
              <Th>MCV</Th>
              <Th>WBC</Th>
              <Th>PLT</Th>
              <Th>Oval, %</Th>
              <Th>ALL-like</Th>
            </tr>
          </thead>
          <tbody>
            {points.map((p, index) => (
              <tr key={p.case_id ?? `${p.date}-${index}`}>
                <Td className="font-mono text-[12px] text-bone">{shortDate(p.date)}</Td>
                <Td>
                  {p.case_id ? (
                    <Link
                      to={`/app/cases/${p.case_id}`}
                      className="font-mono text-[12px] text-voltage-blue hover:underline"
                    >
                      {p.case_id}
                    </Link>
                  ) : (
                    // No case, so nothing to link to: these numbers came from
                    // the laboratory, not from a smear this system read.
                    <span className="text-[12px] text-smoke">
                      импорт{p.source ? ` · ${p.source}` : ""}
                    </span>
                  )}
                </Td>
                <Td><StatusBadge status={p.status} size="sm" /></Td>
                {(["hb", "mcv", "wbc", "plt", "oval_pct", "all_like"] as const).map((key) => (
                  <Td key={key} className="font-mono text-[12px] tabular-nums text-fog">
                    {p[key] ?? "—"}
                  </Td>
                ))}
              </tr>
            ))}
          </tbody>
        </Table>
        <p className="py-4 text-[11px] text-smoke">
          Табличное представление тех же данных — для читателей, которым график
          недоступен. Прочерк означает, что величина не измерялась.
        </p>
      </div>

      {/* --------------------------------------------------- interpretation */}
      {points.length >= 2 && (
        <Card className="mt-6">
          <SectionTitle>Что можно сказать</SectionTitle>
          <div className="grid gap-6 sm:grid-cols-3">
            {[
              ["Hb", trend("hb", "г/л")],
              ["MCV", trend("mcv", "фл")],
              ["Oval-кандидаты", trend("oval_pct", "%")],
            ].map(([label, value]) => (
              <div key={label as string}>
                <Label>{label as string}</Label>
                <div className="mt-1 font-mono text-[17px] text-bone">
                  {value ?? "недостаточно измерений"}
                </div>
              </div>
            ))}
          </div>
          <p className="mt-5 max-w-[76ch] text-[12px] leading-relaxed text-smoke">
            Показана динамика измеренных величин, а не диагноз. Повторяемость
            паттерна не заменяет клиническую интерпретацию и не устанавливает
            причину.
          </p>
        </Card>
      )}
    </Page>
  );
}

/** True when at least one point carries any of these measures. */
function hasAny(points: TimelinePoint[], ...keys: (keyof TimelinePoint)[]) {
  return points.some((p) => keys.some((key) => p[key] !== null && p[key] !== undefined));
}

function shortDate(iso: string) {
  const date = new Date(iso);
  return Number.isNaN(date.getTime())
    ? iso
    : date.toLocaleDateString("ru-RU", { day: "2-digit", month: "2-digit" });
}
