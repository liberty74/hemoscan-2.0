import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Page } from "../components/layout/AppShell";
import { Chip, Empty, Loading, StatusBadge, Table, Td, Th } from "../components/ui";
import { api } from "../lib/api";
import { relative } from "../lib/format";
import type { CaseLifecycle, ConsensusStatus } from "../lib/types";

const STATUS_FILTERS: (ConsensusStatus | "all")[] = ["all", "Red", "Yellow", "Green", "NoResult"];

const LIFECYCLE_LABEL: Record<CaseLifecycle, string> = {
  created: "создан",
  analyzing: "анализ",
  ready_for_review: "ждёт проверки",
  under_review: "на проверке",
  closed: "закрыт",
  failed: "сбой",
};

export function Cases() {
  const [status, setStatus] = useState<ConsensusStatus | "all">("all");
  const { data, isLoading } = useQuery({
    queryKey: ["cases", status],
    queryFn: () => api.listCases(status === "all" ? {} : { consensus_status: status }),
  });

  return (
    <Page
      title="Кейсы"
      subtitle="Все кейсы организации. Лаборант видит только собственные загрузки."
    >
      {/* Filters live in one row above the data, per the interaction spec. */}
      <div className="mb-5 flex flex-wrap items-center gap-1.5">
        {STATUS_FILTERS.map((option) => (
          <button
            key={option}
            onClick={() => setStatus(option)}
            className={`rounded-md border px-3 py-1.5 text-[12px] transition-colors ${
              status === option
                ? "border-bone/70 bg-slate-elevated text-bone"
                : "border-slate-elevated text-fog hover:text-bone"
            }`}
          >
            {option === "all" ? "Все" : option}
          </button>
        ))}
        <span className="ml-auto font-mono text-[11px] text-smoke">
          {data?.total ?? 0} кейсов
        </span>
      </div>

      {isLoading ? (
        <Loading />
      ) : !data?.items.length ? (
        <Empty>Кейсов с таким статусом нет</Empty>
      ) : (
        <div className="rounded-lg border border-slate-elevated bg-graphite-card px-5 pt-4">
          <Table>
            <thead>
              <tr>
                <Th>Статус</Th>
                <Th>Case ID</Th>
                <Th>Образец</Th>
                <Th>Пациент</Th>
                <Th>Микроскоп</Th>
                <Th>Этап</Th>
                <Th>Проверка</Th>
                <Th className="text-right">Создан</Th>
              </tr>
            </thead>
            <tbody>
              {data.items.map((c) => (
                <tr key={c.id} className="group transition-colors hover:bg-slate-elevated">
                  <Td>
                    <StatusBadge status={c.consensus_status} size="sm" />
                  </Td>
                  <Td>
                    <Link
                      to={`/app/cases/${c.case_id}`}
                      className="font-mono text-[12px] text-bone group-hover:text-voltage-blue"
                    >
                      {c.case_id}
                    </Link>
                  </Td>
                  <Td className="font-mono text-[12px] text-fog">{c.sample_id}</Td>
                  <Td className="font-mono text-[12px] text-fog">{c.patient_pseudonym}</Td>
                  <Td className="font-mono text-[12px] text-smoke">{c.microscope_id}</Td>
                  <Td>
                    <Chip>{LIFECYCLE_LABEL[c.lifecycle_status]}</Chip>
                  </Td>
                  <Td className="text-[12px] text-fog">
                    {c.manual_review_required ? "требуется" : "плановая"}
                  </Td>
                  <Td className="text-right font-mono text-[11px] text-smoke">
                    {relative(c.created_at)}
                  </Td>
                </tr>
              ))}
            </tbody>
          </Table>
          <div className="py-4 text-[11px] text-smoke">
            Green означает лишь, что настроенные модельные правила не сработали
            при полном согласованном запуске. Ручная интерпретация обязательна
            для любого статуса.
          </div>
        </div>
      )}
    </Page>
  );
}
