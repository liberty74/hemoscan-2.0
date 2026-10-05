import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw, ShieldCheck, Sparkles } from "lucide-react";
import { Button, Card, Chip, Empty, Label, Loading, Notice, SectionTitle } from "../components/ui";
import { api, ApiError } from "../lib/api";
import { absolute } from "../lib/format";
import type { CouncilRunOut } from "../lib/types";
import { useSession } from "../store/session";

/**
 * How an agent's own reading is worded.
 *
 * Deliberately not Green/Yellow/Red and deliberately not colour-coded: those
 * belong to the Consensus Engine, and an agent's view of its own link must
 * never be mistakable for a second verdict on the case. `unknown` says the
 * model gave no judgement — not that it found nothing.
 */
const SEVERITY_LABEL: Record<string, string> = {
  info: "по своему участку: информативно",
  attention: "по своему участку: требует внимания",
  critical: "по своему участку: критично",
  unknown: "оценка не дана",
};

const CONFIDENCE_LABEL: Record<string, string> = {
  limited: "опора ограничена",
  moderate: "опора умеренная",
  high: "опора высокая",
};

/**
 * The virtual council's output for one case.
 *
 * The safety verdict is shown above the reports, not below them. A blocked run
 * has no report at all — its opinions are kept so a reviewer can see what was
 * rejected and why, which is the only reason to keep them.
 */
/**
 * Compact council summary for the case Overview.
 *
 * A doctor opening a Red case should not have to know a tab exists to learn
 * that the council already looked at it. This shows the short report and the
 * verdict; the tab holds the rest.
 */
export function CouncilSummary({ caseId }: { caseId: string }) {
  const { can } = useSession();
  const runs = useQuery({
    queryKey: ["council", caseId],
    queryFn: () => api.listCouncil(caseId),
    enabled: can("council:read"),
  });

  if (!can("council:read")) return null;

  const latest = runs.data?.[0];
  if (!latest) return null;

  const result = latest.result;
  const blocked = result.status === "blocked";
  // Same rule as the full panel: a run that never completed cannot be
  // summarised as having passed anything.
  const failed = result.status === "failed";

  return (
    <Card
      className="mb-5"
      // Only a blocked run borrows the consensus red — the one hue reserved
      // for "a human must look at this".
    >
      <div className="flex flex-wrap items-start justify-between gap-5">
        <div className="max-w-[68ch]">
          <div className="flex items-center gap-2.5">
            <Sparkles size={14} strokeWidth={1.5} className="text-fog" />
            <span className="label-caps">Виртуальный консилиум</span>
            <Chip>
              {failed ? "не выполнен" : blocked ? "заблокирован" : "проверка пройдена"}
            </Chip>
            {latest.stale && <Chip>устарел</Chip>}
          </div>
          <p className="mt-2.5 text-[13px] leading-relaxed text-bone">
            {failed
              ? result.error ||
                "Прогон не удалось выполнить. Подробности во вкладке «Консилиум»."
              : blocked
                ? "Мнения не прошли проверку — отчёт не сформирован. Подробности во вкладке «Консилиум»."
                : result.report?.short_report}
          </p>
        </div>
        <div className="text-right">
          <span className="label-caps">Оценка</span>
          <div className="mt-0.5 font-mono text-[13px] text-bone">
            {result.usage.estimated_usd === null
              ? "—"
              : `≈ $${result.usage.estimated_usd.toFixed(3)}`}
          </div>
        </div>
      </div>
    </Card>
  );
}

export function CouncilPanel({ caseId }: { caseId: string }) {
  const { can } = useSession();
  const queryClient = useQueryClient();

  const runs = useQuery({
    queryKey: ["council", caseId],
    queryFn: () => api.listCouncil(caseId),
    enabled: can("council:read"),
  });

  const start = useMutation({
    mutationFn: (force: boolean) => api.runCouncil(caseId, force),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["council", caseId] }),
  });

  if (!can("council:read")) {
    return (
      <Empty>
        Мнения консилиума доступны клиническим ролям — врачу, заведующему,
        аудитору и лаборанту по своим кейсам.
      </Empty>
    );
  }

  if (runs.isLoading) return <Loading label="Загрузка мнений консилиума" />;

  const latest = runs.data?.[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="max-w-[70ch]">
          <SectionTitle hint="Агенты читают запечатанный Case Bundle и объясняют его. Модельные факты они не меняют.">
            Виртуальный консилиум
          </SectionTitle>
          <p className="text-[12px] leading-relaxed text-smoke">
            Каждое число в тексте проверено по таблице фактов из бандла.
            Мнение, не прошедшее проверку, не превращается в отчёт.
          </p>
        </div>
        {can("council:run") && (
          <Button
            variant="ghost"
            disabled={start.isPending}
            onClick={() => start.mutate(Boolean(latest))}
          >
            {latest ? <RefreshCw size={13} strokeWidth={1.5} /> : <Sparkles size={13} strokeWidth={1.5} />}
            {start.isPending
              ? "Консилиум работает…"
              : latest
                ? "Запустить заново"
                : "Собрать консилиум"}
          </Button>
        )}
      </div>

      {start.isError && (
        <Notice tone="limitation">
          {start.error instanceof ApiError ? start.error.message : "Не удалось запустить консилиум."}
        </Notice>
      )}

      {!latest ? (
        <Empty>
          {can("council:run")
            ? "Консилиум по этому кейсу ещё не собирался."
            : "Консилиум по этому кейсу ещё не собирался. Запустить его может врач или заведующий."}
        </Empty>
      ) : (
        <CouncilRun run={latest} />
      )}
    </div>
  );
}

function CouncilRun({ run }: { run: CouncilRunOut }) {
  const result = run.result;
  // A failed run never reached the safety pass, so its verdict is empty. It is
  // still stored and still listed — the run was attempted, and hiding that
  // would leave a reader wondering why nothing happened.
  const failed = result.status === "failed";
  const findings = result.safety.findings ?? [];
  const rejected = result.safety.rejected ?? [];
  const blocking = findings.filter((f) => f.severity === "blocking");

  return (
    <div className="space-y-6">
      {run.stale && (
        <Notice tone="limitation">
          Кейс переанализирован после этого прогона: мнения описывают предыдущую
          ревизию Case Bundle, а не то, что показано на других вкладках.
        </Notice>
      )}

      {/* -------------------------------------------------- safety verdict */}
      {/* A blocked run is outlined in the consensus red, the one hue this
          interface reserves for "a human must look at this". */}
      <div
        className="rounded-lg border bg-graphite-card p-5"
        style={{
          borderColor:
            result.status === "blocked"
              ? "var(--color-consensus-red)"
              : "var(--color-slate-elevated)",
        }}
      >
        <div className="flex flex-wrap items-start justify-between gap-6">
          <div className="max-w-[64ch]">
            <div className="flex items-center gap-2.5">
              <ShieldCheck size={15} strokeWidth={1.5} className="text-fog" />
              <span className="label-caps">Safety Agent</span>
              {/* A failed run must not be labelled "проверка пройдена": the
                  check never ran, and saying it passed would be the one lie
                  this panel cannot afford. */}
              <Chip>
                {failed
                  ? "не выполнен"
                  : result.status === "blocked"
                    ? "заблокировано"
                    : "проверка пройдена"}
              </Chip>
            </div>
            <p className="mt-3 text-[13px] leading-relaxed text-bone">
              {failed
                ? result.error ||
                  "Прогон не удалось выполнить, проверка безопасности не запускалась."
                : result.status === "blocked"
                  ? "Отчёт не сформирован — ниже видно, что именно было отклонено."
                  : result.safety.reviewer_note || "Возражений нет."}
            </p>
            {/* Partial rejection is the common case with a weaker model, and
                it is not the same as a failed run — saying so keeps a reader
                from discarding a report that is sound. */}
            {/* A missing reviewer is not a failure, but it is not nothing
                either: the run rests on the deterministic checks alone, and a
                reader deciding how much to trust it needs to know. */}
            {result.safety.reviewer_available === false && (
              <p className="mt-2 text-[12px] leading-relaxed text-fog">
                Смысловая рецензия не выполнена — модель-рецензент не вернула
                разбираемый ответ. Автоматические проверки чисел, ссылок и
                формулировок пройдены.
              </p>
            )}
            {rejected.length > 0 && result.status !== "blocked" && (
              <p className="mt-2 text-[12px] leading-relaxed text-smoke">
                Отклонено мнений: {rejected.length}. Остальные прошли проверку,
                и отчёт собран только из них.
              </p>
            )}
          </div>
          <dl className="grid gap-2.5 text-[12px]">
            {[
              ["Модель", result.model],
              ["Токенов", `${result.usage.input_tokens} + ${result.usage.output_tokens}`],
              [
                "Оценка стоимости",
                // Explicitly an estimate from list prices — the invoice is the
                // provider's, and showing this as a fact would be wrong.
                result.usage.estimated_usd === null
                  ? "—"
                  : `≈ $${result.usage.estimated_usd.toFixed(3)}`,
              ],
              ["Длительность", `${result.duration_seconds} с`],
              ["Собран", absolute(run.created_at)],
            ].map(([label, value]) => (
              <div key={label}>
                <dt className="label-caps">{label}</dt>
                <dd className="mt-0.5 font-mono text-bone">{value}</dd>
              </div>
            ))}
          </dl>
        </div>

        {findings.length > 0 && (
          <div className="mt-5 space-y-2">
            {findings.map((finding, index) => (
              <div
                key={`${finding.code}-${index}`}
                className="rounded-md border bg-obsidian p-3"
                style={
                  finding.severity === "blocking"
                    ? { borderColor: "var(--color-consensus-red)" }
                    : { borderColor: "var(--color-slate-elevated)" }
                }
              >
                <div className="flex items-center gap-2.5">
                  <code className="text-[11px] text-fog">{finding.code}</code>
                  <Chip>{finding.agent}</Chip>
                </div>
                <p className="mt-1.5 text-[12px] leading-relaxed text-bone">{finding.message}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* --------------------------------------------------------- reports */}
      {result.report && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card>
            <SectionTitle hint="Что делать с этим мазком дальше.">Кратко · для лаборанта</SectionTitle>
            <p className="text-[13px] leading-relaxed text-bone">{result.report.short_report}</p>
            {result.report.recommended_next_steps.length > 0 && (
              <div className="mt-4">
                <Label>Следующие шаги</Label>
                <ul className="mt-2 space-y-1.5">
                  {result.report.recommended_next_steps.map((step) => (
                    <li key={step} className="text-[12px] leading-relaxed text-fog">
                      — {step}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </Card>

          <Card>
            <SectionTitle hint="Разбор по звеньям с ограничениями.">Подробно · для врача</SectionTitle>
            <p className="whitespace-pre-wrap text-[13px] leading-relaxed text-bone">
              {result.report.detailed_report}
            </p>
            {result.report.key_findings.length > 0 && (
              <div className="mt-4">
                <Label>Ключевые наблюдения</Label>
                <ul className="mt-2 space-y-1.5">
                  {result.report.key_findings.map((item) => (
                    <li key={item} className="text-[12px] leading-relaxed text-fog">
                      — {item}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {result.report.limitations.length > 0 && (
              <div className="mt-4">
                <Notice tone="limitation">
                  <ul className="space-y-1">
                    {result.report.limitations.map((item) => (
                      <li key={item}>— {item}</li>
                    ))}
                  </ul>
                </Notice>
              </div>
            )}
          </Card>
        </div>
      )}

      {/* -------------------------------------------------------- opinions */}
      <div>
        <SectionTitle hint="Каждый агент видит только свой срез таблицы фактов.">
          Мнения агентов
        </SectionTitle>
        <div className="space-y-3">
          {result.opinions.map((opinion) => (
            <Card key={opinion.agent}>
              <div className="flex flex-wrap items-center gap-2.5">
                <span className="text-[13px] text-bone">{opinion.title}</span>
                {/*
                  Severity is the agent's read of its own link, not the case
                  status — so it is rendered in words and never in the consensus
                  hue. A platelet agent may say «информативно» on a Red case.
                */}
                {/* Absent on runs recorded before Stage 7 — those opinions
                    genuinely carry no judgement, and inventing one would
                    misrepresent an audit record. */}
                <Chip tone="outline">
                  {SEVERITY_LABEL[opinion.severity ?? "unknown"] ?? "оценка не дана"}
                </Chip>
                <Chip tone="outline">
                  {CONFIDENCE_LABEL[opinion.confidence ?? "limited"] ?? "опора ограничена"}
                </Chip>
                {opinion.rejected && <Chip>отклонено · в отчёт не вошло</Chip>}
                {opinion.model && (
                  <span className="ml-auto font-mono text-[10px] text-smoke">
                    {opinion.model}
                  </span>
                )}
              </div>
              {opinion.rejected && (
                <p className="mt-2 text-[11px] leading-relaxed text-smoke">
                  {blocking
                    .filter((f) => f.agent === opinion.agent)
                    .map((f) => f.message)
                    .join(" ")}
                </p>
              )}
              <p className="mt-2.5 text-[13px] leading-relaxed text-bone">{opinion.summary}</p>

              {opinion.findings.length > 0 && (
                <ul className="mt-3 space-y-1.5">
                  {opinion.findings.map((item) => (
                    <li key={item} className="text-[12px] leading-relaxed text-fog">
                      — {item}
                    </li>
                  ))}
                </ul>
              )}

              {/*
                The Evidence Chain, one row per fact. The value and the bundle
                path come from the fact sheet server-side, so what is shown here
                is what the Twin Brain measured — the model only chose the id.
              */}
              {(opinion.evidence?.length ?? 0) > 0 && (
                <div className="mt-3 border-t border-slate-elevated pt-3">
                  <Label>Доказательства</Label>
                  <ul className="mt-1.5 space-y-1.5">
                    {opinion.evidence!.map((item) => (
                      <li key={item.fact_id} className="text-[12px] leading-relaxed">
                        <span className="text-fog">{item.label}: </span>
                        <span className="text-bone">{item.value}</span>
                        {item.note && <span className="text-smoke"> — {item.note}</span>}
                        <div className="font-mono text-[10px] text-smoke">
                          {item.fact_id} · {item.source}
                        </div>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {opinion.limitations.length > 0 && (
                <div className="mt-3 border-t border-slate-elevated pt-3">
                  <Label>Ограничения</Label>
                  <ul className="mt-1.5 space-y-1">
                    {opinion.limitations.map((item) => (
                      <li key={item} className="text-[12px] leading-relaxed text-smoke">
                        — {item}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {(opinion.recommended_human_review?.length ?? 0) > 0 && (
                <div className="mt-3 border-t border-slate-elevated pt-3">
                  <Label>Проверить человеку</Label>
                  <ul className="mt-1.5 space-y-1">
                    {opinion.recommended_human_review!.map((item, index) => (
                      // Indexed: a weak model can repeat a step verbatim, and
                      // duplicate React keys drop the repeat from the list.
                      <li
                        key={`${index}-${item}`}
                        className="text-[12px] leading-relaxed text-fog"
                      >
                        — {item}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </Card>
          ))}
        </div>
      </div>

      {/* ------------------------------------------------- spend by model */}
      {result.usage.by_model.length > 1 && (
        <Card>
          <SectionTitle hint="Дешёвая модель допустима там, где текст проверяется кодом; Safety и Report — нет.">
            Расход по моделям
          </SectionTitle>
          <dl className="space-y-2 text-[12px]">
            {result.usage.by_model.map((entry) => (
              <div
                key={entry.model}
                className="flex justify-between gap-4 border-b border-slate-elevated pb-2 last:border-0"
              >
                <dt className="font-mono text-fog">
                  {entry.model}
                  <span className="ml-2 text-smoke">{entry.provider}</span>
                </dt>
                <dd className="text-right font-mono tabular-nums text-bone">
                  {entry.input_tokens} + {entry.output_tokens}
                </dd>
              </div>
            ))}
          </dl>
        </Card>
      )}

      {/* ------------------------------------------------------------ plan */}
      <Card>
        <SectionTitle hint="План строится по бандлу детерминированно, без участия модели.">
          План консилиума
        </SectionTitle>
        <dl className="grid gap-2 text-[12px] sm:grid-cols-2">
          {Object.entries(result.plan.rationale).map(([key, why]) => (
            <div key={key} className="flex justify-between gap-4 border-b border-slate-elevated pb-2">
              <dt className="text-fog">{key}</dt>
              <dd className="text-right text-smoke">{why}</dd>
            </div>
          ))}
        </dl>
        <p className="mt-4 text-[11px] leading-relaxed text-smoke">
          Бандл: <span className="font-mono">{result.bundle_sha256.slice(0, 16)}…</span> — мнения
          привязаны к этой ревизии доказательств.
        </p>
      </Card>

      <Notice>{result.research_only_notice}</Notice>
    </div>
  );
}
