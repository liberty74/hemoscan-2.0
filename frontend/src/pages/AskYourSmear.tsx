import { useMutation, useQuery } from "@tanstack/react-query";
import { CornerDownLeft, ShieldAlert } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Page } from "../components/layout/AppShell";
import {
  Card,
  Chip,
  Empty,
  Label,
  Loading,
  Notice,
  SectionTitle,
  StatusBadge,
  inputClass,
} from "../components/ui";
import { api, ApiError } from "../lib/api";
import type { AskAnswerOut, CaseSummary } from "../lib/types";
import { useSession } from "../store/session";

/**
 * Ask Your Smear — a question answered from the Case Bundle's fact table.
 *
 * This screen used to be a deliberate placeholder: the safety policy it
 * described — a projection instead of the whole bundle, no identifiers to an
 * external provider, a validator, an evidence id on every claim — did not
 * exist, so answering anything would have been the exact failure the
 * intended-use document is written against. Stage 6 built that policy, so the
 * screen now answers.
 *
 * Every answer is re-grounded from scratch and passes the same deterministic
 * checks as a council opinion. A rejected answer is not shown with a warning
 * attached — it is not shown, because putting the claim on screen anyway is
 * what the check exists to prevent.
 */

const SUGGESTIONS = [
  "Почему кейс получил этот статус?",
  "Что не позволяет сделать уверенный вывод?",
  "Какие клетки исключены blast-gate и как это влияет на формулу?",
  "Где разошлись два стека и что это значит?",
  "Достаточно ли материала для лейкоцитарной формулы?",
];

interface Turn {
  question: string;
  answer: AskAnswerOut | null;
  error?: string;
}

export function AskYourSmear() {
  const { can } = useSession();
  const [params, setParams] = useSearchParams();
  const [draft, setDraft] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const endRef = useRef<HTMLDivElement>(null);

  const cases = useQuery({ queryKey: ["cases"], queryFn: () => api.listCases() });
  // Only cases that reached a consensus have a sealed bundle to ask about.
  const answerable = (cases.data?.items ?? []).filter(
    (c) => c.consensus_status !== null && c.lifecycle_status !== "failed",
  );
  const caseId = params.get("case") ?? answerable[0]?.case_id ?? "";

  const bundle = useQuery({
    queryKey: ["bundle", caseId],
    queryFn: () => api.getBundle(caseId),
    enabled: Boolean(caseId),
  });

  const ask = useMutation({
    mutationFn: (question: string) =>
      api.askYourSmear(
        caseId,
        question,
        turns
          .filter((t) => t.answer && !t.answer.blocked)
          .map((t) => ({ question: t.question, answer: t.answer!.answer })),
      ),
    onSuccess: (answer) =>
      setTurns((prev) =>
        prev.map((t, i) => (i === prev.length - 1 ? { ...t, answer } : t)),
      ),
    onError: (error) =>
      setTurns((prev) =>
        prev.map((t, i) =>
          i === prev.length - 1
            ? {
                ...t,
                error:
                  error instanceof ApiError
                    ? error.message
                    : "Не удалось получить ответ.",
              }
            : t,
        ),
      ),
  });

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns, ask.isPending]);

  const submit = (question: string) => {
    const text = question.trim();
    if (!text || ask.isPending || !caseId) return;
    setTurns((prev) => [...prev, { question: text, answer: null }]);
    setDraft("");
    ask.mutate(text);
  };

  const selected = answerable.find((c) => c.case_id === caseId);

  if (cases.isLoading) {
    return (
      <Page title="Ask Your Smear">
        <Loading />
      </Page>
    );
  }

  if (answerable.length === 0) {
    return (
      <Page title="Ask Your Smear" subtitle="Доказательный разбор одного Case Bundle.">
        <Empty>
          Нет кейсов с опубликованным Case Bundle. Спрашивать пока не о чем —
          загрузите мазок и дождитесь окончания анализа.
        </Empty>
      </Page>
    );
  }

  return (
    <Page
      title="Ask Your Smear"
      subtitle="Вопрос по одному Case Bundle. Ответ — только по фактам из него."
      actions={
        <select
          value={caseId}
          onChange={(e) => {
            setParams({ case: e.target.value });
            // A different case is a different evidence base; carrying the
            // thread over would let an answer about one smear frame a question
            // about another.
            setTurns([]);
          }}
          className="rounded-md border border-slate-elevated bg-graphite-card px-3 py-2 font-mono text-[12px] text-bone"
        >
          {answerable.map((c: CaseSummary) => (
            <option key={c.case_id} value={c.case_id}>
              {c.case_id} · {c.patient_pseudonym}
            </option>
          ))}
        </select>
      }
    >
      <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
        {/* ------------------------------------------------------ the thread */}
        <div className="flex min-h-[60vh] flex-col">
          <div className="flex-1 space-y-4">
            {turns.length === 0 && (
              <Card>
                <SectionTitle hint="Ответ собирается только из таблицы фактов этого бандла.">
                  С чего начать
                </SectionTitle>
                <div className="flex flex-wrap gap-2">
                  {SUGGESTIONS.map((s) => (
                    <button
                      key={s}
                      onClick={() => submit(s)}
                      disabled={!can("council:run")}
                      className="rounded-md border border-slate-elevated px-3 py-2 text-left text-[12px] text-fog transition-colors hover:text-bone disabled:opacity-40"
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </Card>
            )}

            {turns.map((turn, index) => (
              <div key={`${turn.question}-${index}`} className="space-y-3">
                <div className="flex justify-end">
                  <div className="max-w-[80%] rounded-lg border border-iron-peak bg-slate-elevated px-4 py-2.5 text-[13px] text-bone">
                    {turn.question}
                  </div>
                </div>

                {turn.error && <Notice tone="limitation">{turn.error}</Notice>}
                {turn.answer && <AnswerCard answer={turn.answer} />}
              </div>
            ))}

            {ask.isPending && <Loading label="Читаю Case Bundle" />}
            <div ref={endRef} />
          </div>

          {/* ------------------------------------------------------- composer */}
          <div className="sticky bottom-0 mt-6 bg-carbon-canvas pt-3">
            {can("council:run") ? (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  submit(draft);
                }}
                className="flex gap-2"
              >
                <input
                  className={inputClass}
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  placeholder="Спросите о доказательствах по этому кейсу…"
                  disabled={ask.isPending}
                />
                <button
                  type="submit"
                  disabled={ask.isPending || !draft.trim()}
                  className="shrink-0 rounded-md border border-bone/70 px-4 text-[13px] text-bone hover:bg-slate-elevated disabled:opacity-40"
                >
                  <CornerDownLeft size={14} strokeWidth={1.5} />
                </button>
              </form>
            ) : (
              <Notice tone="limitation">
                Задавать вопросы могут врач-гематолог и заведующий лабораторией:
                запрос обращается к внешней модели и расходует средства.
              </Notice>
            )}
          </div>
        </div>

        {/* --------------------------------------------------------- context */}
        <div className="space-y-4">
          {selected && (
            <Card>
              <SectionTitle>Кейс</SectionTitle>
              <StatusBadge status={selected.consensus_status} size="sm" />
              <dl className="mt-3 space-y-2 text-[12px]">
                {[
                  ["Пациент", selected.patient_pseudonym],
                  ["Образец", selected.sample_id],
                  ["Микроскоп", selected.microscope_id],
                ].map(([label, value]) => (
                  <div key={label} className="flex justify-between gap-3">
                    <dt className="text-fog">{label}</dt>
                    <dd className="font-mono text-bone">{value}</dd>
                  </div>
                ))}
              </dl>
              <Link
                to={`/app/cases/${selected.case_id}`}
                className="mt-3 inline-block text-[12px] text-voltage-blue hover:underline"
              >
                Открыть кейс →
              </Link>
            </Card>
          )}

          <Card>
            <SectionTitle>Правила ответа</SectionTitle>
            <ul className="space-y-2 text-[12px] leading-relaxed text-fog">
              <li>— Только факты из этого Case Bundle, с идентификатором у каждого.</li>
              <li>— Числа проверяются кодом; выдуманное не показывается.</li>
              <li>— Диагноз и назначения запрещены и блокируются.</li>
              <li>— «Этого нет в бандле» — нормальный ответ, а не сбой.</li>
            </ul>
            {bundle.data && (
              <p className="mt-3 border-t border-slate-elevated pt-3 font-mono text-[10px] text-smoke">
                bundle {bundle.data.integrity.bundle_content_sha256.slice(0, 16)}…
              </p>
            )}
          </Card>
        </div>
      </div>
    </Page>
  );
}

function AnswerCard({ answer }: { answer: AskAnswerOut }) {
  if (answer.blocked) {
    return (
      <div
        className="rounded-lg border bg-graphite-card p-4"
        style={{ borderColor: "var(--color-consensus-red)" }}
      >
        <div className="flex items-center gap-2.5">
          <ShieldAlert
            size={14}
            strokeWidth={1.5}
            style={{ color: "var(--color-consensus-red)" }}
          />
          <span className="label-caps">Ответ отклонён проверкой</span>
        </div>
        <p className="mt-2 text-[13px] leading-relaxed text-bone">
          Ответ не прошёл автоматическую проверку и поэтому не показан. Показать
          его с оговоркой значило бы всё равно поставить непроверенное
          утверждение перед читателем.
        </p>
        <ul className="mt-3 space-y-1.5">
          {answer.findings.map((f, i) => (
            <li key={`${f.code}-${i}`} className="text-[12px] leading-relaxed text-fog">
              <code className="text-[11px] text-smoke">{f.code}</code> — {f.message}
            </li>
          ))}
        </ul>
      </div>
    );
  }

  return (
    <Card>
      {!answer.answerable && (
        <div className="mb-2.5">
          <Chip>данных в бандле нет</Chip>
        </div>
      )}
      <p className="whitespace-pre-wrap text-[13px] leading-relaxed text-bone">
        {answer.answer}
      </p>

      {/*
        The facts behind the answer, with the value and the bundle path filled
        in server-side. Showing the path is what turns a cited id from a
        decoration into something a doctor can actually go and check.
      */}
      {answer.evidence.length > 0 && (
        <div className="mt-3 border-t border-slate-elevated pt-3">
          <Label>Доказательства</Label>
          <ul className="mt-1.5 space-y-1.5">
            {answer.evidence.map((item) => (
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

      {answer.limitations.length > 0 && (
        <div className="mt-3 border-t border-slate-elevated pt-3">
          <Label>Ограничения</Label>
          <ul className="mt-1.5 space-y-1">
            {answer.limitations.map((l) => (
              <li key={l} className="text-[12px] leading-relaxed text-smoke">
                — {l}
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-elevated pt-3">
        {/* Ids with no evidence row of their own — nothing is silently dropped. */}
        {answer.cited_facts
          .filter((f) => !answer.evidence.some((e) => e.fact_id === f))
          .map((f) => (
            <code key={f} className="rounded bg-obsidian px-1.5 py-0.5 text-[10px] text-fog">
              {f}
            </code>
          ))}
        <span className="ml-auto font-mono text-[10px] text-smoke">
          {answer.model} · {answer.usage.input_tokens}+{answer.usage.output_tokens}
        </span>
      </div>
    </Card>
  );
}
