import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Check, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Page } from "../components/layout/AppShell";
import { Button, Card, Empty, Label, Loading, Notice, SectionTitle, Table, Td, Th } from "../components/ui";
import academy from "../lib/academy.json";
import { api } from "../lib/api";
import { relative } from "../lib/format";
import { ROLE_LABEL } from "../lib/mock";
import type { AcademyAnswer, AcademyCellScore, AcademyConfusion, AcademyQuestion, UserRole } from "../lib/types";
import { useSession } from "../store/session";

const CELLS = academy.cells as Record<string, { name: string; features: string[] }>;
const LEVELS = academy.levels as Record<string, { title: string; hint: string; cells: string[] }>;
const SUBTYPES = academy.subtypes as Record<string, string>;
const SOURCES = academy.sources as Record<string, string>;
const TIPS = academy.tips as Record<string, string>;
const KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"];
const LEVEL_KEY = "hemoscan.academy.level";

const nameOf = (cell: string) => CELLS[cell]?.name ?? cell;
const share = (correct: number, attempts: number) =>
  attempts ? `${Math.round((100 * correct) / attempts)} %` : "—";

function savedLevel(): number {
  try {
    const n = Number(localStorage.getItem(LEVEL_KEY));
    return LEVELS[String(n)] ? n : 1;
  } catch {
    return 1;
  }
}

/**
 * Academy (plan §13): name the cell in the centre of the picture.
 *
 * Real cells with the source datasets' expert labels (PBC, KU-Optofil). The
 * server keeps the label until the answer, then explains the cell and, after a
 * mistake, how to tell the two apart. Questions lean towards the cells this
 * person gets wrong. Keys 1–0 answer, Enter moves on.
 */
export function Academy() {
  const { can } = useSession();
  const queryClient = useQueryClient();
  const [level, setLevel] = useState(savedLevel);
  const [question, setQuestion] = useState<AcademyQuestion | null>(null);
  const [image, setImage] = useState<string | null>(null);
  const [result, setResult] = useState<AcademyAnswer | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [run, setRun] = useState({ asked: 0, right: 0 });
  const imageRef = useRef<string | null>(null);

  const levels = useQuery({ queryKey: ["academy", "levels"], queryFn: () => api.academyLevels() });
  const stats = useQuery({ queryKey: ["academy", "stats"], queryFn: () => api.academyStats() });
  const team = useQuery({
    queryKey: ["academy", "team"],
    queryFn: () => api.academyTeam(),
    enabled: can("academy:team_read"),
  });

  const next = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const q = await api.academyQuestion(level);
      const url = await api.academyImage(q.item_id);
      if (imageRef.current?.startsWith("blob:")) URL.revokeObjectURL(imageRef.current);
      imageRef.current = url;
      setImage(url);
      setQuestion(q);
      setResult(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "не удалось загрузить клетку");
    } finally {
      setBusy(false);
    }
  }, [level]);

  useEffect(() => {
    void next();
  }, [next]);

  useEffect(
    () => () => {
      if (imageRef.current?.startsWith("blob:")) URL.revokeObjectURL(imageRef.current);
    },
    [],
  );

  const choose = useCallback(
    async (cell: string) => {
      if (!question || result || busy) return;
      setBusy(true);
      try {
        const r = await api.academyAnswer({ item_id: question.item_id, level: question.level, answer: cell });
        setResult(r);
        setRun((s) => ({ asked: s.asked + 1, right: s.right + (r.correct ? 1 : 0) }));
        void queryClient.invalidateQueries({ queryKey: ["academy", "stats"] });
        void queryClient.invalidateQueries({ queryKey: ["academy", "team"] });
      } catch (e) {
        setError(e instanceof Error ? e.message : "ответ не сохранён");
      } finally {
        setBusy(false);
      }
    },
    [question, result, busy, queryClient],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (result && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault();
        void next();
        return;
      }
      const i = KEYS.indexOf(e.key);
      if (!result && question && i >= 0 && i < question.cells.length) void choose(question.cells[i]);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [question, result, choose, next]);

  function pickLevel(n: number) {
    try {
      localStorage.setItem(LEVEL_KEY, String(n));
    } catch {
      /* remembered for this visit only */
    }
    setLevel(n);
  }

  const counts = new Map(levels.data?.levels.map((l) => [l.level, l.items]) ?? []);
  const tip = result && !result.correct ? TIPS[`${result.cell}|${result.answer}`] : undefined;

  return (
    <Page
      title="Академия"
      subtitle="Определите клетку в центре кадра. Настоящие клетки крови из открытых наборов с разметкой экспертов; после ответа — признаки клетки и как её не спутать."
    >
      <div className="mb-6 grid grid-cols-3 gap-2 sm:gap-3">
        {Object.entries(LEVELS).map(([n, l]) => (
          <button
            key={n}
            type="button"
            onClick={() => pickLevel(Number(n))}
            className={clsx(
              "rounded-lg border px-3 py-2.5 text-left transition-colors sm:px-4 sm:py-3",
              Number(n) === level
                ? "border-bone bg-slate-elevated"
                : "border-slate-elevated bg-graphite-card hover:border-pewter",
            )}
          >
            <div className="label-caps">Уровень {n}</div>
            <div className="mt-1 text-[13px] leading-snug text-bone sm:text-[15px]">{l.title}</div>
            <div className="mt-0.5 hidden text-[12px] text-fog sm:block">{l.hint}</div>
            {counts.get(Number(n)) != null && (
              <div className="mt-1 hidden font-mono text-[11px] text-smoke sm:block">
                {`${l.cells.length} классов · ${counts.get(Number(n))} клеток`}
              </div>
            )}
          </button>
        ))}
      </div>

      <div className="grid gap-6 2xl:grid-cols-[1fr_340px]">
        <Card>
          {error && (
            <div className="mb-4">
              <Notice tone="limitation">{error}</Notice>
            </div>
          )}
          {!question || !image ? (
            busy ? <Loading label="Загрузка клетки" /> : <Empty>Клетка не загружена</Empty>
          ) : (
            <div className="grid gap-6 md:grid-cols-[minmax(0,300px)_1fr]">
              <div>
                <img
                  src={image}
                  alt="Клетка для определения"
                  className="aspect-square w-full rounded-md border border-slate-elevated object-cover"
                />
                <div className="mt-2 font-mono text-[11px] text-smoke">
                  {`Эта сессия: ${run.right} / ${run.asked} верно`}
                </div>
              </div>

              <div>
                <Label>Что это за клетка?</Label>
                <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {question.cells.map((cell, i) => {
                    const isAnswer = result?.cell === cell;
                    const isWrongPick = result && !result.correct && result.answer === cell;
                    return (
                      <button
                        key={cell}
                        type="button"
                        disabled={!!result || busy}
                        onClick={() => void choose(cell)}
                        className={clsx(
                          "flex items-center gap-2.5 rounded-md border px-3 py-2 text-left text-[13px] transition-colors",
                          !result && "border-slate-elevated text-bone hover:border-bone hover:bg-slate-elevated",
                          isAnswer && "border-bone bg-bone text-carbon-canvas",
                          isWrongPick && "border-dashed border-pewter text-fog line-through",
                          result && !isAnswer && !isWrongPick && "border-slate-elevated text-smoke",
                        )}
                      >
                        <span className="w-3 font-mono text-[11px] opacity-60">{KEYS[i]}</span>
                        {nameOf(cell)}
                      </button>
                    );
                  })}
                </div>

                {result && (
                  <div className="mt-5 space-y-4 border-t border-slate-elevated pt-4">
                    <div className="flex items-center gap-2 text-[16px] text-bone">
                      {result.correct ? <Check size={18} strokeWidth={2} /> : <X size={18} strokeWidth={2} />}
                      {result.correct ? "Верно" : "Неверно"}
                    </div>
                    <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-[13px]">
                      <dt className="text-fog">Правильный ответ</dt>
                      <dd className="text-bone">{nameOf(result.cell)}</dd>
                      {!result.correct && (
                        <>
                          <dt className="text-fog">Ваш ответ</dt>
                          <dd className="text-fog">{nameOf(result.answer)}</dd>
                        </>
                      )}
                      {result.subtype && (
                        <>
                          <dt className="text-fog">Подтип по разметке</dt>
                          <dd className="text-bone">{SUBTYPES[result.subtype] ?? result.subtype}</dd>
                        </>
                      )}
                    </dl>
                    <div>
                      <Label>Признаки</Label>
                      <ul className="mt-2 list-disc space-y-1 pl-5 text-[13px] leading-relaxed text-fog">
                        {CELLS[result.cell]?.features.map((f) => <li key={f}>{f}</li>)}
                      </ul>
                    </div>
                    {!result.correct && tip && (
                      <div>
                        <Label>Как отличить</Label>
                        <p className="mt-2 text-[13px] leading-relaxed text-bone">{tip}</p>
                      </div>
                    )}
                    {!result.correct && !tip && (
                      <div>
                        <Label>Для сравнения — ваш ответ</Label>
                        <ul className="mt-2 list-disc space-y-1 pl-5 text-[13px] leading-relaxed text-fog">
                          {CELLS[result.answer]?.features.map((f) => <li key={f}>{f}</li>)}
                        </ul>
                      </div>
                    )}
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <span className="text-[11px] text-smoke">
                        {`Источник клетки: ${SOURCES[result.source] ?? result.source}`}
                      </span>
                      <Button variant="solid" onClick={() => void next()} disabled={busy}>
                        Следующая клетка
                        <span className="font-mono text-[10px] opacity-60">Enter</span>
                      </Button>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </Card>

        <div className="space-y-6">
          <Card>
            <SectionTitle>Мои результаты</SectionTitle>
            {!stats.data ? (
              <Loading />
            ) : stats.data.attempts === 0 ? (
              <p className="text-[13px] text-fog">Ответов пока нет.</p>
            ) : (
              <div className="grid gap-6 md:grid-cols-3 2xl:grid-cols-1">
                <div className="flex items-baseline gap-3">
                  <span className="font-display text-[34px] leading-none text-bone">
                    {share(stats.data.correct, stats.data.attempts)}
                  </span>
                  <span className="text-[12px] leading-relaxed text-fog">
                    <span className="block">{`${stats.data.correct} / ${stats.data.attempts} верно`}</span>
                    {stats.data.attempts > stats.data.recent_attempts && (
                      <span className="block">
                        {`Последние ${stats.data.recent_attempts} ответов: ${share(stats.data.recent_correct, stats.data.recent_attempts)}`}
                      </span>
                    )}
                  </span>
                </div>
                <CellScores scores={stats.data.by_cell} />
                <Confusions items={stats.data.confusions} />
              </div>
            )}
          </Card>
        </div>
      </div>

      {can("academy:team_read") && (
        <div className="mt-6 rounded-lg border border-slate-elevated bg-graphite-card px-5 pt-4 pb-5">
          <SectionTitle hint="Кто тренируется и где ошибается чаще всего. Видит только заведующий лабораторией.">
            Команда
          </SectionTitle>
          {!team.data ? (
            <Loading />
          ) : team.data.people.length === 0 ? (
            <p className="text-[13px] text-fog">В лаборатории пока никто не отвечал.</p>
          ) : (
            <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
              <Table>
                <thead>
                  <tr>
                    <Th>Сотрудник</Th>
                    <Th>Роль</Th>
                    <Th>Ответов</Th>
                    <Th>Верно</Th>
                    <Th>Слабое место</Th>
                    <Th>Последний ответ</Th>
                  </tr>
                </thead>
                <tbody>
                  {team.data.people.map((p) => (
                    <tr key={p.user_id}>
                      <Td>{p.full_name}</Td>
                      <Td className="text-fog">{ROLE_LABEL[p.role as UserRole] ?? p.role}</Td>
                      <Td className="font-mono">{p.attempts}</Td>
                      <Td className="font-mono">{share(p.correct, p.attempts)}</Td>
                      <Td>{p.weakest_cell ? nameOf(p.weakest_cell) : "—"}</Td>
                      <Td className="text-fog">{relative(p.last_at)}</Td>
                    </tr>
                  ))}
                </tbody>
              </Table>
              <Confusions items={team.data.confusions} />
            </div>
          )}
        </div>
      )}

      <div className="mt-6">
        <Notice>
          Тренажёр, а не экзамен и не допуск к работе. Подпись к клетке — разметка авторов открытого набора;
          спорные клетки бывают и там.
          <span className="mt-1 block" data-no-translate>
            {Object.values(levels.data?.sources ?? {})
              .map((s) => `${s.citation} (${s.license})`)
              .join(" · ")}
          </span>
        </Notice>
      </div>
    </Page>
  );
}

function CellScores({ scores }: { scores: AcademyCellScore[] }) {
  const sorted = [...scores].sort((a, b) => a.correct / a.attempts - b.correct / b.attempts);
  return (
    <div>
      <Label>По классам</Label>
      <ul className="mt-2 space-y-2">
        {sorted.map((s) => (
          <li key={s.cell} className="text-[12px]">
            <div className="flex justify-between gap-2">
              <span className="text-bone">{nameOf(s.cell)}</span>
              <span className="font-mono text-fog">
                {s.correct}/{s.attempts}
              </span>
            </div>
            <div className="mt-1 h-1 rounded-full bg-slate-elevated">
              <div className="h-1 rounded-full bg-bone" style={{ width: `${(100 * s.correct) / s.attempts}%` }} />
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Confusions({ items }: { items: AcademyConfusion[] }) {
  if (!items.length) return null;
  return (
    <div>
      <Label>Частые ошибки</Label>
      <ul className="mt-2 space-y-1 text-[12px]">
        {items.map((c) => (
          <li key={`${c.cell}|${c.answer}`} className="flex justify-between gap-2">
            <span>
              <span className="text-bone">{nameOf(c.cell)}</span>
              <span className="text-smoke"> → </span>
              <span className="text-fog">{nameOf(c.answer)}</span>
            </span>
            <span className="font-mono text-fog">×{c.count}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
