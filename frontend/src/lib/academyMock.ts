import academy from "./academy.json";
import type {
  AcademyAnswer,
  AcademyCellScore,
  AcademyConfusion,
  AcademyLevels,
  AcademyQuestion,
  AcademySource,
  AcademyStats,
  AcademyTeam,
} from "./types";

/**
 * The Academy on the demo site: a small slice of the server's bank, built by
 * scripts/build_academy_bank.py into public/demo/academy/. Without a server the
 * labels have to be in the browser, so answers are checked here and kept only
 * for this tab — the real API keeps the label on the server until the answer.
 */
interface DemoItem {
  id: string;
  cell: string;
  subtype: string | null;
  source: string;
}
interface DemoBank {
  sources: Record<string, AcademySource>;
  items: DemoItem[];
}
interface DemoAttempt {
  item_id: string;
  cell: string;
  answer: string;
  correct: boolean;
  at: string;
}

const LEVELS = academy.levels as Record<string, { cells: string[] }>;
const attempts: DemoAttempt[] = [];
let bank: Promise<DemoBank> | null = null;

function load(): Promise<DemoBank> {
  bank ??= fetch("/demo/academy/bank.json").then((r) => r.json());
  return bank;
}

export const imageUrl = (itemId: string) => `/demo/academy/${itemId}.jpg`;

export async function levels(): Promise<AcademyLevels> {
  const { sources, items } = await load();
  return {
    sources,
    levels: Object.entries(LEVELS).map(([level, { cells }]) => ({
      level: Number(level),
      cells,
      items: items.filter((i) => cells.includes(i.cell)).length,
    })),
  };
}

export async function question(level: number): Promise<AcademyQuestion> {
  const { items } = await load();
  const cells = LEVELS[String(level)].cells;
  const recent = new Set(attempts.slice(-15).map((a) => a.item_id));
  const cell = cells[Math.floor(Math.random() * cells.length)];
  const pool = items.filter((i) => i.cell === cell);
  const fresh = pool.filter((i) => !recent.has(i.id));
  const from = fresh.length ? fresh : pool;
  return { item_id: from[Math.floor(Math.random() * from.length)].id, level, cells };
}

export async function answer(body: { item_id: string; level: number; answer: string }): Promise<AcademyAnswer> {
  const { items } = await load();
  const item = items.find((i) => i.id === body.item_id);
  if (!item) throw new Error("No such cell.");
  const correct = item.cell === body.answer;
  attempts.push({ item_id: item.id, cell: item.cell, answer: body.answer, correct, at: new Date().toISOString() });
  return { correct, cell: item.cell, answer: body.answer, subtype: item.subtype, source: item.source };
}

function summary(list: DemoAttempt[]): { by_cell: AcademyCellScore[]; confusions: AcademyConfusion[] } {
  const byCell = new Map<string, AcademyCellScore>();
  const confusions = new Map<string, AcademyConfusion>();
  for (const a of list) {
    const score = byCell.get(a.cell) ?? { cell: a.cell, attempts: 0, correct: 0 };
    score.attempts += 1;
    score.correct += a.correct ? 1 : 0;
    byCell.set(a.cell, score);
    if (!a.correct) {
      const key = `${a.cell}|${a.answer}`;
      const c = confusions.get(key) ?? { cell: a.cell, answer: a.answer, count: 0 };
      c.count += 1;
      confusions.set(key, c);
    }
  }
  return {
    by_cell: [...byCell.values()],
    confusions: [...confusions.values()].sort((a, b) => b.count - a.count).slice(0, 10),
  };
}

export async function stats(): Promise<AcademyStats> {
  const last = attempts.slice(-20);
  return {
    attempts: attempts.length,
    correct: attempts.filter((a) => a.correct).length,
    recent_attempts: last.length,
    recent_correct: last.filter((a) => a.correct).length,
    ...summary(attempts),
  };
}

export async function team(fullName: string, role: string): Promise<AcademyTeam> {
  if (!attempts.length) return { people: [], by_cell: [], confusions: [] };
  const s = summary(attempts);
  const weakest = s.by_cell
    .filter((c) => c.attempts >= 3)
    .sort((a, b) => a.correct / a.attempts - b.correct / b.attempts)[0];
  return {
    ...s,
    people: [
      {
        user_id: "demo",
        full_name: fullName,
        role,
        attempts: attempts.length,
        correct: attempts.filter((a) => a.correct).length,
        last_at: attempts[attempts.length - 1].at,
        weakest_cell: weakest?.cell ?? null,
      },
    ],
  };
}
