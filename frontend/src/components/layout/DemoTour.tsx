import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { ArrowLeft, ArrowRight, Compass, Minus, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { api, IS_MOCK_MODE, JURY_DEMO_ROLE_SHORTCUTS } from "../../lib/api";

/**
 * A guided walk through the product for a demo audience: nine stops, each on
 * the real screen with the real data, in the order a reviewer would meet them.
 *
 * Offered only in demo and supervised jury builds. It never changes data — it
 * only navigates — and it skips any stop the signed-in role cannot open, so it
 * is not a way around RBAC.
 */
export const TOUR_AVAILABLE = IS_MOCK_MODE || JURY_DEMO_ROLE_SHORTCUTS;

const STORAGE_KEY = "hemoscan.tour.step";
const START_EVENT = "hemoscan:tour-start";

interface Stop {
  title: string;
  body: string;
  route: (focusCase: string | null) => string | null;
  permissions: string[];
}

const STOPS: Stop[] = [
  {
    title: "Очередь по приоритету",
    body: "Каждый мазок получает статус Green / Yellow / Red. Это приоритет ручной проверки, а не диагноз: Red-кейсы врач видит первыми.",
    route: () => "/app",
    permissions: ["case:read"],
  },
  {
    title: "Почему именно Red",
    body: "Каждая причина ссылается на конкретные клетки. Два независимых стека моделей не усредняются, и ни один не может отменить критический сигнал другого.",
    route: (c) => (c ? `/app/cases/${c}?tab=overview` : null),
    permissions: ["case:read"],
  },
  {
    title: "Доказательство, а не число",
    body: "Каждая рамка — найденный объект. Клик по рамке открывает клетку с оценками обоих стеков.",
    route: (c) => (c ? `/app/cases/${c}?tab=map` : null),
    permissions: ["case:read"],
  },
  {
    title: "Хватает ли клеток",
    body: "95 % доверительные интервалы для формулы и сколько клеток ещё нужно. Если выборка мала, система говорит об этом прямо.",
    route: (c) => (c ? `/app/cases/${c}?tab=precision` : null),
    permissions: ["case:read"],
  },
  {
    title: "ИИ говорит, когда не уверен",
    body: "Карточка «Уверенность ИИ» в обзоре кейса: для каждой клетки — множество классов на уровне 95 %. Два класса в множестве значат, что модель честно не различает их, и клетку смотрит врач.",
    route: (c) => (c ? `/app/cases/${c}?tab=overview` : null),
    permissions: ["case:read"],
  },
  {
    title: "Паспорт снимка",
    body: "Quality Gate проверяет резкость, шум, экспозицию и покрытие мазка. Плохой кадр ведёт к пересъёмке, а не к ложному результату.",
    route: (c) => (c ? `/app/cases/${c}?tab=quality` : null),
    permissions: ["case:read"],
  },
  {
    title: "Критический сигнал не теряется",
    body: "Red открывает тревогу. Закрыть её можно только поданным решением врача, и ссылка на это решение остаётся в audit trail.",
    route: () => "/app/panic",
    permissions: ["alert:read", "bundle:read"],
  },
  {
    title: "LIVE: кровоток без иглы",
    body: "Исследовательский модуль: скорость крови в капилляре по видео через кимограф. На синтетике медианная ошибка 2,3 %. Клинически не валидирован.",
    route: () => "/app/live",
    permissions: [],
  },
  {
    title: "Решение всегда за врачом",
    body: "HemoScan — исследовательский прототип поддержки решений. Он сортирует, объясняет и показывает пределы своей уверенности; заключение делает специалист.",
    route: () => null,
    permissions: [],
  },
];

function readStep(): number | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    return raw === null ? null : Number(raw);
  } catch {
    return null;
  }
}

function writeStep(step: number | null) {
  try {
    if (step === null) sessionStorage.removeItem(STORAGE_KEY);
    else sessionStorage.setItem(STORAGE_KEY, String(step));
  } catch {
    // Storage blocked: the tour still works for this page view.
  }
}

/** Starts the tour from anywhere — the landing page, the rail, a link. */
export function startDemoTour() {
  writeStep(0);
  window.dispatchEvent(new Event(START_EVENT));
}

export function DemoTour({ can }: { can: (permission: string) => boolean }) {
  const navigate = useNavigate();
  const location = useLocation();
  const [searchParams, setSearchParams] = useSearchParams();
  const [step, setStep] = useState<number | null>(() => (TOUR_AVAILABLE ? readStep() : null));
  const [collapsed, setCollapsed] = useState(false);

  const cases = useQuery({
    queryKey: ["cases"],
    queryFn: () => api.listCases(),
    enabled: TOUR_AVAILABLE && step !== null && can("case:read"),
  });
  // The case the tour opens: the first Red one, since that is the story.
  const focusCase = useMemo(() => {
    const items = cases.data?.items ?? [];
    return items.find((c) => c.consensus_status === "Red")?.case_id ?? items[0]?.case_id ?? null;
  }, [cases.data]);

  const stops = useMemo(
    () =>
      STOPS.filter((s) => s.permissions.every(can)).filter(
        (s) => s.route(focusCase) !== null || s === STOPS[STOPS.length - 1],
      ),
    [can, focusCase],
  );

  const go = useCallback(
    (next: number | null) => {
      setStep(next);
      writeStep(next);
      setCollapsed(false);
      if (next === null) return;
      const to = stops[next]?.route(focusCase);
      if (to) navigate(to);
    },
    [stops, focusCase, navigate],
  );

  // ?tour=1 on any Command Center URL starts it.
  useEffect(() => {
    if (!TOUR_AVAILABLE || searchParams.get("tour") !== "1") return;
    const rest = new URLSearchParams(searchParams);
    rest.delete("tour");
    setSearchParams(rest, { replace: true });
    go(0);
  }, [searchParams, setSearchParams, go]);

  useEffect(() => {
    const onStart = () => go(0);
    window.addEventListener(START_EVENT, onStart);
    return () => window.removeEventListener(START_EVENT, onStart);
  }, [go]);

  if (!TOUR_AVAILABLE || step === null || stops.length === 0) return null;
  const index = Math.min(step, stops.length - 1);
  const stop = stops[index];
  const last = index === stops.length - 1;
  // Where the current stop lives; if the viewer wandered off, offer a way back.
  const here = stop.route(focusCase);
  const wandered = here !== null && location.pathname !== here.split("?")[0];

  if (collapsed) {
    return (
      <button
        onClick={() => setCollapsed(false)}
        className="fixed bottom-4 right-4 z-50 flex items-center gap-2 rounded-full border border-iron-peak bg-graphite-card px-4 py-2 text-[12px] text-bone shadow-[0_20px_50px_-15px_rgba(0,0,0,0.9)]"
      >
        <Compass size={14} strokeWidth={1.5} />
        Демо-тур · {index + 1}/{stops.length}
      </button>
    );
  }

  return (
    <aside
      aria-label="Демо-тур"
      className="fixed inset-x-3 bottom-3 z-50 rounded-lg border border-iron-peak bg-graphite-card p-5 shadow-[0_30px_80px_-20px_rgba(0,0,0,0.95)] sm:inset-x-auto sm:bottom-5 sm:right-5 sm:w-[380px]"
    >
      <div className="flex items-center gap-2">
        <Compass size={14} strokeWidth={1.5} className="text-fog" />
        <span className="font-mono text-[10px] uppercase tracking-[0.1em] text-smoke">
          Демо-тур · {index + 1} из {stops.length}
        </span>
        <button
          onClick={() => setCollapsed(true)}
          className="ml-auto rounded p-1 text-smoke hover:text-bone"
          aria-label="Свернуть тур"
        >
          <Minus size={14} strokeWidth={1.5} />
        </button>
        <button
          onClick={() => go(null)}
          className="rounded p-1 text-smoke hover:text-bone"
          aria-label="Закрыть тур"
        >
          <X size={14} strokeWidth={1.5} />
        </button>
      </div>

      <div className="mt-3 flex gap-1" aria-hidden>
        {stops.map((s, i) => (
          <span
            key={s.title}
            className={clsx("h-[3px] flex-1 rounded-full", i <= index ? "bg-bone" : "bg-slate-elevated")}
          />
        ))}
      </div>

      <h2 className="mt-4 font-display text-[20px] leading-tight text-bone">{stop.title}</h2>
      <p className="mt-2 text-[13px] leading-relaxed text-fog">{stop.body}</p>

      {wandered && (
        <button
          onClick={() => here && navigate(here)}
          className="mt-3 text-[12px] text-voltage-blue hover:underline"
        >
          Вернуться к этому шагу →
        </button>
      )}

      <div className="mt-5 flex items-center gap-2">
        <button
          onClick={() => go(index - 1)}
          disabled={index === 0}
          className="flex items-center gap-1.5 rounded-md px-3 py-2 text-[12px] text-fog transition-colors hover:text-bone disabled:opacity-30"
        >
          <ArrowLeft size={13} strokeWidth={1.5} />
          Назад
        </button>
        <button
          onClick={() => (last ? go(null) : go(index + 1))}
          className="ml-auto flex items-center gap-1.5 rounded-md bg-bone px-4 py-2 text-[12px] font-medium text-carbon-canvas transition-colors hover:bg-pure-white"
        >
          {last ? "Завершить тур" : "Далее"}
          {!last && <ArrowRight size={13} strokeWidth={1.5} />}
        </button>
      </div>
    </aside>
  );
}
