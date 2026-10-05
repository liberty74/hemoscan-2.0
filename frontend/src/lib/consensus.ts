/**
 * The consensus vocabulary — the safety-critical part of the interface.
 *
 * Wording here is bound by the Claims Matrix in
 * `docs/product/intended_use.md` §11.3. These strings are the ONLY approved
 * way to describe a status in the UI. A component must never compose its own
 * sentence about what a colour means.
 */

import type { ConsensusStatus } from "./types";

export interface ConsensusPresentation {
  /** Short label shown inside the badge. */
  label: string;
  /** What the status permits us to say — never a diagnosis. */
  meaning: string;
  /** What the laboratory must do next. */
  action: string;
  /** CSS custom property names; the only chromatic values in the system. */
  fg: string;
  bg: string;
  border: string;
}

export const CONSENSUS: Record<ConsensusStatus, ConsensusPresentation> = {
  Green: {
    label: "Green",
    meaning:
      "Модели не сформировали тревожный сигнал в пределах текущих порогов и качества входных данных.",
    action:
      "Отчёт доступен для обычной ручной проверки. Green не исключает заболевание.",
    fg: "var(--color-consensus-green)",
    bg: "var(--color-consensus-green-dim)",
    border: "var(--color-consensus-green)",
  },
  Yellow: {
    label: "Yellow",
    meaning:
      "Есть модельный сигнал, неполный результат одного стека, недостаточный материал или техническое расхождение.",
    action: "Кейс в очереди ручной проверки. Отчёт обязан показать причину и ограничения.",
    fg: "var(--color-consensus-yellow)",
    bg: "var(--color-consensus-yellow-dim)",
    border: "var(--color-consensus-yellow)",
  },
  Red: {
    label: "Red",
    meaning:
      "Хотя бы один стек сформировал валидный критический модельный сигнал. Второй стек не может наложить veto.",
    action:
      "Требуется приоритетная ручная морфологическая проверка и решение квалифицированного специалиста.",
    fg: "var(--color-consensus-red)",
    bg: "var(--color-consensus-red-dim)",
    border: "var(--color-consensus-red)",
  },
  NoResult: {
    label: "No Result",
    meaning: "Оба стека вывода не смогли получить пригодный результат.",
    action: "Требуется повторный анализ или пересъёмка мазка.",
    fg: "var(--color-consensus-none)",
    bg: "transparent",
    border: "var(--color-consensus-none)",
  },
};

/** Shown wherever a status is displayed. Never optional. */
export const RESEARCH_ONLY_NOTICE =
  "Research / clinical decision support use only. Статус — приоритет рабочего процесса, выведенный из модельных сигналов, а не диагноз. Финальная интерпретация остаётся за квалифицированным врачом.";

export function statusOf(status: ConsensusStatus | null): ConsensusPresentation {
  return status ? CONSENSUS[status] : CONSENSUS.NoResult;
}
