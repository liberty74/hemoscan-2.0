export function relative(isoDate: string): string {
  const diffMinutes = Math.round((Date.now() - new Date(isoDate).getTime()) / 60_000);
  if (diffMinutes < 1) return "только что";
  if (diffMinutes < 60) return `${diffMinutes} мин назад`;
  const hours = Math.round(diffMinutes / 60);
  if (hours < 24) return `${hours} ч назад`;
  return `${Math.round(hours / 24)} дн назад`;
}

export function absolute(isoDate: string): string {
  return new Date(isoDate).toLocaleString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

/** Overdue tasks matter operationally, so the sign is preserved. */
export function untilDue(isoDate: string | null): { text: string; overdue: boolean } {
  if (!isoDate) return { text: "—", overdue: false };
  const minutes = Math.round((new Date(isoDate).getTime() - Date.now()) / 60_000);
  if (minutes < 0) {
    const late = Math.abs(minutes);
    return {
      text: late < 60 ? `просрочено на ${late} мин` : `просрочено на ${Math.round(late / 60)} ч`,
      overdue: true,
    };
  }
  return {
    text: minutes < 60 ? `через ${minutes} мин` : `через ${Math.round(minutes / 60)} ч`,
    overdue: false,
  };
}

export const shortHash = (hash: string | null | undefined, length = 12) =>
  hash ? `${hash.slice(0, length)}…` : "—";

export const percent = (value: number, digits = 1) => `${value.toFixed(digits)}%`;
