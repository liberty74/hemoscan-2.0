import clsx from "clsx";
import { getLang, setLang, type Lang } from "../../i18n/translate";

const OPTIONS: { lang: Lang; label: string; title: string }[] = [
  { lang: "ru", label: "Рус", title: "Русский" },
  { lang: "kk", label: "Қаз", title: "Қазақша" },
];

/** Interface language. Its own labels are never translated. */
export function LangSwitch({ className }: { className?: string }) {
  const current = getLang();
  return (
    <div data-no-translate className={clsx("inline-flex rounded-md border border-slate-elevated p-0.5", className)}>
      {OPTIONS.map((o) => (
        <button
          key={o.lang}
          type="button"
          title={o.title}
          aria-pressed={current === o.lang}
          onClick={() => current !== o.lang && setLang(o.lang)}
          className={clsx(
            "rounded px-2 py-0.5 text-[11px] transition-colors",
            current === o.lang ? "bg-slate-elevated text-bone" : "text-smoke hover:text-fog",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
