import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { CornerDownLeft, FlaskConical, Search, type LucideIcon } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../../lib/api";
import { StatusBadge } from "../ui";
import type { ConsensusStatus } from "../../lib/types";

export interface PaletteScreen {
  to: string;
  label: string;
  icon: LucideIcon;
}

interface Item {
  key: string;
  label: string;
  hint: string;
  to: string;
  icon: PaletteScreen["icon"];
  status?: ConsensusStatus | null;
}

/**
 * Ctrl/⌘ + K: jump to any screen or case by number, sample or pseudonym.
 *
 * Only what the role can already open is offered — screens come from the
 * permission-filtered navigation and cases from the same list endpoint the
 * Cases screen uses — so the palette is a shortcut, never a way around RBAC.
 */
export function CommandPalette({
  screens,
  canReadCases,
  open,
  onOpenChange,
}: {
  screens: PaletteScreen[];
  canReadCases: boolean;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        onOpenChange(!open);
      } else if (event.key === "Escape" && open) {
        onOpenChange(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onOpenChange]);

  useEffect(() => {
    if (open) {
      setQuery("");
      setActive(0);
      setTimeout(() => inputRef.current?.focus(), 0);
    }
  }, [open]);

  const cases = useQuery({
    queryKey: ["cases"],
    queryFn: () => api.listCases(),
    enabled: open && canReadCases,
  });

  const items = useMemo<Item[]>(() => {
    const q = query.trim().toLowerCase();
    const screenItems: Item[] = screens
      .filter((s) => !q || s.label.toLowerCase().includes(q))
      .map((s) => ({ key: s.to, label: s.label, hint: "экран", to: s.to, icon: s.icon }));
    const caseItems: Item[] = (cases.data?.items ?? [])
      .filter(
        (c) =>
          !q ||
          [c.case_id, c.sample_id, c.patient_pseudonym, c.microscope_id]
            .join(" ")
            .toLowerCase()
            .includes(q),
      )
      .slice(0, 8)
      .map((c) => ({
        key: c.case_id,
        label: c.case_id,
        hint: `${c.sample_id} · ${c.patient_pseudonym}`,
        to: `/app/cases/${c.case_id}`,
        icon: FlaskConical,
        status: c.consensus_status,
      }));
    return [...screenItems, ...caseItems];
  }, [query, screens, cases.data]);

  useEffect(() => setActive(0), [query]);

  if (!open) return null;

  const go = (item: Item | undefined) => {
    if (!item) return;
    onOpenChange(false);
    navigate(item.to);
  };

  return (
    <div
      className="fixed inset-0 z-[60] flex items-start justify-center bg-black/60 px-4 pt-[12vh]"
      onMouseDown={(e) => e.target === e.currentTarget && onOpenChange(false)}
    >
      <div
        role="dialog"
        aria-label="Быстрый переход"
        className="w-full max-w-[560px] overflow-hidden rounded-lg border border-iron-peak bg-graphite-card shadow-[0_30px_80px_-20px_rgba(0,0,0,0.9)]"
      >
        <div className="flex items-center gap-3 border-b border-slate-elevated px-4">
          <Search size={16} strokeWidth={1.5} className="text-fog" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") {
                e.preventDefault();
                setActive((a) => Math.min(items.length - 1, a + 1));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setActive((a) => Math.max(0, a - 1));
              } else if (e.key === "Enter") {
                go(items[active]);
              }
            }}
            placeholder="Экран, номер кейса, образец или псевдоним…"
            className="h-12 flex-1 bg-transparent text-[14px] text-bone placeholder:text-smoke focus:outline-none"
            aria-label="Поиск"
          />
          <kbd className="rounded border border-iron-peak px-1.5 font-mono text-[10px] text-smoke">Esc</kbd>
        </div>
        <ul className="max-h-[50vh] overflow-y-auto py-1.5" role="listbox">
          {items.length === 0 && (
            <li className="px-4 py-6 text-center text-[13px] text-smoke">
              {cases.isLoading ? "Загрузка кейсов…" : "Ничего не найдено"}
            </li>
          )}
          {items.map((item, index) => (
            <li key={item.key} role="option" aria-selected={index === active}>
              <button
                onMouseEnter={() => setActive(index)}
                onClick={() => go(item)}
                className={clsx(
                  "flex w-full items-center gap-3 px-4 py-2.5 text-left",
                  index === active ? "bg-slate-elevated" : "",
                )}
              >
                <item.icon size={15} strokeWidth={1.5} className="shrink-0 text-fog" />
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-mono text-[13px] text-bone">{item.label}</span>
                  <span className="block truncate text-[11px] text-smoke">{item.hint}</span>
                </span>
                {item.status !== undefined && <StatusBadge status={item.status ?? null} size="sm" />}
                {index === active && <CornerDownLeft size={13} strokeWidth={1.5} className="text-smoke" />}
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
