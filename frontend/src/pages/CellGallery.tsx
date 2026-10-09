import clsx from "clsx";
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Card, Empty, SectionTitle } from "../components/ui";
import { CellCrop } from "../components/ui/SmearCanvas";
import type { CellAnalysis } from "../lib/types";

const TILE = 64;
const GAP = 6;
const RANK: Record<string, number> = { Red: 0, Yellow: 1, Green: 2 };
const RING: Record<string, string> = {
  Red: "ring-2 ring-[#e5484d]",
  Yellow: "ring-2 ring-[#f5a524]",
  Green: "ring-1 ring-iron-peak",
};
const TYPE_RU: Record<CellAnalysis["canonical_type"], string> = {
  RBC: "Эритроциты",
  WBC: "Лейкоциты",
  Platelets: "Тромбоциты",
};

/** The PyTorch formula label a WBC was accepted as, if any. */
function formulaClass(cell: CellAnalysis): string | null {
  return (
    cell.expert_assessments.find((a) => a.expert_role === "wbc_formula" && a.brain_id === "pytorch_brain")
      ?.accepted_label ?? null
  );
}

function subgroup(cell: CellAnalysis): string | null {
  return cell.canonical_type === "WBC" ? formulaClass(cell) ?? "исключён blast-gate" : null;
}

function flagged(cell: CellAnalysis): boolean {
  return cell.fused_cell_status !== "Green" || cell.review_required;
}

/**
 * Every detected cell as a tile, grouped by type (WBC by formula class), the
 * most suspicious first.
 *
 * Built for going through a whole smear rather than the first rows of a table:
 * arrows move, Space marks, F shows only flagged cells, Esc clears the marks.
 * Marked cells go to the doctor's decision form as per-cell corrections, which
 * the backend sends to the Active Learning queue — never straight to a model.
 */
export function CellGallery({
  cells,
  imageUrl,
  selectedId,
  onSelect,
  canCorrect,
  onSendToReview,
}: {
  cells: CellAnalysis[];
  imageUrl: string;
  selectedId: string | null;
  onSelect: (cellId: string) => void;
  canCorrect: boolean;
  onSendToReview: (cellIds: string[]) => void;
}) {
  const [onlyFlagged, setOnlyFlagged] = useState(false);
  const [marked, setMarked] = useState<Set<string>>(new Set());
  const gridRef = useRef<HTMLDivElement | null>(null);

  const groups = useMemo(() => {
    const byKey = new Map<string, CellAnalysis[]>();
    for (const cell of cells) {
      if (onlyFlagged && !flagged(cell)) continue;
      const key = `${cell.canonical_type}|${subgroup(cell) ?? ""}`;
      byKey.set(key, [...(byKey.get(key) ?? []), cell]);
    }
    const ordered = [...byKey.entries()].map(([key, list]) => {
      const type = list[0].canonical_type;
      const sub = subgroup(list[0]);
      list.sort(
        (a, b) =>
          (RANK[a.fused_cell_status] ?? 3) - (RANK[b.fused_cell_status] ?? 3) ||
          Number(b.review_required) - Number(a.review_required) ||
          a.display_id.localeCompare(b.display_id, undefined, { numeric: true }),
      );
      return { key, type, sub, cells: list, flaggedCount: list.filter(flagged).length };
    });
    // Groups with flagged cells first, then by size.
    ordered.sort((a, b) => b.flaggedCount - a.flaggedCount || b.cells.length - a.cells.length);
    return ordered;
  }, [cells, onlyFlagged]);

  const flat = useMemo(() => groups.flatMap((g) => g.cells), [groups]);

  // Keyboard: only while no form field has focus and no modifier is held.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (
        event.ctrlKey || event.metaKey || event.altKey ||
        (target && (target.isContentEditable || ["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(target.tagName)))
      ) {
        return;
      }
      const index = flat.findIndex((c) => c.cell_id === selectedId);
      const columns = Math.max(1, Math.floor(((gridRef.current?.clientWidth ?? 600) + GAP) / (TILE + GAP)));
      const move = (delta: number) => {
        if (flat.length === 0) return;
        const next = index < 0 ? 0 : Math.min(flat.length - 1, Math.max(0, index + delta));
        onSelect(flat[next].cell_id);
        document.getElementById(`tile-${flat[next].cell_id}`)?.scrollIntoView({ block: "nearest" });
      };
      // The physical F key, whatever the keyboard layout (Russian or Kazakh).
      const key = event.code === "KeyF" ? "f" : event.key;
      switch (key) {
        case "ArrowRight": move(1); break;
        case "ArrowLeft": move(-1); break;
        case "ArrowDown": move(columns); break;
        case "ArrowUp": move(-columns); break;
        case " ":
          if (index < 0 || !canCorrect) return;
          setMarked((prev) => {
            const next = new Set(prev);
            if (next.has(flat[index].cell_id)) next.delete(flat[index].cell_id);
            else next.add(flat[index].cell_id);
            return next;
          });
          break;
        case "f":
        case "F":
          setOnlyFlagged((v) => !v);
          break;
        case "Escape":
          setMarked(new Set());
          break;
        default:
          return;
      }
      event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [flat, selectedId, onSelect, canCorrect]);

  const toggleGroup = (list: CellAnalysis[]) =>
    setMarked((prev) => {
      const next = new Set(prev);
      const all = list.every((c) => next.has(c.cell_id));
      for (const c of list) {
        if (all) next.delete(c.cell_id);
        else next.add(c.cell_id);
      }
      return next;
    });

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <button
          onClick={() => setOnlyFlagged(!onlyFlagged)}
          className={clsx(
            "rounded-md border px-3 py-1.5 text-[12px] transition-colors",
            onlyFlagged
              ? "border-bone/70 bg-slate-elevated text-bone"
              : "border-slate-elevated text-fog hover:text-bone",
          )}
        >
          Только помеченные
        </button>
        <span className="font-mono text-[11px] text-smoke">
          {flat.length} из {cells.length}
        </span>
        {canCorrect && (
          <div className="ml-auto flex items-center gap-2">
            <span className="text-[12px] text-fog">Отмечено: {marked.size}</span>
            <Button
              variant="quiet"
              disabled={marked.size === 0}
              onClick={() => setMarked(new Set())}
            >
              Снять отметки
            </Button>
            <Button
              variant="solid"
              disabled={marked.size === 0}
              onClick={() => {
                onSendToReview([...marked]);
                setMarked(new Set());
              }}
            >
              В исправления
            </Button>
          </div>
        )}
      </div>

      <p className="text-[11px] text-smoke">
        Клавиши: стрелки — перейти, пробел — отметить, F — только помеченные, Esc — снять отметки.
      </p>

      {groups.length === 0 ? (
        <Empty>Клеток нет</Empty>
      ) : (
        groups.map((group, gi) => (
          <Card key={group.key}>
            <SectionTitle
              hint={`Помечено: ${group.flaggedCount}`}
              right={
                canCorrect ? (
                  <button
                    onClick={() => toggleGroup(group.cells)}
                    className="text-[11px] text-fog hover:text-bone"
                  >
                    Отметить группу
                  </button>
                ) : undefined
              }
            >
              {/* separate text nodes, so the Kazakh layer translates the type */}
              {TYPE_RU[group.type]}
              {group.sub && <> · {group.sub}</>} · {group.cells.length}
            </SectionTitle>
            <div
              ref={gi === 0 ? gridRef : undefined}
              className="flex flex-wrap"
              style={{ gap: GAP }}
            >
              {group.cells.map((cell) => (
                <button
                  key={cell.cell_id}
                  id={`tile-${cell.cell_id}`}
                  // Keep focus on the page: a focused tile would swallow the arrow keys.
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={(event) => {
                    onSelect(cell.cell_id);
                    if (event.shiftKey && canCorrect) {
                      setMarked((prev) => {
                        const next = new Set(prev);
                        if (next.has(cell.cell_id)) next.delete(cell.cell_id);
                        else next.add(cell.cell_id);
                        return next;
                      });
                    }
                  }}
                  className={clsx(
                    "relative rounded-md",
                    RING[cell.fused_cell_status] ?? RING.Green,
                    selectedId === cell.cell_id && "outline outline-2 outline-offset-2 outline-bone",
                  )}
                  title={`${cell.display_id} · ${cell.fused_cell_status}`}
                >
                  <CellCrop cell={cell} size={TILE} imageUrl={imageUrl} />
                  {marked.has(cell.cell_id) && (
                    <span className="absolute right-0.5 top-0.5 rounded bg-bone px-1 font-mono text-[9px] text-obsidian">
                      ✓
                    </span>
                  )}
                </button>
              ))}
            </div>
          </Card>
        ))
      )}
    </div>
  );
}
