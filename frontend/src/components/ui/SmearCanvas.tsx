import clsx from "clsx";
import { useEffect, useRef, useState } from "react";
import { statusOf } from "../../lib/consensus";
import type { CellAnalysis, ConsensusStatus } from "../../lib/types";

/**
 * The smear with clickable detection boxes.
 *
 * Boxes are in source-image pixel coordinates, so the overlay must use the
 * image's real dimensions. They were previously hardcoded to 1280×860, which
 * silently misplaced every box on any image of a different size — and a box
 * that does not sit on the cell it describes breaks the one promise the
 * Evidence Chain makes.
 *
 * The image is fitted with `contain`, not `cover`: cropping the source would
 * push detections off-screen entirely.
 */

function statusForCell(cell: CellAnalysis): ConsensusStatus {
  if (cell.fused_cell_status === "Red") return "Red";
  if (cell.fused_cell_status === "Yellow") return "Yellow";
  return "Green";
}

export function SmearCanvas({
  cells,
  selectedId,
  onSelect,
  filter = "all",
  showAllBoxes = true,
  className,
  imageUrl = "/demo/smear.jpg",
  synthetic = false,
}: {
  cells: CellAnalysis[];
  selectedId: string | null;
  onSelect: (cellId: string) => void;
  filter?: "all" | "flagged";
  showAllBoxes?: boolean;
  className?: string;
  imageUrl?: string;
  /** True when the boxes did not come from a real detector run. */
  synthetic?: boolean;
}) {
  const [hovered, setHovered] = useState<string | null>(null);
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const imgRef = useRef<HTMLImageElement>(null);

  // Measure the source once it decodes; every box coordinate is relative to it.
  useEffect(() => {
    setSize(null);
    const img = new Image();
    img.onload = () => setSize({ w: img.naturalWidth, h: img.naturalHeight });
    img.src = imageUrl;
  }, [imageUrl]);

  const visible = cells.filter((c) =>
    filter === "flagged" ? c.review_required : true,
  );

  // No image rather than the wrong image. A placeholder smear under a real
  // case number would invite reading someone else's morphology as this
  // patient's.
  if (!imageUrl) {
    return (
      <div
        className={clsx(
          "flex items-center justify-center rounded-lg border border-dashed border-slate-elevated bg-obsidian p-10 text-center",
          className,
        )}
      >
        <div className="max-w-[38ch]">
          <span className="label-caps">Снимок недоступен</span>
          <p className="mt-2 text-[12px] leading-relaxed text-smoke">
            Мазок хранится в Case Bundle. Он не показан, потому что бандл ещё не
            опубликован или закрыт для вашей роли.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div
      className={clsx(
        "relative overflow-hidden rounded-lg border border-slate-elevated bg-obsidian",
        className,
      )}
    >
      <img
        ref={imgRef}
        src={imageUrl}
        alt="Исходный мазок периферической крови"
        className="h-full w-full object-contain"
      />

      {size && (
        <svg
          viewBox={`0 0 ${size.w} ${size.h}`}
          className="absolute inset-0 h-full w-full"
          preserveAspectRatio="xMidYMid meet"
          role="group"
          aria-label="Карта обнаруженных клеток"
        >
          {visible.map((cell) => {
            const [x1, y1, x2, y2] = cell.canonical_bbox_xyxy;
            const presentation = statusOf(statusForCell(cell));
            const isSelected = selectedId === cell.cell_id;
            const isHovered = hovered === cell.cell_id;
            const flagged = cell.review_required;

            // Unflagged cells stay as quiet hairlines rather than disappearing:
            // every detected object must remain inspectable.
            if (!flagged && !showAllBoxes && !isSelected) return null;

            // Stroke width is in source pixels, so it has to scale with the
            // image or it becomes a hairline on a large smear.
            const unit = Math.max(1, size.w / 640);

            return (
              <g
                key={cell.cell_id}
                onClick={() => onSelect(cell.cell_id)}
                onMouseEnter={() => setHovered(cell.cell_id)}
                onMouseLeave={() => setHovered(null)}
                className="cursor-pointer"
              >
                <rect
                  x={x1}
                  y={y1}
                  width={x2 - x1}
                  height={y2 - y1}
                  // The colour is a CSS variable, so it cannot take a hex alpha
                  // suffix: "var(--x)22" is an invalid paint and SVG falls back
                  // to solid black — which hid the very cell under review.
                  fill={isSelected ? presentation.fg : "transparent"}
                  fillOpacity={isSelected ? 0.12 : 0}
                  stroke={flagged || isSelected ? presentation.fg : "var(--color-pewter)"}
                  strokeWidth={(isSelected ? 3 : isHovered ? 2.5 : flagged ? 2 : 1) * unit}
                  strokeOpacity={flagged || isSelected || isHovered ? 1 : 0.5}
                  rx={2 * unit}
                />
                {(isSelected || isHovered) && (
                  <>
                    <rect
                      x={x1}
                      y={Math.max(0, y1 - 17 * unit)}
                      width={46 * unit}
                      height={15 * unit}
                      fill="var(--color-obsidian)"
                      stroke={presentation.fg}
                      strokeWidth={unit}
                      rx={2 * unit}
                    />
                    <text
                      x={x1 + 4 * unit}
                      y={Math.max(11 * unit, y1 - 5.5 * unit)}
                      fill={presentation.fg}
                      fontSize={10.5 * unit}
                      fontFamily="var(--font-mono)"
                    >
                      {cell.display_id}
                    </text>
                  </>
                )}
              </g>
            );
          })}
        </svg>
      )}

      <div className="pointer-events-none absolute bottom-0 left-0 right-0 flex items-center justify-between gap-3 bg-gradient-to-t from-obsidian to-transparent px-4 pb-3 pt-8">
        <span className="font-mono text-[11px] text-fog">
          {visible.length} объектов · клик по рамке открывает клетку
        </span>
        <span className="font-mono text-[11px] text-smoke">
          {size ? `${size.w}×${size.h}` : "…"}
        </span>
      </div>

      {synthetic && (
        <div
          className="absolute left-3 right-3 top-3 rounded-md border px-3 py-2"
          style={{
            borderColor: "var(--color-consensus-yellow)",
            backgroundColor: "rgb(24 24 24 / 0.92)",
          }}
        >
          <div
            className="text-[11px] font-medium uppercase tracking-[0.05em]"
            style={{ color: "var(--color-consensus-yellow)" }}
          >
            Демонстрационная разметка
          </div>
          <p className="mt-1 text-[11px] leading-snug text-fog">
            Эти рамки не получены детектором — модели №0 и №8 выполняются в
            Python-воркере, а не в браузере. Чтобы увидеть настоящую разметку,
            выполните{" "}
            <code className="text-bone">python scripts\export_frontend_demo.py "путь\к\мазку.jpg"</code>{" "}
            или подключите бэкенд.
          </p>
        </div>
      )}
    </div>
  );
}

/**
 * Enlarged crop of one cell, cut from the smear by its bounding box.
 *
 * Uses the same measured dimensions as the canvas, so a crop always shows the
 * region the box actually covers.
 */
export function CellCrop({
  cell,
  size = 88,
  imageUrl = "/demo/smear.jpg",
}: {
  cell: CellAnalysis;
  size?: number;
  imageUrl?: string;
}) {
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);

  useEffect(() => {
    const img = new Image();
    img.onload = () => setNatural({ w: img.naturalWidth, h: img.naturalHeight });
    img.src = imageUrl;
  }, [imageUrl]);

  const [x1, y1, x2, y2] = cell.canonical_bbox_xyxy;
  const w = Math.max(1, x2 - x1);
  const h = Math.max(1, y2 - y1);
  const scale = size / Math.max(w, h);

  return (
    <div
      className="shrink-0 overflow-hidden rounded-md border border-iron-peak bg-obsidian"
      style={{ width: size, height: size }}
      title={`${cell.display_id} · ${cell.canonical_type}`}
    >
      {natural && (
        <div
          style={{
            width: natural.w * scale,
            height: natural.h * scale,
            backgroundImage: `url("${imageUrl}")`,
            backgroundSize: `${natural.w * scale}px ${natural.h * scale}px`,
            // Centre the box inside the tile rather than pinning its corner.
            transform: `translate(${-x1 * scale + (size - w * scale) / 2}px, ${
              -y1 * scale + (size - h * scale) / 2
            }px)`,
          }}
        />
      )}
    </div>
  );
}
