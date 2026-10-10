import { useQuery } from "@tanstack/react-query";
import { api } from "../../lib/api";
import type { CellAnalysis, SimilarReferenceCell } from "../../lib/types";

/*
 * HemoAtlas: a white cell compared with HemoScan's atlas of confirmed reference
 * cells (plan 15.1). Hints only: nothing here changes the cell's or the case's
 * status, so it stays achromatic like the rest of the Trust Layer.
 */

const CLASS_RU: Record<string, string> = {
  Neutrophil: "Нейтрофил",
  Lymphocyte: "Лимфоцит",
  Monocyte: "Моноцит",
  Eosinophil: "Эозинофил",
  Basophil: "Базофил",
  Blast: "Бласт",
  ImmatureGranulocyte: "Незрелый гранулоцит",
  Erythroblast: "Эритробласт",
  ReactiveLymphocyte: "Реактивный лимфоцит",
};

export function classRu(name: string | null | undefined): string {
  return name ? CLASS_RU[name] ?? name : "—";
}

function ReferenceTile({ item }: { item: SimilarReferenceCell }) {
  const { data: url } = useQuery({
    queryKey: ["reference-cell", item.reference_id],
    queryFn: () => api.referenceCellImage(item.reference_id),
    staleTime: Infinity,
  });
  return (
    <figure className="w-[92px]">
      <div className="h-[92px] w-[92px] overflow-hidden rounded-md border border-iron-peak bg-graphite-card">
        {url && <img src={url} alt={classRu(item.label)} className="h-full w-full object-cover" />}
      </div>
      <figcaption className="mt-1 text-[11px] leading-tight text-fog">
        {classRu(item.label)}
        <span className="block font-mono text-[10px] text-smoke">сходство {item.similarity.toFixed(2)}</span>
      </figcaption>
    </figure>
  );
}

/** Per-cell block under the evidence table; nothing is drawn for cells without a comparison. */
export function CellReference({ cell }: { cell: CellAnalysis }) {
  const ref = cell.reference_similarity;
  if (!ref) return null;
  return (
    <section className="mt-5 border-t border-slate-elevated pt-4" aria-label="HemoAtlas: сравнение с эталонными клетками">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h4 className="label-caps">HemoAtlas · сравнение с эталонными клетками</h4>
        <span className="text-[11px] text-smoke">подсказка, статус не меняет</span>
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        {ref.unknown_object && (
          <span className="rounded border border-dashed border-pewter px-2 py-0.5 text-[12px] text-bone">
            Не похожа на известные клетки — посмотрите сами
          </span>
        )}
        {ref.second_opinion_differs && (
          <span className="rounded border border-dashed border-pewter px-2 py-0.5 text-[12px] text-bone">
            HemoAtlas считает иначе: {classRu(ref.atlas_class)}
          </span>
        )}
        {ref.atlas_class && !ref.second_opinion_differs && (
          <span className="rounded border border-iron-peak px-2 py-0.5 text-[12px] text-fog">
            HemoAtlas: {classRu(ref.atlas_class)}
          </span>
        )}
      </div>
      {ref.similar.length > 0 && (
        <>
          <p className="mt-3 text-[12px] text-fog">Самые похожие подтверждённые клетки атласа:</p>
          <div className="mt-2 flex flex-wrap gap-3">
            {ref.similar.map((item) => (
              <ReferenceTile key={item.reference_id} item={item} />
            ))}
          </div>
          <p className="mt-2 text-[11px] text-smoke">
            Эталоны атласа: KU-Optofil (Zenodo 17333317, CC BY 4.0), разметка авторов набора.{" "}
            <span className="font-mono">HemoAtlas v{ref.version}</span>
          </p>
        </>
      )}
    </section>
  );
}
