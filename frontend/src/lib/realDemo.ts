/**
 * Real model output for demo mode.
 *
 * `public/demo/detections.json` is produced by
 * `scripts/export_frontend_demo.py`, which runs the actual Twin Brain
 * pipeline — YOLO #0 on the GPU, YOLO #8 on CPU, and all twelve expert models
 * — over one smear. Loading it means demo mode shows boxes a detector really
 * drew rather than placeholder geometry that lands on nothing.
 *
 * If the file is absent the app still runs, but the cell map says plainly that
 * the boxes are synthetic. Silently falling back to invented coordinates is
 * what made the detector look broken in the first place.
 */

import type {
  AnemiaPatch,
  CellAnalysis,
  ConsensusReason,
  ConsensusStatus,
} from "./types";

export interface RealDemoData {
  source_image: string;
  image_width: number;
  image_height: number;
  analysis_id: string;
  input_sha256: string | null;
  model_registry_sha256: string | null;
  analysis_fingerprint_sha256: string | null;
  cells_analysis: CellAnalysis[];
  patches_analysis: AnemiaPatch[];
  consensus_summary: {
    status: ConsensusStatus;
    decision_quality: string;
    technical_agreement: string;
    manual_review_required: boolean;
    fusion_rule: string;
    probabilities_averaged: false;
    immutable_by_llm: true;
    both_brains_completed: boolean;
    degraded_consensus: boolean;
    wbc_formula: {
      classes: string[];
      denominator: number;
      class_counts: Record<string, number>;
      class_percentages: Record<string, number>;
      adequate: boolean;
    };
    reasons: ConsensusReason[];
  };
  quality_summary: {
    overall_quality: string;
    input_readable: boolean;
    analysis_completeness: string;
    detector_adequacy: string;
    formula_adequacy: string;
    cell_counts: Record<string, number>;
    unreadable_crop_count: number;
    warnings: { code: string; message: string }[];
  };
  detector_reconciliation: {
    matched: number;
    pytorch_only: number;
    keras_only: number;
    mean_iou: number | null;
    pytorch_coverage: number | null;
    keras_coverage: number | null;
  };
}

let cache: RealDemoData | null | undefined;

/** Returns null when no real export is present. */
export async function loadRealDemo(): Promise<RealDemoData | null> {
  if (cache !== undefined) return cache;
  try {
    const response = await fetch("/demo/detections.json", { cache: "no-cache" });
    if (!response.ok) {
      cache = null;
      return null;
    }
    const data = (await response.json()) as RealDemoData;
    data.patches_analysis = (data.patches_analysis ?? []).map(normalisePatch);
    cache = data;
    return cache;
  } catch {
    cache = null;
    return null;
  }
}

/** Synchronous peek, for components rendering after the initial load. */
export const realDemo = () => (cache === undefined ? null : cache);

/**
 * The demo export predates the Case Bundle patch contract: it carries each
 * brain as a `pytorch` / `keras` object instead of `expert_assessments`.
 * Reading it as a bundle patch threw on the first `.find`, and the demo case
 * screen crashed. Convert once, here, so every screen sees one shape.
 */
function normalisePatch(raw: unknown, index: number): AnemiaPatch {
  const patch = raw as Partial<AnemiaPatch> & {
    patch_id?: string;
    pytorch?: { probability?: number; candidate?: boolean };
    keras?: { probability?: number; candidate?: boolean };
  };
  if (Array.isArray(patch.expert_assessments)) return patch as AnemiaPatch;
  const brains = [
    ["pytorch_brain", patch.pytorch, "MR-003-PT"],
    ["keras_brain", patch.keras, "MR-011-KR"],
  ] as const;
  const id = patch.patch_id ?? `ANEMIA_${String(index + 1).padStart(4, "0")}`;
  return {
    patch_id: id,
    display_id: `P${String(index + 1).padStart(3, "0")}`,
    bbox_xyxy: (patch.bbox_xyxy ?? [0, 0, 0, 0]) as [number, number, number, number],
    expert_assessments: brains
      .filter(([, value]) => value != null)
      .map(([brainId, value, runId]) => ({
        evidence_id: `${id}-${brainId}`,
        model_run_id: runId,
        brain_id: brainId,
        expert_role: "anemia",
        state: "completed",
        // The export's `probability` is P(Anemic) (twin_brain.py), keyed as in the bundle contract.
        scores: { Anemic: value?.probability ?? 0 },
        thresholds: {},
        decision: value?.candidate ? "candidate" : "below_threshold",
        candidate: value?.candidate === true,
      })),
    fused_status: patch.safety_union_candidate ? "Yellow" : "Green",
    review_required: patch.safety_union_candidate === true,
    safety_union_candidate: patch.safety_union_candidate === true,
    disagreement_codes: [],
    related_cell_ids: [],
  };
}
