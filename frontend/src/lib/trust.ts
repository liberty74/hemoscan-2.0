/**
 * HemoScan 2.0 Trust Layer, browser side.
 *
 * Applies the class-conditional conformal thresholds fitted by
 * `scripts/build_trust_calibration.py` (see `src/hemoscan/trust`) to the Keras
 * brain's outputs in a case. The rule is the Python one exactly: a label is in
 * the set when `p >= 1 - q[label]`, and the top label is always kept.
 * `scripts/check-trust.ts` checks the two against shared vectors.
 *
 * Read-only: nothing here changes a model output, a threshold or a status.
 */

import calibrationJson from "./trustCalibration.json" with { type: "json" };
import type { AnemiaPatch, CellAnalysis, ExpertAssessment } from "./types";

export interface ReliabilityBin {
  lower: number;
  upper: number;
  count: number;
  mean_confidence: number;
  accuracy: number;
}

export interface ConformalLevel {
  alpha: number;
  qhat: Record<string, number>;
  n_calibration: number;
  n_calibration_per_class: Record<string, number>;
  pooled_classes: string[];
  n_evaluation: number;
  coverage: number;
  mean_set_size: number;
  singleton_rate: number;
  class_coverage: Record<string, number>;
  set_size_counts: Record<string, number>;
  repeated_split_coverage_mean: number;
  repeated_split_coverage_p05: number;
  repeated_split_worst_class_mean: number;
  repeated_splits: number;
}

export interface TrustModel {
  label: string;
  unit: string;
  model_number: number;
  model_id: string | null;
  checkpoint_sha256: string;
  predictions_sha256: string;
  classes: string[];
  n_total: number;
  accuracy: number;
  reliability: {
    n: number;
    accuracy: number;
    ece: number;
    mce: number;
    brier: number;
    nll: number;
    bins: ReliabilityBin[];
  };
  temperature: { value: number | null; ece_after: number | null; nll_after: number | null; note: string };
  conformal: Record<string, ConformalLevel>;
}

export interface TrustCalibration {
  schema: string;
  brain: string;
  method: string;
  seed: number;
  calibration_fraction: number;
  alphas: string[];
  default_alpha: string;
  bins: number;
  limitations: string[];
  models: Record<string, TrustModel>;
}

export const TRUST = calibrationJson as unknown as TrustCalibration;
export const DEFAULT_ALPHA = TRUST.default_alpha;

export interface ConformalSet {
  role: string;
  label: string;
  alpha: string;
  labels: string[];
  top: string;
  ambiguous: boolean;
  /** Labels in the set whose class had too few calibration cells for its own guarantee. */
  pooled: string[];
}

/**
 * The probability vector over the model's classes, or null if it cannot be
 * formed. A two-class softmax head is stored with only its positive class in
 * some bundles; the other class is then exactly `1 - p`.
 */
export function probabilityVector(
  classes: string[],
  scores: Record<string, number>,
): Record<string, number> | null {
  const present = classes.filter((c) => typeof scores[c] === "number" && Number.isFinite(scores[c]));
  if (present.length === classes.length) {
    return Object.fromEntries(classes.map((c) => [c, scores[c]]));
  }
  if (classes.length === 2 && present.length === 1) {
    const known = present[0];
    const other = classes[0] === known ? classes[1] : classes[0];
    return { [known]: scores[known], [other]: 1 - scores[known] };
  }
  return null;
}

export function conformalSet(
  role: string,
  scores: Record<string, number>,
  alpha: string = DEFAULT_ALPHA,
): ConformalSet | null {
  const model = TRUST.models[role];
  const level = model?.conformal[alpha];
  if (!model || !level) return null;
  const p = probabilityVector(model.classes, scores);
  if (!p) return null;
  // First maximum, as numpy's argmax.
  let top = model.classes[0];
  for (const c of model.classes) if (p[c] > p[top]) top = c;
  const labels = model.classes.filter((c) => c === top || p[c] >= 1 - level.qhat[c]);
  return {
    role,
    label: model.label,
    alpha,
    labels,
    top,
    ambiguous: labels.length > 1,
    pooled: labels.filter((c) => level.pooled_classes.includes(c)),
  };
}

/**
 * Sets for one Keras assessment. The combined `rbc_shape` role carries both
 * RBC heads, so it can yield two sets.
 */
export function assessmentSets(a: ExpertAssessment, alpha: string = DEFAULT_ALPHA): ConformalSet[] {
  if (a.brain_id !== "keras_brain" || a.state !== "completed") return [];
  const roles =
    a.expert_role === "rbc_shape"
      ? (["sickle", "oval"] as const).filter((r) => typeof a.scores[r] === "number")
      : [a.expert_role];
  const out: ConformalSet[] = [];
  for (const role of roles) {
    const scores = a.expert_role === "rbc_shape" ? { [role]: a.scores[role] } : a.scores;
    const set = conformalSet(role, scores, alpha);
    if (set) out.push(set);
  }
  return out;
}

export function cellSets(cell: CellAnalysis, alpha: string = DEFAULT_ALPHA): ConformalSet[] {
  return cell.expert_assessments.flatMap((a) => assessmentSets(a, alpha));
}

export interface ModuleTrust {
  role: string;
  label: string;
  total: number;
  ambiguous: number;
}

/**
 * Per module: how many of the case's cells (and anemia patches) the Keras
 * brain could not call at this level.
 */
export function caseTrustSummary(
  cells: CellAnalysis[],
  patches: AnemiaPatch[] = [],
  alpha: string = DEFAULT_ALPHA,
): ModuleTrust[] {
  const byRole = new Map<string, ModuleTrust>();
  const units = [
    ...cells.map((c) => c.expert_assessments),
    ...patches.map((p) => p.expert_assessments ?? []),
  ];
  for (const assessments of units) {
    for (const set of assessments.flatMap((a) => assessmentSets(a, alpha))) {
      const row = byRole.get(set.role) ?? { role: set.role, label: set.label, total: 0, ambiguous: 0 };
      row.total += 1;
      if (set.ambiguous) row.ambiguous += 1;
      byRole.set(set.role, row);
    }
  }
  const order = Object.keys(TRUST.models);
  return [...byRole.values()].sort((a, b) => order.indexOf(a.role) - order.indexOf(b.role));
}

export function levelPercent(alpha: string): string {
  return `${Math.round((1 - Number(alpha)) * 100)} %`;
}
