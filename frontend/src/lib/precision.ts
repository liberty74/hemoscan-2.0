/**
 * Precision Engine — the browser twin of `src/hemoscan/precision`.
 *
 * Every share HemoScan shows is an estimate from a finite number of counted
 * cells. This module attaches the interval that estimate deserves, the number
 * of cells a target precision would need, and what the sample could have
 * missed. Both implementations are tested against
 * `configs/precision_test_vectors.json`, so a figure on screen and the same
 * figure in an exported report cannot drift apart.
 *
 * The intervals describe SAMPLING uncertainty only. They do not say whether a
 * model classified a cell correctly; the UI says so wherever they appear.
 *
 * No imports with runtime effect: `scripts/check-precision.ts` runs this file
 * directly under Node's type stripping.
 */

import type { CaseBundle, CellAnalysis } from "./types";

export const DEFAULT_CONFIDENCE = 0.95;
export const DEFAULT_TARGET_HALF_WIDTH = 0.05;
export const MANUAL_DIFFERENTIAL_CELLS = 100;

export type Interval = [number, number];
export type PrecisionStatus = "insufficient" | "wide" | "adequate";

const MAX_ITERATIONS = 300;

/* ------------------------------------------------------------ primitives */

/** Acklam's rational approximation to the standard normal quantile. */
function normalQuantile(p: number): number {
  if (!(p > 0 && p < 1)) throw new RangeError("p must lie in (0, 1).");
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const low = 0.02425;
  let x: number;
  if (p < low) {
    const q = Math.sqrt(-2 * Math.log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p <= 1 - low) {
    const q = p - 0.5;
    const r = q * q;
    x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  // One Halley refinement step brings it to double precision.
  const e = 0.5 * erfc(-x / Math.SQRT2) - p;
  const u = e * Math.sqrt(2 * Math.PI) * Math.exp((x * x) / 2);
  return x - u / (1 + (x * u) / 2);
}

/** Complementary error function (Numerical Recipes erfcc, |error| < 1.2e-7). */
function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r =
    t *
    Math.exp(
      -z * z - 1.26551223 +
        t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
        t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))),
    );
  return x >= 0 ? r : 2 - r;
}

/** Lanczos log-gamma, accurate to ~1e-15 for positive arguments. */
function logGamma(x: number): number {
  const g = 7;
  const coef = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  const xx = x - 1;
  let a = coef[0];
  const t = xx + g + 0.5;
  for (let i = 1; i < g + 2; i++) a += coef[i] / (xx + i);
  return 0.5 * Math.log(2 * Math.PI) + (xx + 0.5) * Math.log(t) - t + Math.log(a);
}

function betaContinuedFraction(a: number, b: number, x: number): number {
  const tiny = 1e-300;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < tiny) d = tiny;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAX_ITERATIONS; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < tiny) d = tiny;
    c = 1 + aa / c;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < tiny) d = tiny;
    c = 1 + aa / c;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1) < 3e-16) break;
  }
  return h;
}

export function regularizedIncompleteBeta(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const logFront = a * Math.log(x) + b * Math.log1p(-x) - (logGamma(a) + logGamma(b) - logGamma(a + b));
  const front = Math.exp(logFront);
  if (x < (a + 1) / (a + b + 2)) return (front * betaContinuedFraction(a, b, x)) / a;
  return 1 - (front * betaContinuedFraction(b, a, 1 - x)) / b;
}

export function regularizedLowerGamma(a: number, x: number): number {
  if (x <= 0) return 0;
  const logFront = -x + a * Math.log(x) - logGamma(a);
  if (x < a + 1) {
    let term = 1 / a;
    let total = term;
    let denominator = a;
    for (let i = 0; i < MAX_ITERATIONS * 10; i++) {
      denominator += 1;
      term *= x / denominator;
      total += term;
      if (Math.abs(term) < Math.abs(total) * 1e-16) break;
    }
    return Math.min(1, total * Math.exp(logFront));
  }
  const tiny = 1e-300;
  let b = x + 1 - a;
  let c = 1 / tiny;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i < MAX_ITERATIONS * 10; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < tiny) d = tiny;
    c = b + an / c;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1) < 3e-16) break;
  }
  return Math.max(0, 1 - Math.exp(logFront) * h);
}

function bisectIncreasing(fn: (x: number) => number, target: number, low: number, high: number, tolerance = 1e-12) {
  let lo = low;
  let hi = high;
  for (let i = 0; i < MAX_ITERATIONS; i++) {
    const mid = 0.5 * (lo + hi);
    if (fn(mid) < target) lo = mid;
    else hi = mid;
    if (hi - lo < tolerance) break;
  }
  return 0.5 * (lo + hi);
}

function checkConfidence(confidence: number) {
  if (!(confidence > 0 && confidence < 1)) throw new RangeError("confidence must lie in (0, 1).");
}

/* ------------------------------------------------------------- intervals */

export function zValue(confidence = DEFAULT_CONFIDENCE): number {
  checkConfidence(confidence);
  return normalQuantile(0.5 + confidence / 2);
}

export function wilsonInterval(k: number, n: number, confidence = DEFAULT_CONFIDENCE): Interval {
  checkConfidence(confidence);
  if (k < 0 || n < 0 || k > n) throw new RangeError("Invalid counts.");
  if (n === 0) return [0, 1];
  const z = zValue(confidence);
  const p = k / n;
  const z2 = z * z;
  const denominator = 1 + z2 / n;
  const centre = p + z2 / (2 * n);
  const spread = z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n));
  let low = (centre - spread) / denominator;
  let high = (centre + spread) / denominator;
  if (k === 0) low = 0;
  if (k === n) high = 1;
  return [Math.max(0, low), Math.min(1, high)];
}

export function clopperPearsonInterval(k: number, n: number, confidence = DEFAULT_CONFIDENCE): Interval {
  checkConfidence(confidence);
  if (k < 0 || n < 0 || k > n) throw new RangeError("Invalid counts.");
  if (n === 0) return [0, 1];
  const alpha = 1 - confidence;
  const low = k === 0 ? 0 : bisectIncreasing((x) => regularizedIncompleteBeta(k, n - k + 1, x), alpha / 2, 0, 1);
  const high = k === n ? 1 : bisectIncreasing((x) => regularizedIncompleteBeta(k + 1, n - k, x), 1 - alpha / 2, 0, 1);
  return [low, high];
}

function gammaQuantile(q: number, shape: number): number {
  let high = Math.max(10, shape * 4 + 40);
  while (regularizedLowerGamma(shape, high) < q) high *= 2;
  return bisectIncreasing((x) => regularizedLowerGamma(shape, x), q, 0, high, 1e-10);
}

/** Exact (Garwood) interval for a Poisson count. */
export function poissonInterval(k: number, confidence = DEFAULT_CONFIDENCE): Interval {
  checkConfidence(confidence);
  if (k < 0) throw new RangeError("Counts cannot be negative.");
  const alpha = 1 - confidence;
  return [k === 0 ? 0 : gammaQuantile(alpha / 2, k), gammaQuantile(1 - alpha / 2, k + 1)];
}

export const halfWidth = ([low, high]: Interval) => (high - low) / 2;

export function requiredSampleSize(
  proportion: number,
  targetHalfWidth: number,
  confidence = DEFAULT_CONFIDENCE,
  limit = 10_000_000,
): number {
  if (!(proportion >= 0 && proportion <= 1)) throw new RangeError("proportion must lie in [0, 1].");
  if (!(targetHalfWidth > 0 && targetHalfWidth < 0.5)) throw new RangeError("target must lie in (0, 0.5).");
  const width = (n: number) => halfWidth(wilsonInterval(proportion * n, n, confidence));
  let low = 1;
  let high = 1;
  while (width(high) > targetHalfWidth) {
    high *= 2;
    if (high > limit) return limit;
  }
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (width(mid) <= targetHalfWidth) high = mid;
    else low = mid + 1;
  }
  return low;
}

export function detectionSampleSize(prevalence: number, confidence = DEFAULT_CONFIDENCE): number {
  checkConfidence(confidence);
  if (!(prevalence > 0 && prevalence < 1)) throw new RangeError("prevalence must lie in (0, 1).");
  return Math.ceil(Math.log(1 - confidence) / Math.log1p(-prevalence));
}

export function maxUndetectedPrevalence(n: number, confidence = DEFAULT_CONFIDENCE): number {
  checkConfidence(confidence);
  if (n <= 0) return 1;
  return 1 - Math.pow(1 - confidence, 1 / n);
}

/* ---------------------------------------------------------------- report */

export interface ProportionEntry {
  count: number;
  denominator: number;
  share: number | null;
  interval: Interval;
  half_width: number;
  cells_needed_for_target: number;
  additional_cells_needed: number;
  status: PrecisionStatus;
}

export interface SignalSummary {
  signal: string;
  expert_role: string;
  label: string;
  union: ProportionEntry;
  both_brains: ProportionEntry;
  per_brain: Record<"pytorch_brain" | "keras_brain", ProportionEntry>;
  status: PrecisionStatus;
}

export interface PrecisionReport {
  confidence: number;
  target_half_width: number;
  cell_counts: Record<string, number>;
  wbc_formula: {
    denominator: number;
    classes: (ProportionEntry & { class: string })[];
    status: PrecisionStatus;
    cells_needed_for_target: number;
    manual_differential_cells: number;
    wbc_in_this_field: number;
    additional_fields_for_manual_standard: number | null;
    additional_fields_for_target: number | null;
  };
  rbc_signals: SignalSummary[];
  wbc_signals: SignalSummary[];
  platelets: { count: number; interval: Interval; relative_half_width: number | null };
  rare_event: {
    rbc_examined: number;
    max_undetected_share: number;
    cells_needed_to_see_1_percent: number;
    cells_needed_to_see_0_1_percent: number;
  };
  overall: { status: PrecisionStatus; headline: string };
}

const STATUS_RANK: Record<PrecisionStatus, number> = { adequate: 0, wide: 1, insufficient: 2 };
const BRAINS = ["pytorch_brain", "keras_brain"] as const;

function worst(statuses: PrecisionStatus[]): PrecisionStatus {
  return statuses.reduce<PrecisionStatus>(
    (acc, s) => (STATUS_RANK[s] > STATUS_RANK[acc] ? s : acc),
    statuses.length ? "adequate" : "insufficient",
  );
}

function proportionEntry(k: number, n: number, confidence: number, target: number): ProportionEntry {
  const interval = wilsonInterval(k, n, confidence);
  const share = n ? k / n : null;
  const needed = requiredSampleSize(share ?? 0.5, target, confidence);
  return {
    count: k,
    denominator: n,
    share,
    interval,
    half_width: halfWidth(interval),
    cells_needed_for_target: needed,
    additional_cells_needed: Math.max(0, needed - n),
    status: n === 0 ? "insufficient" : halfWidth(interval) <= target ? "adequate" : "wide",
  };
}

function assessmentFlag(a: CellAnalysis["expert_assessments"][number], key: string): boolean | null {
  const scores = a.scores ?? {};
  if (!(key in scores)) return null;
  if (!["completed", "ok", "success"].includes(String(a.state ?? "completed"))) return null;
  const score = scores[key];
  const threshold = (a.thresholds ?? {})[key];
  if (Number.isFinite(score) && Number.isFinite(threshold)) return score >= threshold;
  return ["candidate", "positive", "above_threshold", "flagged"].includes(String(a.decision));
}

function signalSummary(
  cells: CellAnalysis[],
  key: string,
  role: string,
  label: string,
  confidence: number,
  target: number,
): SignalSummary {
  let assessedAny = 0;
  let flaggedAny = 0;
  let assessedBoth = 0;
  let flaggedBoth = 0;
  const perBrain = { pytorch_brain: { assessed: 0, flagged: 0 }, keras_brain: { assessed: 0, flagged: 0 } };
  for (const cell of cells) {
    const flags: Record<string, boolean | null> = { pytorch_brain: null, keras_brain: null };
    for (const a of cell.expert_assessments ?? []) {
      if (a.expert_role !== role || !(a.brain_id in flags)) continue;
      const flag = assessmentFlag(a, key);
      if (flag === null) continue;
      flags[a.brain_id] = Boolean(flags[a.brain_id]) || flag;
    }
    const present = BRAINS.filter((b) => flags[b] !== null);
    for (const b of present) {
      perBrain[b].assessed += 1;
      perBrain[b].flagged += flags[b] ? 1 : 0;
    }
    if (present.length) {
      assessedAny += 1;
      flaggedAny += present.some((b) => flags[b]) ? 1 : 0;
    }
    if (present.length === BRAINS.length) {
      assessedBoth += 1;
      flaggedBoth += BRAINS.every((b) => flags[b]) ? 1 : 0;
    }
  }
  const union = proportionEntry(flaggedAny, assessedAny, confidence, target);
  return {
    signal: key,
    expert_role: role,
    label,
    union,
    both_brains: proportionEntry(flaggedBoth, assessedBoth, confidence, target),
    per_brain: {
      pytorch_brain: proportionEntry(perBrain.pytorch_brain.flagged, perBrain.pytorch_brain.assessed, confidence, target),
      keras_brain: proportionEntry(perBrain.keras_brain.flagged, perBrain.keras_brain.assessed, confidence, target),
    },
    status: union.status,
  };
}

export function precisionReport(
  bundle: Pick<CaseBundle, "cells_analysis" | "consensus_summary">,
  confidence = DEFAULT_CONFIDENCE,
  target = DEFAULT_TARGET_HALF_WIDTH,
): PrecisionReport {
  const cells = (bundle.cells_analysis ?? []).filter(Boolean);
  const counts: Record<string, number> = { RBC: 0, WBC: 0, Platelets: 0 };
  for (const cell of cells) counts[cell.canonical_type] = (counts[cell.canonical_type] ?? 0) + 1;
  const rbc = cells.filter((c) => c.canonical_type === "RBC");
  const wbc = cells.filter((c) => c.canonical_type === "WBC");

  const formula = bundle.consensus_summary?.wbc_formula;
  const classCounts = formula?.class_counts ?? {};
  const classes = formula?.classes?.length ? formula.classes : Object.keys(classCounts).sort();
  const denominator = formula?.denominator ?? Object.values(classCounts).reduce((a, b) => a + b, 0);
  const rows = classes.map((name) => ({
    class: name,
    ...proportionEntry(classCounts[name] ?? 0, denominator, confidence, target),
  }));
  const needed = rows.reduce((m, r) => Math.max(m, r.cells_needed_for_target), 0);
  const perField = counts.WBC > 0 ? counts.WBC : null;
  const fieldsFor = (cellsWanted: number) =>
    perField === null ? null : Math.max(0, Math.ceil(Math.max(0, cellsWanted - denominator) / perField));
  const formulaStatus = rows.length ? worst(rows.map((r) => r.status)) : "insufficient";

  const wbcFormula = {
    denominator,
    classes: rows,
    status: formulaStatus,
    cells_needed_for_target: needed,
    manual_differential_cells: MANUAL_DIFFERENTIAL_CELLS,
    wbc_in_this_field: counts.WBC,
    additional_fields_for_manual_standard: fieldsFor(MANUAL_DIFFERENTIAL_CELLS),
    additional_fields_for_target: fieldsFor(needed),
  };

  const rbcSignals = [
    signalSummary(rbc, "sickle", "rbc_shape", "Sickle-like модельный сигнал", confidence, target),
    signalSummary(rbc, "oval", "rbc_shape", "Oval-like модельный сигнал", confidence, target),
  ];
  const wbcSignals = [signalSummary(wbc, "all", "leukemia", "ALL-like модельный сигнал", confidence, target)];
  const platelets = counts.Platelets;
  const plateletInterval = poissonInterval(platelets, confidence);

  return {
    confidence,
    target_half_width: target,
    cell_counts: counts,
    wbc_formula: wbcFormula,
    rbc_signals: rbcSignals,
    wbc_signals: wbcSignals,
    platelets: {
      count: platelets,
      interval: plateletInterval,
      relative_half_width: platelets ? halfWidth(plateletInterval) / platelets : null,
    },
    rare_event: {
      rbc_examined: counts.RBC,
      max_undetected_share: maxUndetectedPrevalence(counts.RBC, confidence),
      cells_needed_to_see_1_percent: detectionSampleSize(0.01, confidence),
      cells_needed_to_see_0_1_percent: detectionSampleSize(0.001, confidence),
    },
    overall: {
      status: worst([formulaStatus, ...rbcSignals.map((s) => s.status)]),
      headline: headline(counts, wbcFormula, target),
    },
  };
}

function headline(
  counts: Record<string, number>,
  formula: PrecisionReport["wbc_formula"],
  target: number,
): string {
  const targetPp = Math.round(target * 100);
  if (formula.denominator === 0) {
    if (counts.WBC === 0) {
      return "В этом поле нет лейкоцитов, пригодных для формулы: оценить лейкоцитарную формулу по нему нельзя.";
    }
    return `В поле ${counts.WBC} лейкоцит(ов), но ни один не вошёл в строгий знаменатель формулы: формула по этому полю не определена.`;
  }
  if (formula.status === "adequate") {
    return `Формула посчитана по ${formula.denominator} клеткам; все доли известны с точностью не хуже ±${targetPp} п.п.`;
  }
  const fields = formula.additional_fields_for_manual_standard;
  const tail = fields
    ? ` До классического подсчёта ${MANUAL_DIFFERENTIAL_CELLS} клеток нужно ≈${fields} таких полей.`
    : "";
  return `Формула опирается на ${formula.denominator} клеток — это грубая оценка, интервалы шире ±${targetPp} п.п.${tail}`;
}

/* ------------------------------------------------ sampling demonstration */

/** Deterministic PRNG so a demonstration is reproducible run to run. */
export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * "One field is a lottery": estimates of a share `p` from `fields` independent
 * samples of `cellsPerField` cells each. Used to show, with a known true value,
 * how widely single-field answers scatter compared with a pooled scan.
 */
export function simulateFieldEstimates(
  p: number,
  cellsPerField: number,
  fields: number,
  seed = 2026,
): number[] {
  const random = mulberry32(seed);
  const estimates: number[] = [];
  for (let f = 0; f < fields; f++) {
    let k = 0;
    for (let i = 0; i < cellsPerField; i++) if (random() < p) k++;
    estimates.push(cellsPerField ? k / cellsPerField : 0);
  }
  return estimates;
}
