/**
 * Cross-checks the browser Precision Engine against the shared reference
 * vectors that the Python test suite also reads.
 *
 *   node scripts/check-precision.ts        (Node >= 23.6: native type stripping)
 *   npm run test:precision
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  clopperPearsonInterval,
  detectionSampleSize,
  maxUndetectedPrevalence,
  poissonInterval,
  precisionReport,
  requiredSampleSize,
  wilsonInterval,
  zValue,
} from "../src/lib/precision.ts";

const vectorsPath = fileURLToPath(new URL("../../configs/precision_test_vectors.json", import.meta.url));
const vectors = JSON.parse(readFileSync(vectorsPath, "utf-8"));
const tol: number = vectors.tolerance;

let failures = 0;
let checks = 0;
function close(label: string, actual: number, expected: number, tolerance = tol) {
  checks++;
  if (!(Math.abs(actual - expected) <= tolerance)) {
    failures++;
    console.error(`FAIL ${label}: got ${actual}, expected ${expected}`);
  }
}
function equal(label: string, actual: unknown, expected: unknown) {
  checks++;
  if (actual !== expected) {
    failures++;
    console.error(`FAIL ${label}: got ${String(actual)}, expected ${String(expected)}`);
  }
}

close("z", zValue(0.95), vectors.z_value);
for (const r of vectors.wilson) {
  const [lo, hi] = wilsonInterval(r.k, r.n);
  close(`wilson ${r.k}/${r.n} low`, lo, r.low);
  close(`wilson ${r.k}/${r.n} high`, hi, r.high);
}
for (const r of vectors.clopper_pearson) {
  const [lo, hi] = clopperPearsonInterval(r.k, r.n);
  close(`cp ${r.k}/${r.n} low`, lo, r.low);
  close(`cp ${r.k}/${r.n} high`, hi, r.high);
}
for (const r of vectors.poisson) {
  const [lo, hi] = poissonInterval(r.k);
  close(`poisson ${r.k} low`, lo, r.low);
  close(`poisson ${r.k} high`, hi, r.high);
}
for (const r of vectors.required_sample_size) {
  equal(`required n p=${r.proportion} h=${r.half_width}`, requiredSampleSize(r.proportion, r.half_width), r.n);
}
for (const r of vectors.detection_sample_size) {
  equal(`detection ${r.prevalence}`, detectionSampleSize(r.prevalence), r.n);
}
for (const r of vectors.max_undetected_prevalence) {
  close(`undetected n=${r.n}`, maxUndetectedPrevalence(r.n), r.value);
}

// The real Twin Brain export used by demo mode must produce the same verdicts
// the Python report produces (tests/test_precision_engine.py).
const demoPath = fileURLToPath(new URL("../public/demo/detections.json", import.meta.url));
const demo = JSON.parse(readFileSync(demoPath, "utf-8"));
const report = precisionReport(demo);
equal("demo RBC", report.cell_counts.RBC, 17);
equal("demo WBC", report.cell_counts.WBC, 1);
equal("demo formula status", report.wbc_formula.status, "insufficient");
equal("demo fields for 100", report.wbc_formula.additional_fields_for_manual_standard, 100);
close("demo sickle upper", report.rbc_signals[0].union.interval[1], 0.184318);

if (failures) {
  console.error(`${failures} of ${checks} precision checks failed.`);
  process.exit(1);
}
console.log(`Precision Engine (TypeScript): ${checks} checks passed.`);
