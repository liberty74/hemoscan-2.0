/**
 * Cross-checks the browser Trust Layer against the Python one.
 *
 * `scripts/build_trust_calibration.py` stores, for every module, held-out
 * probability vectors nearest each class threshold (where a rounding slip
 * would flip membership) with the set Python computed. The browser must
 * produce the same set for every vector at every level.
 *
 *   node scripts/check-trust.ts
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { assessmentSets, conformalSet, probabilityVector, TRUST } from "../src/lib/trust.ts";
import type { ExpertAssessment } from "../src/lib/types.ts";

const vectorsPath = fileURLToPath(new URL("../../configs/trust_vectors.json", import.meta.url));
const configPath = fileURLToPath(new URL("../../configs/trust_calibration.json", import.meta.url));
const vectors = JSON.parse(readFileSync(vectorsPath, "utf-8")) as {
  models: Record<string, { scores: Record<string, number>; expected: Record<string, string[]> }[]>;
};

let checks = 0;
const fail = (message: string): never => {
  console.error(`FAIL ${message}`);
  process.exit(1);
};

// The bundled copy is the one the app uses; it must be the source of truth.
if (JSON.stringify(JSON.parse(readFileSync(configPath, "utf-8"))) !== JSON.stringify(TRUST)) {
  fail("frontend/src/lib/trustCalibration.json differs from configs/trust_calibration.json");
}
checks += 1;

for (const [role, rows] of Object.entries(vectors.models)) {
  if (!TRUST.models[role]) fail(`module ${role} missing from calibration`);
  for (const [i, row] of rows.entries()) {
    for (const [alpha, expected] of Object.entries(row.expected)) {
      const got = conformalSet(role, row.scores, alpha);
      if (!got) fail(`${role}[${i}] @${alpha}: no set`);
      if (got!.labels.join("|") !== expected.join("|")) {
        fail(`${role}[${i}] @${alpha}: browser {${got!.labels}} vs python {${expected}}`);
      }
      if (got!.ambiguous !== expected.length > 1) fail(`${role}[${i}] ambiguity flag`);
      checks += 1;
    }
  }
}

// A two-class head stored with only its positive class is completed as 1 - p.
const v = probabilityVector(["all", "hem"], { all: 0.7 });
if (!v || Math.abs(v.hem - 0.3) > 1e-12) fail("binary completion");
if (probabilityVector(["a", "b", "c"], { a: 0.7 }) !== null) fail("multi-class completion must refuse");
checks += 2;

// Only the Keras brain is calibrated; the combined RBC role yields one set per head.
const base: Omit<ExpertAssessment, "brain_id" | "expert_role" | "scores"> = {
  evidence_id: "EV",
  model_run_id: "MR",
  state: "completed",
  thresholds: {},
  decision: "x",
};
if (assessmentSets({ ...base, brain_id: "pytorch_brain", expert_role: "leukemia", scores: { all: 0.5 } }).length) {
  fail("PyTorch assessments must not get a set");
}
const rbc = assessmentSets({ ...base, brain_id: "keras_brain", expert_role: "rbc_shape", scores: { sickle: 0.01, oval: 0.9 } });
if (rbc.map((s) => s.role).join(",") !== "sickle,oval") fail("rbc_shape split");
if (assessmentSets({ ...base, state: "failed", brain_id: "keras_brain", expert_role: "leukemia", scores: { all: 0.5 } }).length) {
  fail("failed assessments must not get a set");
}
checks += 3;

// Never empty, and the top label is always in the set.
for (const role of Object.keys(TRUST.models)) {
  const classes = TRUST.models[role].classes;
  const flat = Object.fromEntries(classes.map((c, j) => [c, j === 0 ? 0.34 : (1 - 0.34) / (classes.length - 1)]));
  for (const alpha of TRUST.alphas) {
    const set = conformalSet(role, flat, alpha)!;
    if (!set.labels.length || !set.labels.includes(set.top)) fail(`${role} @${alpha}: empty or lost top`);
    checks += 1;
  }
}

console.log(`Trust Layer (TypeScript): ${checks} checks passed against the Python sets.`);
