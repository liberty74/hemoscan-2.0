/**
 * Demo dataset.
 *
 * Every object here matches the real backend contract field-for-field, so the
 * UI built against it works unchanged once VITE_USE_MOCKS is turned off.
 *
 * Endpoints the backend does NOT yet expose are marked `MOCK ONLY` — Lab Radar
 * aggregation and the Ask Your Smear chat are Stage 6/later work. They are
 * simulated here rather than silently invented as if they existed.
 */

import type {
  AlertOut,
  AlertTimelineEvent,
  AlertTimelineOut,
  AnalysisOut,
  AuditEntryOut,
  CaseBundle,
  CaseDetail,
  CaseSummary,
  CellAnalysis,
  ConsensusStatus,
  FeedbackLabelOut,
  PooledFormulaRow,
  ScanOut,
  TaskOut,
  UserOut,
  UserRole,
} from "./types";
import { halfWidth, requiredSampleSize, wilsonInterval } from "./precision";

const now = Date.now();
const iso = (minutesAgo: number) =>
  new Date(now - minutesAgo * 60_000).toISOString();

/**
 * The permission matrix, copied verbatim from
 * `src/hemoscan_backend/security/rbac.py`. Kept in sync by hand for the demo;
 * against the real backend the server's own list is used instead.
 */
export const ROLE_PERMISSIONS: Record<UserRole, string[]> = {
  lab_tech: [
    "case:create", "case:read", "analysis:run", "bundle:read", "artifact:read",
    "alert:read", "task:read", "task:claim",
  ],
  hematologist: [
    "case:create", "case:read", "case:read_all", "analysis:run", "bundle:read",
    "artifact:read", "review:submit", "case:close", "alert:read",
    "alert:acknowledge", "task:read", "task:claim", "task:assign",
    "feedback:read", "feedback:validate",
  ],
  lab_director: [
    "case:create", "case:read", "case:read_all", "analysis:run", "bundle:read",
    "artifact:read", "review:submit", "case:close", "lab_radar:read",
    "ml_metrics:read", "system_metrics:read", "alert:read", "alert:acknowledge", "task:read",
    "task:claim", "task:assign", "feedback:read", "feedback:validate",
    "feedback:export", "golden_dataset:read", "golden_dataset:seal",
    "golden_dataset:export", "model_candidate:read", "model_candidate:manage",
    "model_release:approve", "retention:manage", "academy:team_read",
  ],
  ml_engineer: [
    "case:read", "case:read_all", "bundle:read", "lab_radar:read",
    "ml_metrics:read", "system_metrics:read", "feedback:read", "feedback:export",
    "golden_dataset:read", "golden_dataset:export",
    "model_candidate:read", "model_candidate:manage",
  ],
  admin: [
    "user:manage", "case:read", "case:read_all", "audit:read", "lab_radar:read",
    "system_metrics:read", "retention:manage", "alert:read", "task:read",
  ],
  auditor: [
    "case:read", "case:read_all", "bundle:read", "audit:read", "alert:read",
    "task:read", "feedback:read", "golden_dataset:read", "model_candidate:read",
  ],
};

/** Roles that cannot obtain a session on a password alone. */
export const MFA_REQUIRED_ROLES: UserRole[] = ["hematologist", "lab_director", "admin"];

export const ROLE_LABEL: Record<UserRole, string> = {
  lab_tech: "Лаборант",
  hematologist: "Врач-гематолог",
  lab_director: "Заведующий лабораторией",
  ml_engineer: "ML-инженер",
  admin: "Администратор",
  auditor: "Аудитор",
};

export const ROLE_DESCRIPTION: Record<UserRole, string> = {
  lab_tech: "Загружает мазки, видит только собственные кейсы. Не может подавать врачебные решения.",
  hematologist: "Видит все кейсы, подтверждает и отклоняет модельные сигналы, закрывает кейсы.",
  lab_director: "Всё, что может гематолог, плюс Lab Radar, экспорт Active Learning и политика хранения.",
  ml_engineer: "Технические метрики и валидированная обратная связь. Без клинических решений и без кропов.",
  admin: "Управляет пользователями и хранением, читает аудит. Намеренно не может подписать кейс.",
  auditor: "Только чтение: кейсы, бандлы, журнал аудита. Ничего не изменяет.",
};

export function userForRole(role: UserRole, overrides: Partial<UserOut> = {}): UserOut {
  return {
    id: `user-${role}`,
    email: `${role}@hemoscan.local`,
    full_name: ROLE_LABEL[role],
    role,
    organization_id: "org-lab-research",
    is_active: true,
    mfa_enabled: MFA_REQUIRED_ROLES.includes(role),
    mfa_required: MFA_REQUIRED_ROLES.includes(role),
    permissions: ROLE_PERMISSIONS[role],
    ...overrides,
  };
}

export const MOCK_USER: UserOut = userForRole("hematologist", {
  id: "8f14e45f-ea2b-4c1b-9f11-3a7d2c4b5e60",
  full_name: "Айгерим Сериковна",
});

/** Mutable in demo mode so a created account appears in the list. */
export const MOCK_TEAM: UserOut[] = [
  MOCK_USER,
  userForRole("lab_director", { id: "u-dir", full_name: "Марат Ануарович", email: "director@hemoscan.local" }),
  userForRole("lab_tech", { id: "u-tech", full_name: "Дана Ержановна", email: "tech@hemoscan.local" }),
  userForRole("ml_engineer", { id: "u-ml", full_name: "Тимур Асхатович", email: "ml@hemoscan.local" }),
  userForRole("auditor", { id: "u-audit", full_name: "Гульнара Маратовна", email: "auditor@hemoscan.local" }),
  userForRole("admin", { id: "u-admin", full_name: "Арман Кузаиров", email: "admin@hemoscan.local" }),
];

/* ------------------------------------------------------------------ cases */

interface Seed {
  n: number;
  status: ConsensusStatus | null;
  lifecycle: CaseSummary["lifecycle_status"];
  minutesAgo: number;
  pseudonym: string;
  microscope: string;
}

const SEEDS: Seed[] = [
  { n: 1, status: "Red", lifecycle: "ready_for_review", minutesAgo: 22, pseudonym: "PT-2D7A", microscope: "MIC-01" },
  { n: 2, status: "Yellow", lifecycle: "ready_for_review", minutesAgo: 48, pseudonym: "PT-9F1C", microscope: "MIC-01" },
  { n: 3, status: "Green", lifecycle: "closed", minutesAgo: 95, pseudonym: "PT-4B8E", microscope: "MIC-02" },
  { n: 4, status: "Yellow", lifecycle: "under_review", minutesAgo: 130, pseudonym: "PT-7C3D", microscope: "MIC-02" },
  { n: 5, status: null, lifecycle: "analyzing", minutesAgo: 3, pseudonym: "PT-1A5F", microscope: "MIC-01" },
  { n: 6, status: "Green", lifecycle: "closed", minutesAgo: 210, pseudonym: "PT-6E2B", microscope: "MIC-03" },
  { n: 7, status: "Red", lifecycle: "under_review", minutesAgo: 260, pseudonym: "PT-8D4A", microscope: "MIC-02" },
  { n: 8, status: "Green", lifecycle: "ready_for_review", minutesAgo: 300, pseudonym: "PT-3F9C", microscope: "MIC-01" },
  { n: 9, status: "Yellow", lifecycle: "ready_for_review", minutesAgo: 355, pseudonym: "PT-5A1D", microscope: "MIC-03" },
  { n: 10, status: "NoResult", lifecycle: "failed", minutesAgo: 400, pseudonym: "PT-0B7E", microscope: "MIC-03" },
  { n: 11, status: "Green", lifecycle: "closed", minutesAgo: 470, pseudonym: "PT-2C6F", microscope: "MIC-01" },
  { n: 12, status: "Green", lifecycle: "closed", minutesAgo: 530, pseudonym: "PT-9E3B", microscope: "MIC-02" },
];

export const MOCK_CASES: CaseSummary[] = SEEDS.map((s) => ({
  id: `case-uuid-${s.n}`,
  case_id: `CASE-2026-${String(s.n).padStart(6, "0")}`,
  sample_id: `LAB-2026-${String(120 + s.n).padStart(5, "0")}`,
  patient_pseudonym: s.pseudonym,
  microscope_id: s.microscope,
  lifecycle_status: s.lifecycle,
  consensus_status: s.status,
  manual_review_required: s.status !== "Green",
  retention_state: "active",
  created_at: iso(s.minutesAgo),
  updated_at: iso(Math.max(0, s.minutesAgo - 2)),
}));

/* ------------------------------------------------------- cells for bundle */

const WBC_CLASSES = ["Neutrophil", "Lymphocyte", "Monocyte", "Eosinophil", "Basophil"];

function buildCells(): CellAnalysis[] {
  const cells: CellAnalysis[] = [];
  let index = 0;

  const push = (
    type: CellAnalysis["canonical_type"],
    scoresPT: Record<string, number>,
    scoresKR: Record<string, number>,
    thresholds: Record<string, number>,
    role: string,
    status: string,
    reasons: string[] = [],
  ) => {
    index += 1;
    const x = 40 + ((index * 97) % 1180);
    const y = 30 + ((index * 61) % 760);
    cells.push({
      cell_id: `CELL-${String(index).padStart(6, "0")}`,
      display_id: `#${String(index).padStart(3, "0")}`,
      canonical_type: type,
      canonical_bbox_xyxy: [x, y, x + (type === "Platelets" ? 26 : 54), y + (type === "Platelets" ? 26 : 54)],
      crop_artifact_id: `ART-CROP-${String(index).padStart(4, "0")}`,
      fused_cell_status: status,
      review_required: status !== "Green",
      reason_codes: reasons,
      expert_assessments: [
        {
          evidence_id: `EV-${String(index).padStart(4, "0")}-PT`,
          model_run_id: role === "leukemia" ? "MR-004-PT" : "MR-001-PT",
          brain_id: "pytorch_brain",
          expert_role: role,
          state: "completed",
          scores: scoresPT,
          thresholds,
          decision: status === "Green" ? "below_threshold" : "candidate",
        },
        {
          evidence_id: `EV-${String(index).padStart(4, "0")}-KR`,
          model_run_id: role === "leukemia" ? "MR-012-KR" : "MR-009-KR",
          brain_id: "keras_brain",
          expert_role: role,
          state: "completed",
          scores: scoresKR,
          thresholds,
          decision: status === "Green" ? "below_threshold" : "candidate",
        },
      ],
    });
  };

  // 85 red cells; a handful carry sickle/oval signal, one is a split decision.
  for (let i = 0; i < 85; i += 1) {
    const sickle = i === 7 ? 0.81 : i % 17 === 0 ? 0.22 : 0.02 + (i % 5) * 0.01;
    const oval = i === 12 ? 0.74 : i === 40 ? 0.63 : 0.03 + (i % 7) * 0.01;
    const sickleKR = i === 7 ? 0.77 : i === 12 ? 0.18 : sickle + 0.02;
    const ovalKR = i === 12 ? 0.19 : oval + 0.03; // #012 is the disagreement
    const flagged = sickle >= 0.5 || oval >= 0.5 || ovalKR >= 0.5;
    const split = i === 12;
    push(
      "RBC",
      { sickle, oval },
      { sickle: sickleKR, oval: ovalKR },
      { sickle: 0.5, oval: 0.5 },
      "rbc_shape",
      flagged ? "Yellow" : "Green",
      split ? ["TB_BINARY_THRESHOLD_SPLIT", "TB_BINARY_SCORE_GAP"] : flagged ? ["RBC_SHAPE_CANDIDATE"] : [],
    );
  }

  // 12 white cells; three carry an ALL-like signal above the red gate.
  for (let i = 0; i < 12; i += 1) {
    const all = i < 3 ? [0.86, 0.72, 0.61][i] : 0.04 + (i % 6) * 0.02;
    const allKR = i < 3 ? [0.83, 0.68, 0.44][i] : all + 0.03;
    const red = all >= 0.5 || allKR >= 0.5;
    push(
      "WBC",
      { all, hem: 1 - all },
      { all: allKR, hem: 1 - allKR },
      { all: 0.5 },
      "leukemia",
      red ? "Red" : "Green",
      red ? ["TB_LEUKEMIA_RED_GATE"] : i === 5 ? ["TB_WBC_FORMULA_CLASS_SPLIT"] : [],
    );
    const last = cells[cells.length - 1];
    if (!red) {
      last.expert_assessments.push({
        evidence_id: `EV-F${String(i).padStart(3, "0")}`,
        model_run_id: "MR-005-PT",
        brain_id: "pytorch_brain",
        expert_role: "wbc_formula",
        state: "completed",
        scores: { [WBC_CLASSES[i % WBC_CLASSES.length]]: 0.88 },
        thresholds: { accept: 0.5 },
        decision: "classified",
        accepted_label: WBC_CLASSES[i % WBC_CLASSES.length],
      });
    }
  }

  // 4 platelets; one autoencoder outlier by reconstruction error.
  for (let i = 0; i < 4; i += 1) {
    const mse = i === 1 ? 0.0412 : 0.0071 + i * 0.0009;
    const outlier = mse >= 0.02;
    push(
      "Platelets",
      { reconstruction_mse: mse },
      { reconstruction_mse: mse * 1.14 },
      { anomaly: 0.02 },
      "platelet_autoencoder",
      outlier ? "Yellow" : "Green",
      outlier ? ["PLATELET_OUTLIER"] : [],
    );
  }

  return cells;
}

const CELLS = buildCells();

export const MOCK_BUNDLE: CaseBundle = {
  schema_version: "1.0.0",
  bundle_revision: 1,
  case_id: "CASE-2026-000001",
  sample_id: "LAB-2026-00121",
  patient_pseudonym: "PT-2D7A",
  analysis_id: "AN-497F371A0CBC",
  created_at: iso(20),
  lifecycle_status: "ready_for_human_review",
  research_only: true,
  integrity: {
    bundle_content_sha256:
      "9f2c4a1be7d8035c6ab41f9e2d7c8a5b3e6f1029d4c7b8a5e2f9c1d6b3a8e5f2",
  },
  artifacts: [
    {
      artifact_id: "ART-SOURCE-IMAGE",
      kind: "source_image",
      relative_path: "artifacts/input/source_image.jpeg",
      media_type: "image/jpeg",
      sha256: "288ae7b96fa7e5cc45846bf81cf825318ddf587c66341e06e7ff9a9afb1fe555",
      size_bytes: 18838,
    },
    {
      artifact_id: "ART-REPORT-TWIN",
      kind: "twin_brain_report",
      relative_path: "artifacts/reports/twin_brain_report.json",
      media_type: "application/json",
      sha256: "497f371a0cbca5939165209189a30f7dd1aa4a95e8e5c096b227655b4fd0ae6b",
      size_bytes: 56830,
    },
  ],
  model_runs: [
    { model_run_id: "MR-000-PT", brain_id: "pytorch_brain", expert_role: "detector", model_id: "yolov8n_bccd", model_number: 0, model_version: "1.2.0", framework: "pytorch", checkpoint_sha256: "a1b2c3d4e5f6", state: "completed", device: "cuda:0", thresholds: { confidence: 0.25 } },
    { model_run_id: "MR-001-PT", brain_id: "pytorch_brain", expert_role: "sickle", model_id: "sickle_mobilenetv3", model_number: 1, model_version: "1.1.0", framework: "pytorch", checkpoint_sha256: "b2c3d4e5f6a1", state: "completed", device: "cuda:0", thresholds: { sickle: 0.5 } },
    { model_run_id: "MR-002-PT", brain_id: "pytorch_brain", expert_role: "oval", model_id: "oval_mobilenetv3", model_number: 2, model_version: "1.1.0", framework: "pytorch", checkpoint_sha256: "c3d4e5f6a1b2", state: "completed", device: "cuda:0", thresholds: { oval: 0.5 } },
    { model_run_id: "MR-003-PT", brain_id: "pytorch_brain", expert_role: "anemia", model_id: "anemia_mobilenetv3", model_number: 3, model_version: "1.0.0", framework: "pytorch", checkpoint_sha256: "d4e5f6a1b2c3", state: "completed", device: "cuda:0", thresholds: { anemic: 0.5 } },
    { model_run_id: "MR-004-PT", brain_id: "pytorch_brain", expert_role: "leukemia", model_id: "leukemia_mobilenetv3", model_number: 4, model_version: "1.3.0", framework: "pytorch", checkpoint_sha256: "e5f6a1b2c3d4", state: "completed", device: "cuda:0", thresholds: { all: 0.5 } },
    { model_run_id: "MR-005-PT", brain_id: "pytorch_brain", expert_role: "wbc_formula", model_id: "wbc_formula_mobilenetv3", model_number: 5, model_version: "1.0.0", framework: "pytorch", checkpoint_sha256: "f6a1b2c3d4e5", state: "completed", device: "cuda:0", thresholds: { accept: 0.5 } },
    { model_run_id: "MR-006-PT", brain_id: "pytorch_brain", expert_role: "platelet_autoencoder", model_id: "platelets_ae", model_number: 6, model_version: "1.0.0", framework: "pytorch", checkpoint_sha256: "a1c3e5b2d4f6", state: "completed", device: "cuda:0", thresholds: { anomaly: 0.02 } },
    { model_run_id: "MR-008-KR", brain_id: "keras_brain", expert_role: "detector", model_id: "yolo_savedmodel", model_number: 8, model_version: "1.2.0", framework: "keras", checkpoint_sha256: "1a2b3c4d5e6f", state: "completed", device: "cpu", thresholds: { confidence: 0.25 } },
    { model_run_id: "MR-009-KR", brain_id: "keras_brain", expert_role: "sickle", model_id: "sickle_mobilenetv3_large", model_number: 9, model_version: "1.1.0", framework: "keras", checkpoint_sha256: "2b3c4d5e6f1a", state: "completed", device: "cpu", thresholds: { sickle: 0.5 } },
    { model_run_id: "MR-010-KR", brain_id: "keras_brain", expert_role: "oval", model_id: "oval_mobilenetv3_large", model_number: 10, model_version: "1.1.0", framework: "keras", checkpoint_sha256: "3c4d5e6f1a2b", state: "completed", device: "cpu", thresholds: { oval: 0.5 } },
    { model_run_id: "MR-011-KR", brain_id: "keras_brain", expert_role: "anemia", model_id: "anemia_keras", model_number: 11, model_version: "1.0.0", framework: "keras", checkpoint_sha256: "4d5e6f1a2b3c", state: "completed", device: "cpu", thresholds: { anemic: 0.5 } },
    { model_run_id: "MR-012-KR", brain_id: "keras_brain", expert_role: "leukemia", model_id: "leukemia_densenet121", model_number: 12, model_version: "1.3.0", framework: "keras", checkpoint_sha256: "5e6f1a2b3c4d", state: "completed", device: "cpu", thresholds: { all: 0.5 } },
    { model_run_id: "MR-013-KR", brain_id: "keras_brain", expert_role: "wbc_formula", model_id: "wbc_formula_mnv3_large", model_number: 13, model_version: "1.0.0", framework: "keras", checkpoint_sha256: "6f1a2b3c4d5e", state: "completed", device: "cpu", thresholds: { accept: 0.5 } },
    { model_run_id: "MR-014-KR", brain_id: "keras_brain", expert_role: "platelet_autoencoder", model_id: "platelet_autoencoder", model_number: 14, model_version: "1.0.0", framework: "keras", checkpoint_sha256: "1b3d5f2a4c6e", state: "completed", device: "cpu", thresholds: { anomaly: 0.024 } },
  ],
  cells_analysis: CELLS,
  // Shaped exactly like a real patch — two entries in `expert_assessments`
  // keyed by brain. The earlier `pytorch` / `keras` object shape was invented
  // here and existed nowhere in the backend, so every screen built against it
  // threw on the first real bundle.
  patches_analysis: Array.from({ length: 44 }, (_, i) => {
    const ptCandidate = i < 27;
    const krCandidate = i < 25;
    const patchId = `ANEMIA_CONSENSUS_${String(i + 1).padStart(4, "0")}`;
    const assessment = (
      brain: "pytorch_brain" | "keras_brain",
      probability: number,
      candidate: boolean,
      run: string,
    ) => ({
      evidence_id: `EVD-${patchId}-${brain === "pytorch_brain" ? "03" : "11"}`,
      model_run_id: run,
      brain_id: brain,
      expert_role: "anemia",
      state: "completed",
      scores: { Anemic: probability },
      thresholds: { candidate_threshold: 0.5 },
      decision: candidate ? "candidate" : "not_candidate",
      candidate,
    });
    return {
      patch_id: patchId,
      display_id: `P#${String(i + 1).padStart(3, "0")}`,
      bbox_xyxy: [60 + (i * 53) % 1100, 40 + (i * 79) % 700, 60 + ((i * 53) % 1100) + 64, 40 + ((i * 79) % 700) + 64] as [number, number, number, number],
      expert_assessments: [
        assessment("pytorch_brain", ptCandidate ? 0.62 + (i % 9) * 0.03 : 0.18 + (i % 5) * 0.02, ptCandidate, "MR-003-PT"),
        assessment("keras_brain", krCandidate ? 0.58 + (i % 7) * 0.03 : 0.21 + (i % 4) * 0.02, krCandidate, "MR-011-KR"),
      ],
      fused_status: ptCandidate || krCandidate ? "Yellow" : "Green",
      review_required: ptCandidate !== krCandidate,
      safety_union_candidate: ptCandidate || krCandidate,
      disagreement_codes: ptCandidate !== krCandidate ? ["TB_BINARY_THRESHOLD_SPLIT"] : [],
      related_cell_ids: [],
    };
  }),
  consensus_summary: {
    status: "Red",
    decision_quality: "limited",
    technical_agreement: "partial",
    manual_review_required: true,
    fusion_rule: "safety_union_maximum_severity_no_veto",
    probabilities_averaged: false,
    immutable_by_llm: true,
    both_brains_completed: true,
    degraded_consensus: false,
    wbc_formula: {
      classes: WBC_CLASSES,
      denominator: 9,
      class_counts: { Neutrophil: 4, Lymphocyte: 3, Monocyte: 1, Eosinophil: 1, Basophil: 0 },
      class_percentages: { Neutrophil: 44.4, Lymphocyte: 33.3, Monocyte: 11.1, Eosinophil: 11.1, Basophil: 0 },
      adequate: true,
    },
    reasons: [
      {
        reason_id: "RSN-0001",
        code: "TB_LEUKEMIA_RED_GATE",
        severity: "critical",
        message:
          "Выявлен критический ALL-like модельный сигнал в 3 WBC-кропах. Требуется приоритетная ручная морфологическая проверка. Автоматический диагноз не формируется.",
        evidence_refs: ["CELL-000086", "CELL-000087", "CELL-000088"],
      },
      {
        reason_id: "RSN-0002",
        code: "TB_BINARY_THRESHOLD_SPLIT",
        severity: "warning",
        message:
          "Стеки разошлись по oval-сигналу на клетке #013: PyTorch 0.74, Keras 0.19. Согласие не достигнуто.",
        evidence_refs: ["CELL-000013"],
      },
      {
        reason_id: "RSN-0003",
        code: "TB_ANEMIA_AGGREGATE_SPLIT",
        severity: "warning",
        message:
          "Анемический image-pattern: 61.4% отобранных патчей по PyTorch против 56.8% по Keras. Требуется сопоставление с ОАК.",
        evidence_refs: ["ANEMIA_CONSENSUS_0001"],
      },
      {
        reason_id: "RSN-0004",
        code: "PLATELET_OUTLIER",
        severity: "warning",
        message:
          "Platelet autoencoder отметил morphologic outlier по reconstruction MSE (0.0412 при пороге 0.02). Это не является клинической оценкой риска.",
        evidence_refs: ["CELL-000098"],
      },
    ],
  },
  quality_summary: {
    overall_quality: "adequate_with_limitations",
    input_readable: true,
    analysis_completeness: "complete",
    detector_adequacy: "limited",
    formula_adequacy: "adequate",
    cell_counts: { RBC: 85, WBC: 12, Platelets: 4 },
    unreadable_crop_count: 2,
    warnings: [
      { code: "TB_DETECTOR_DISAGREEMENT", message: "Detector parity coverage 91.2% — ниже настроенного порога 95%." },
      { code: "LOW_PLATELET_COUNT", message: "Обнаружено 4 тромбоцита. Оценка плотности статистически не надёжна." },
      { code: "UNREADABLE_CROPS", message: "2 кропа не читаются и исключены из процентных оценок." },
    ],
  },
};

/* ------------------------------------------------------------- case detail */

const MOCK_ANALYSIS: AnalysisOut = {
  id: "AN-497F371A0CBC",
  state: "completed",
  consensus_status: "Red",
  decision_quality: "limited",
  technical_agreement: "partial",
  manual_review_required: true,
  pytorch_state: "completed",
  keras_state: "completed",
  model_registry_sha256: "50661a4b5985b801efe5f99bacb3fa5288b9cd9427a314c5aecf433656ef9203",
  analysis_fingerprint_sha256: "497f371a0cbca5939165209189a30f7dd1aa4a95e8e5c096b227655b4fd0ae6b",
  attempts: 1,
  error_message: null,
  created_at: iso(24),
  started_at: iso(23),
  finished_at: iso(20),
};

export function mockCaseDetail(caseId: string): CaseDetail {
  const summary = MOCK_CASES.find((c) => c.case_id === caseId) ?? MOCK_CASES[0];
  return {
    ...summary,
    stain: "Романовский–Гимза",
    magnification: "100x",
    source_image_sha256: "288ae7b96fa7e5cc45846bf81cf825318ddf587c66341e06e7ff9a9afb1fe555",
    cbc: { hb: 92, mcv: 71, mch: 24.1, wbc: 6.1, plt: 220 },
    analyses: [{ ...MOCK_ANALYSIS, consensus_status: summary.consensus_status }],
    bundle_revisions: [
      {
        id: "rev-1",
        revision: 1,
        consensus_status: summary.consensus_status ?? "NoResult",
        bundle_content_sha256: MOCK_BUNDLE.integrity.bundle_content_sha256,
        previous_bundle_sha256: null,
        created_at: iso(20),
      },
    ],
    reviews:
      summary.lifecycle_status === "closed"
        ? [
            {
              id: "rev-uuid-1",
              reviewer_user_id: MOCK_USER.id,
              reviewer_role: "hematologist",
              decision: "not_confirmed",
              reason_code: "model_false_positive",
              comment: "Просмотрены все WBC. Бластов не выявлено. Сигнал отклонён.",
              reviewed_cell_ids: ["CELL-000086", "CELL-000087"],
              consensus_status_at_review: summary.consensus_status ?? "NoResult",
              bundle_content_sha256: MOCK_BUNDLE.integrity.bundle_content_sha256,
              created_at: iso(60),
            },
          ]
        : [],
    research_only_notice:
      "Research / clinical decision support use only. Статус — это приоритет рабочего процесса, выведенный из модельных сигналов, а не диагноз. Финальная интерпретация остаётся за квалифицированным врачом.",
  };
}

/* ----------------------------------------------------------------- alerts */

export const MOCK_ALERTS: AlertOut[] = [
  {
    id: "alert-1", case_pk: "case-uuid-1", analysis_pk: "AN-497F371A0CBC",
    severity: "critical", code: "CONSENSUS_RED",
    message: "Критический ALL-like модельный сигнал. Требуется приоритетная ручная морфологическая проверка. Автоматический диагноз не формируется.",
    consensus_status: "Red", status: "open",
    evidence: { all_like_count: 3, disagreement_count: 4, decision_quality: "limited" },
    acknowledged_by_user_id: null, acknowledged_at: null,
    resolved_by_user_id: null, resolved_at: null, created_at: iso(20),
  },
  {
    id: "alert-2", case_pk: "case-uuid-7", analysis_pk: "AN-7C3D",
    severity: "critical", code: "CONSENSUS_RED",
    message: "Критический модельный сигнал от детерминированного Consensus Engine. Требуется приоритетная ручная проверка.",
    consensus_status: "Red", status: "acknowledged",
    evidence: { all_like_count: 1, disagreement_count: 2 },
    acknowledged_by_user_id: MOCK_USER.id, acknowledged_at: iso(240),
    resolved_by_user_id: null, resolved_at: null, created_at: iso(258),
  },
  {
    id: "alert-3", case_pk: "case-uuid-2", analysis_pk: "AN-9F1C",
    severity: "warning", code: "CONSENSUS_YELLOW",
    message: "Модельный сигнал или техническое расхождение ниже критического порога. Требуется ручная проверка до закрытия кейса.",
    consensus_status: "Yellow", status: "open",
    evidence: { disagreement_count: 2 },
    acknowledged_by_user_id: null, acknowledged_at: null,
    resolved_by_user_id: null, resolved_at: null, created_at: iso(46),
  },
  {
    id: "alert-4", case_pk: "case-uuid-10", analysis_pk: "AN-0B7E",
    severity: "critical", code: "CONSENSUS_NO_RESULT",
    message: "Оба стека вывода не смогли получить пригодный результат. Мазок требует повторного анализа или пересъёмки.",
    consensus_status: "NoResult", status: "open",
    evidence: null,
    acknowledged_by_user_id: null, acknowledged_at: null,
    resolved_by_user_id: null, resolved_at: null, created_at: iso(398),
  },
  {
    id: "alert-5", case_pk: "case-uuid-9", analysis_pk: "AN-5A1D",
    severity: "warning", code: "CONSENSUS_YELLOW",
    message: "Расхождение стеков по oval-сигналу. Требуется ручная верификация.",
    consensus_status: "Yellow", status: "open",
    evidence: { disagreement_count: 1 },
    acknowledged_by_user_id: null, acknowledged_at: null,
    resolved_by_user_id: null, resolved_at: null, created_at: iso(353),
  },
];

/**
 * Demo journal: the shift was told at once on both channels, and an
 * unacknowledged critical alert escalated every 15 minutes.
 */
export function mockAlertTimeline(alertId: string): AlertTimelineOut {
  const alert = MOCK_ALERTS.find((a) => a.id === alertId) ?? MOCK_ALERTS[0];
  const raised = new Date(alert.created_at).getTime();
  const at = (minutes: number) => new Date(raised + minutes * 60_000).toISOString();
  const ev = (e: Partial<AlertTimelineEvent> & Pick<AlertTimelineEvent, "at" | "kind">): AlertTimelineEvent => ({
    level: null, channel: null, recipient: null, actor: null, detail: null, ...e,
  });
  const events: AlertTimelineEvent[] = [
    ev({ at: alert.created_at, kind: "raised", detail: alert.code }),
    ev({ at: at(0.3), kind: "notified", level: 0, channel: "telegram", recipient: "tg:…4821" }),
    ev({ at: at(0.3), kind: "notified", level: 0, channel: "email", recipient: "s***@lab.kz" }),
  ];
  const ackMinutes = alert.acknowledged_at ? (new Date(alert.acknowledged_at).getTime() - raised) / 60_000 : null;
  const openFor = (Date.now() - raised) / 60_000;
  const limit = Math.min(ackMinutes ?? openFor, 45);
  if (alert.severity === "critical") {
    for (let level = 1; level * 15 <= limit && level <= 2; level++) {
      events.push(ev({ at: at(level * 15), kind: "notified", level, channel: "telegram", recipient: "tg:…7302" }));
    }
  }
  if (alert.acknowledged_at) {
    events.push(ev({ at: alert.acknowledged_at, kind: "acknowledged", actor: MOCK_USER.full_name, detail: "Смотрю мазок." }));
  }
  if (alert.resolved_at) events.push(ev({ at: alert.resolved_at, kind: "resolved", actor: MOCK_USER.full_name }));
  events.sort((a, b) => a.at.localeCompare(b.at));
  return {
    alert_id: alert.id,
    status: alert.status,
    events,
    minutes_to_first_notice: 0.3,
    minutes_to_acknowledge: ackMinutes === null ? null : Math.round(ackMinutes * 10) / 10,
    minutes_to_resolve: null,
  };
}

/* ------------------------------------------------------------------ tasks */

export const MOCK_TASKS: TaskOut[] = [
  { id: "task-1", case_pk: "case-uuid-1", alert_pk: "alert-1", task_type: "critical_review", priority: "urgent", status: "open", title: "Critical review required — CASE-2026-000001", detail: "Критический ALL-like модельный сигнал. Требуется приоритетная ручная морфологическая проверка.", assigned_to_user_id: null, due_at: iso(-220), completed_at: null, created_at: iso(20) },
  { id: "task-2", case_pk: "case-uuid-7", alert_pk: "alert-2", task_type: "critical_review", priority: "urgent", status: "in_progress", title: "Critical review required — CASE-2026-000007", detail: "Критический модельный сигнал.", assigned_to_user_id: MOCK_USER.id, due_at: iso(-20), completed_at: null, created_at: iso(258) },
  { id: "task-3", case_pk: "case-uuid-2", alert_pk: "alert-3", task_type: "manual_review", priority: "normal", status: "open", title: "Manual review — CASE-2026-000002", detail: "Техническое расхождение стеков.", assigned_to_user_id: null, due_at: iso(-2400), completed_at: null, created_at: iso(46) },
  { id: "task-4", case_pk: "case-uuid-10", alert_pk: "alert-4", task_type: "repeat_smear", priority: "urgent", status: "open", title: "Analysis failed — CASE-2026-000010", detail: "Требуется повторная съёмка мазка.", assigned_to_user_id: null, due_at: iso(-160), completed_at: null, created_at: iso(398) },
  { id: "task-5", case_pk: "case-uuid-9", alert_pk: "alert-5", task_type: "manual_review", priority: "normal", status: "open", title: "Manual review — CASE-2026-000009", detail: "Расхождение по oval-сигналу.", assigned_to_user_id: null, due_at: iso(-2100), completed_at: null, created_at: iso(353) },
];

/* --------------------------------------------------------------- feedback */

export const MOCK_FEEDBACK: FeedbackLabelOut[] = [
  { id: "fb-1", case_pk: "case-uuid-3", analysis_pk: "AN-4B8E", review_pk: "rev-a", cell_id: "CELL-000042", target_task: "detector", reason_code: "detector_false_object", corrected_class: "not_object", comment: "Артефакт окраски, не клетка.", model_prediction: { canonical_type: "RBC", scores: { oval: 0.66 } }, bundle_content_sha256: "aa11bb22cc33", reviewer_user_id: "u-2", reviewer_role: "hematologist", validation_status: "pending_validation", validated_by_user_id: null, validated_at: null, validation_note: null, created_at: iso(120) },
  { id: "fb-2", case_pk: "case-uuid-3", analysis_pk: "AN-4B8E", review_pk: "rev-a", cell_id: "CELL-000088", target_task: "wbc_formula", reason_code: "model_false_positive", corrected_class: "Lymphocyte", comment: "Реактивный лимфоцит, не бласт.", model_prediction: { canonical_type: "WBC", scores: { all: 0.61 } }, bundle_content_sha256: "aa11bb22cc33", reviewer_user_id: "u-2", reviewer_role: "hematologist", validation_status: "pending_validation", validated_by_user_id: null, validated_at: null, validation_note: null, created_at: iso(118) },
  { id: "fb-3", case_pk: "case-uuid-6", analysis_pk: "AN-6E2B", review_pk: "rev-b", cell_id: "CELL-000015", target_task: "rbc_sickle", reason_code: "poor_crop", corrected_class: null, comment: "Кроп обрезан по краю кадра.", model_prediction: { canonical_type: "RBC", scores: { sickle: 0.55 } }, bundle_content_sha256: "dd44ee55ff66", reviewer_user_id: MOCK_USER.id, reviewer_role: "hematologist", validation_status: "pending_validation", validated_by_user_id: null, validated_at: null, validation_note: null, created_at: iso(200) },
  { id: "fb-4", case_pk: "case-uuid-11", analysis_pk: "AN-2C6F", review_pk: "rev-c", cell_id: "CELL-000004", target_task: "wbc_formula", reason_code: "agrees_with_model", corrected_class: "Neutrophil", comment: null, model_prediction: { canonical_type: "WBC", scores: { all: 0.08 } }, bundle_content_sha256: "77aa88bb99cc", reviewer_user_id: "u-3", reviewer_role: "lab_director", validation_status: "accepted", validated_by_user_id: MOCK_USER.id, validated_at: iso(400), validation_note: "Подтверждено вторым специалистом.", created_at: iso(460) },
  { id: "fb-5", case_pk: "case-uuid-12", analysis_pk: "AN-9E3B", review_pk: "rev-d", cell_id: "CELL-000061", target_task: "platelet_adjudication", reason_code: "staining_artefact", corrected_class: null, comment: "Преципитат красителя.", model_prediction: { canonical_type: "Platelets", scores: { reconstruction_mse: 0.031 } }, bundle_content_sha256: "11ff22ee33dd", reviewer_user_id: "u-3", reviewer_role: "lab_director", validation_status: "rejected", validated_by_user_id: MOCK_USER.id, validated_at: iso(480), validation_note: "Непригодный кроп.", created_at: iso(520) },
];

/* ------------------------------------------------------------------ audit */

export const MOCK_AUDIT: AuditEntryOut[] = [
  { id: "a-1", actor_type: "service", actor_id: "worker-01:4812", action: "bundle_published", entity_type: "case_bundle_revision", entity_id: "CASE-2026-000001#1", payload: { consensus_status: "Red", cells: 101, model_runs: 14 }, ip_address: null, created_at: iso(20) },
  { id: "a-2", actor_type: "service", actor_id: "worker-01:4812", action: "alert_raised", entity_type: "alert", entity_id: "alert-1", payload: { severity: "critical", code: "CONSENSUS_RED" }, ip_address: null, created_at: iso(20) },
  { id: "a-3", actor_type: "service", actor_id: "worker-01:4812", action: "task_created", entity_type: "task", entity_id: "task-1", payload: { task_type: "critical_review", priority: "urgent" }, ip_address: null, created_at: iso(20) },
  { id: "a-4", actor_type: "user", actor_id: MOCK_USER.id, action: "case_viewed", entity_type: "case", entity_id: "CASE-2026-000001", payload: null, ip_address: "10.0.14.22", created_at: iso(18) },
  { id: "a-5", actor_type: "user", actor_id: MOCK_USER.id, action: "mfa_verified", entity_type: "user", entity_id: MOCK_USER.id, payload: null, ip_address: "10.0.14.22", created_at: iso(35) },
  { id: "a-6", actor_type: "user", actor_id: MOCK_USER.id, action: "review_submitted", entity_type: "human_review", entity_id: "rev-uuid-1", payload: { decision: "not_confirmed", consensus_status_at_review: "Green", corrected_cell_count: 2 }, ip_address: "10.0.14.22", created_at: iso(60) },
  { id: "a-7", actor_type: "user", actor_id: "u-3", action: "alert_acknowledged", entity_type: "alert", entity_id: "alert-2", payload: { code: "CONSENSUS_RED" }, ip_address: "10.0.14.9", created_at: iso(240) },
  { id: "a-8", actor_type: "service", actor_id: "worker-01:4812", action: "analysis_failed", entity_type: "analysis", entity_id: "AN-0B7E", payload: { error: "Twin Brain failed: both brains produced no usable result", attempt: 3 }, ip_address: null, created_at: iso(398) },
];

/* ------------------------------------------- MOCK ONLY — no backend route */

// Same shape as GET /api/analytics/lab-radar. Anything the endpoint cannot
// derive is null here too, so mock mode never shows a figure the real system
// would leave blank.
export const MOCK_RADAR = {
  window_days: 14,
  total_cases: 285,
  graded_cases: 285,
  by_microscope: [
    { microscope: "MIC-01", cases: 128, unreadable_crops: 4, discordance_pct: 6.2, red_pct: 4.7, graded_cases: 128 },
    { microscope: "MIC-02", cases: 96, unreadable_crops: 9, discordance_pct: 7.9, red_pct: 6.2, graded_cases: 96 },
    { microscope: "MIC-03", cases: 61, unreadable_crops: 34, discordance_pct: 14.3, red_pct: 9.8, graded_cases: 61 },
  ],
  daily: Array.from({ length: 14 }, (_, i) => ({
    day: `${i + 1}.07`,
    cases: 16 + (i % 5),
    red: 1 + (i % 3),
    yellow: 3 + (i % 4),
    green: 11 + (i % 3),
    unreadable_crops: 3 + (i % 4),
  })),
  review_latency: Array.from({ length: 14 }, (_, i) => ({
    day: `${i + 1}.07`,
    critical_minutes: 42 + Math.round(Math.sin(i / 2) * 14),
    standard_minutes: 310 + Math.round(Math.cos(i / 2) * 70),
  })),
  // Demo figures, illustrative only: no pilot has produced real ones yet.
  review_agreement: [
    { status: "Red" as ConsensusStatus, reviewed: 9, confirmed: 7, not_confirmed: 1, insufficient_material: 1, technical_failure: 0, confirm_rate: 0.875, confirm_interval: [0.529, 0.978] as [number, number] },
    { status: "Yellow" as ConsensusStatus, reviewed: 22, confirmed: 9, not_confirmed: 11, insufficient_material: 2, technical_failure: 0, confirm_rate: 0.45, confirm_interval: [0.258, 0.658] as [number, number] },
    { status: "Green" as ConsensusStatus, reviewed: 18, confirmed: 1, not_confirmed: 16, insufficient_material: 0, technical_failure: 1, confirm_rate: 0.0588, confirm_interval: [0.0105, 0.27] as [number, number] },
  ],
  rejection_reasons: [
    { reason: "staining_artefact", count: 11 },
    { reason: "model_false_positive", count: 9 },
    { reason: "cell_overlapped", count: 5 },
    { reason: "poor_crop", count: 3 },
  ],
  // Demo only, matching MIC-03's figures above; same wording as services/drift.py.
  drift: [
    {
      scope_type: "microscope" as const, scope: "MIC-03", metric: "unreadable" as const,
      recent_events: 9, recent_cases: 22, baseline_events: 6, baseline_cases: 71,
      recent_rate: 0.4091, baseline_rate: 0.0845, upper_limit: 0.2626,
      message: "Нечитаемые клетки, прибор MIC-03: 41% за 7 дней (9 из 22) против 8% за 28 дней до этого. Проверьте толщину мазка, фокус и чистоту оптики.",
    },
  ],
};

// Same shape as GET /api/analytics/patient-timeline.
export const MOCK_TIMELINE = {
  pseudonym: "PT-2D7A",
  available: ["PT-2D7A", "PT-7F19"],
  points: [
    // Imported from the laboratory (Stage 8): measured numbers, no smear. It
    // sits before the first case to exercise the merged ordering, and carries
    // no status or cell shares because nothing was analysed.
    { case_id: null, kind: "prior_study" as const, source: "ЛИС", date: "2026-02-03T09:00:00Z", hb: 121, mcv: 82, wbc: 6.6, plt: 201, oval_pct: null, all_like: null, status: null },
    { case_id: "CASE-2026-000041", date: "2026-04-12T09:00:00Z", hb: 114, mcv: 79, wbc: 6.5, plt: 205, oval_pct: 2.0, all_like: 0, status: "Green" as ConsensusStatus },
    { case_id: "CASE-2026-000062", date: "2026-05-28T09:00:00Z", hb: 108, mcv: 77, wbc: 6.4, plt: 212, oval_pct: 4.5, all_like: 0, status: "Green" as ConsensusStatus },
    { case_id: "CASE-2026-000088", date: "2026-06-19T09:00:00Z", hb: 101, mcv: 74, wbc: 6.3, plt: 210, oval_pct: 8.0, all_like: 0, status: "Yellow" as ConsensusStatus },
    { case_id: "CASE-2026-000119", date: "2026-07-10T09:00:00Z", hb: 96, mcv: 72, wbc: 6.2, plt: 218, oval_pct: 11.2, all_like: 1, status: "Yellow" as ConsensusStatus },
    { case_id: "CASE-2026-000001", date: "2026-07-28T09:00:00Z", hb: 92, mcv: 71, wbc: 6.1, plt: 220, oval_pct: 14.2, all_like: 3, status: "Red" as ConsensusStatus },
  ],
};

/** Demo operations panel: the shape the server returns, with plausible figures. */
export const MOCK_OPS = {
  generated_at: "2026-07-28T10:00:00Z",
  window_hours: 24,
  queue_ok: true,
  queue_depth: 1,
  analyses_by_state: { queued: 1, running_inference: 0, building_bundle: 0, completed: 41, failed: 2 },
  completed_in_window: 9,
  failed_in_window: 1,
  failure_rate: 0.1,
  run_time: { count: 9, median_seconds: 74, p95_seconds: 131, max_seconds: 140 },
  queue_wait: { count: 9, median_seconds: 6, p95_seconds: 22, max_seconds: 25 },
  stuck_running: 0,
  queued_over_30_min: 0,
  recent_failures: [
    {
      analysis_id: "demo-failed-1",
      case_id: "CASE-2026-000007",
      finished_at: "2026-07-28T08:12:00Z",
      attempts: 3,
      error: "Source image could not be decoded (truncated PNG).",
    },
  ],
  disk: { total_gb: 476, free_gb: 175, free_fraction: 0.37, low: false },
};

export const MOCK_HEALTH = {
  status: "ok",
  database: true,
  redis: true,
  object_storage: true,
  queue_depth: 1,
  version: "0.1.0",
};

/* ------------------------------------------------------------------ scans */

/**
 * Demo multi-field scan: four fields of one slide, each an ordinary demo case.
 * One Yellow field makes the whole scan Yellow — the same rule the server
 * applies (services/scans.py). The pooled formula uses the Precision Engine.
 */
export function mockScan(scanId: string): ScanOut {
  const fieldCases = ["CASE-2026-000006", "CASE-2026-000008", "CASE-2026-000009", "CASE-2026-000011"];
  const fields = fieldCases.map((caseId, i) => {
    const c = MOCK_CASES.find((x) => x.case_id === caseId)!;
    return {
      field_index: i,
      case_id: caseId,
      lifecycle_status: c.lifecycle_status,
      consensus_status: c.consensus_status,
      cell_counts: { RBC: 140 + 7 * i, WBC: 24 + i, Platelets: 9 + i },
      stage_xyz_steps: [4000 + 288 * i, 4000, 3000 + 4 * i] as [number, number, number],
    };
  });
  const counts: Record<string, number> = { Neutrophil: 58, Lymphocyte: 31, Monocyte: 6, Eosinophil: 4, Basophil: 1 };
  const denominator = Object.values(counts).reduce((a, b) => a + b, 0);
  const classes: PooledFormulaRow[] = Object.entries(counts).map(([name, k]) => {
    const interval = wilsonInterval(k, denominator);
    return {
      class: name,
      count: k,
      denominator,
      share: k / denominator,
      interval,
      half_width: halfWidth(interval),
      status: halfWidth(interval) <= 0.05 ? "adequate" : "wide",
    };
  });
  const needed = Math.max(...classes.map((r) => requiredSampleSize(r.share ?? 0.5, 0.05)));
  return {
    scan_id: scanId,
    sample_id: "LAB-2026-00131",
    patient_pseudonym: "PT-2C6F",
    microscope_id: "MIC-01",
    device_id: "DECK-DEMO",
    created_at: iso(42),
    closed_at: iso(38),
    status: "Yellow",
    status_final: true,
    provisional_status: "Yellow",
    reasons: ["Yellow в полях 2."],
    fields,
    pooled_wbc_formula: {
      denominator,
      classes,
      status: classes.some((r) => r.status !== "adequate") ? "wide" : "adequate",
      cells_needed_for_target: needed,
      fields_pooled: 4,
      wbc_detected: 102,
      excluded_all_like_count: 0,
      wbc_per_field: 26,
      additional_fields_for_target: Math.ceil(Math.max(0, needed - denominator) / 26),
    },
    rules:
      "Red любого поля сохраняется для всего скана; поле без результата не даёт скану стать Green; Green — только если все поля Green. Статус считается из запечатанных результатов полей при каждом чтении.",
    research_only_notice: RESEARCH_ONLY_NOTICE_TEXT,
  };
}

const RESEARCH_ONLY_NOTICE_TEXT =
  "Research / clinical decision support use only. Статус — это приоритет рабочего процесса, выведенный из модельных сигналов, а не диагноз. Финальная интерпретация остаётся за квалифицированным врачом.";
