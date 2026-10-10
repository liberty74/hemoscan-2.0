/**
 * Mirrors the real FastAPI contract from `src/hemoscan_backend/schemas.py`.
 * Enum values are the exact strings the backend serialises — not
 * approximations — so switching VITE_USE_MOCKS off requires no code changes.
 */

export type ConsensusStatus = "Green" | "Yellow" | "Red" | "NoResult";

export type CaseLifecycle =
  | "created"
  | "analyzing"
  | "ready_for_review"
  | "under_review"
  | "closed"
  | "failed";

export type AnalysisState =
  | "queued"
  | "running_inference"
  | "building_bundle"
  | "completed"
  | "failed";

export type UserRole =
  | "lab_tech"
  | "hematologist"
  | "lab_director"
  | "ml_engineer"
  | "admin"
  | "auditor";

export type RetentionState = "active" | "purged";

export type ReviewDecision =
  | "confirmed_for_further_review"
  | "not_confirmed"
  | "insufficient_material"
  | "technical_failure";

export type ReviewReasonCode =
  | "cell_overlapped"
  | "poor_crop"
  | "detector_false_object"
  | "model_false_positive"
  | "model_false_negative"
  | "insufficient_material"
  | "staining_artefact"
  | "agrees_with_model"
  | "other";

export type AlertSeverity = "critical" | "warning";
export type AlertStatus = "open" | "acknowledged" | "resolved";

export type TaskType =
  | "critical_review"
  | "manual_review"
  | "repeat_smear"
  | "quality_check";
export type TaskStatus = "open" | "in_progress" | "done" | "cancelled";
export type TaskPriority = "urgent" | "normal" | "low";

export type FeedbackValidationStatus =
  | "pending_validation"
  | "accepted"
  | "rejected";

export type FeedbackTargetTask =
  | "detector"
  | "rbc_sickle"
  | "rbc_oval"
  | "wbc_leukemia"
  | "wbc_formula"
  | "platelet_adjudication";

export type ModelCandidateStatus =
  | "registered"
  | "independent_test_passed"
  | "shadow_running"
  | "shadow_passed"
  | "release_approved"
  | "rejected";

export type MfaChallenge = "complete" | "code_required" | "enrollment_required";

// --- Auth ---

export interface TokenPair {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in_seconds: number;
}

export interface LoginResponse {
  mfa: MfaChallenge;
  mfa_token: string | null;
  tokens: TokenPair | null;
  detail: string | null;
}

export interface MfaEnrollResponse {
  secret: string;
  provisioning_uri: string;
  recovery_codes: string[];
  detail: string;
  /** A replacement challenge token when the reset changed which step applies. */
  mfa_token?: string | null;
}

export interface UserOut {
  id: string;
  email: string;
  full_name: string;
  role: UserRole;
  organization_id: string;
  is_active: boolean;
  permissions: string[];
  mfa_enabled: boolean;
  mfa_required: boolean;
}

// --- Cases ---

export interface CbcContext {
  hb: number | null;
  mcv: number | null;
  mch: number | null;
  wbc: number | null;
  plt: number | null;
}

export interface CaseSummary {
  id: string;
  case_id: string;
  sample_id: string;
  patient_pseudonym: string;
  microscope_id: string;
  lifecycle_status: CaseLifecycle;
  consensus_status: ConsensusStatus | null;
  manual_review_required: boolean;
  retention_state: RetentionState;
  created_at: string;
  updated_at: string;
}

export interface AnalysisOut {
  id: string;
  state: AnalysisState;
  consensus_status: ConsensusStatus | null;
  decision_quality: string | null;
  technical_agreement: string | null;
  manual_review_required: boolean | null;
  pytorch_state: string | null;
  keras_state: string | null;
  model_registry_sha256: string | null;
  analysis_fingerprint_sha256: string | null;
  attempts: number;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface BundleRevisionOut {
  id: string;
  revision: number;
  consensus_status: ConsensusStatus;
  bundle_content_sha256: string;
  previous_bundle_sha256: string | null;
  created_at: string;
}

export interface ReviewOut {
  id: string;
  reviewer_user_id: string;
  reviewer_role: UserRole;
  decision: ReviewDecision;
  reason_code: ReviewReasonCode;
  comment: string | null;
  reviewed_cell_ids: string[] | null;
  consensus_status_at_review: ConsensusStatus;
  bundle_content_sha256: string;
  created_at: string;
}

export interface CaseDetail extends CaseSummary {
  stain: string | null;
  magnification: string | null;
  source_image_sha256: string;
  /** CyberDeck acquisition passport (plan §2.2); absent for manual uploads. */
  acquisition?: AcquisitionPassport | null;
  /** The multi-field scan this case is a field of. */
  scan_id?: string | null;
  field_index?: number | null;
  cbc: CbcContext;
  analyses: AnalysisOut[];
  bundle_revisions: BundleRevisionOut[];
  reviews: ReviewOut[];
  research_only_notice: string;
}

export interface AcquisitionPassport {
  schema_version: string;
  device_id: string;
  captured_at: string | null;
  frame_sha256: string;
  sharpness: number;
  focus_score: number | null;
  field: { row: number; col: number; stage_xyz_steps: [number, number, number] };
  calibration: { um_per_px: number; steps_per_um_x: number; steps_per_um_y: number };
  scan: {
    scan_id: string;
    status: string;
    fields_captured: number;
    fields_accepted: number;
    wbc_counted: number | null;
    wbc_target: number | null;
  };
}

export interface ScanFieldOut {
  field_index: number;
  case_id: string;
  lifecycle_status: string;
  consensus_status: ConsensusStatus | null;
  cell_counts: Record<string, number> | null;
  stage_xyz_steps: [number, number, number] | null;
}

export interface PooledFormulaRow {
  class: string;
  count: number;
  denominator: number;
  share: number | null;
  interval: [number, number];
  half_width: number;
  status: "adequate" | "wide" | "insufficient";
}

/** A multi-field scan: computed from the fields' sealed results on every read. */
export interface ScanOut {
  scan_id: string;
  sample_id: string;
  patient_pseudonym: string;
  microscope_id: string;
  device_id: string | null;
  created_at: string;
  closed_at: string | null;
  status: ConsensusStatus | null;
  status_final: boolean;
  provisional_status: ConsensusStatus | null;
  reasons: string[];
  fields: ScanFieldOut[];
  pooled_wbc_formula: {
    denominator: number;
    classes: PooledFormulaRow[];
    status: string;
    cells_needed_for_target: number;
    fields_pooled: number;
    wbc_detected: number;
    excluded_all_like_count: number;
    wbc_per_field: number;
    additional_fields_for_target: number | null;
  };
  rules: string;
  research_only_notice: string;
}

export interface CaseListOut {
  items: CaseSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface CellCorrection {
  cell_id: string;
  target_task: FeedbackTargetTask;
  reason_code: ReviewReasonCode;
  corrected_class?: string | null;
  comment?: string | null;
}

export interface SubmitReviewRequest {
  analysis_id: string;
  decision: ReviewDecision;
  reason_code: ReviewReasonCode;
  comment?: string | null;
  reviewed_cell_ids?: string[] | null;
  cell_corrections?: CellCorrection[] | null;
  close_case: boolean;
}

// --- Case Bundle (the sealed evidence document) ---

export interface BundleArtifact {
  artifact_id: string;
  kind: string;
  relative_path: string;
  media_type: string;
  sha256: string;
  size_bytes: number;
}

export interface ExpertAssessment {
  evidence_id: string;
  model_run_id: string;
  brain_id: string;
  expert_role: string;
  state: string;
  scores: Record<string, number>;
  thresholds: Record<string, number>;
  decision: string;
  accepted_label?: string | null;
  /** Set on anemia patch assessments only: did this brain flag the patch. */
  candidate?: boolean | null;
}

export interface SimilarReferenceCell {
  reference_id: string;
  label: string;
  similarity: number;
}

/** HemoAtlas: the cell compared with the atlas of confirmed cells (plan 15.1): hints, never a status. */
export interface ReferenceSimilarity {
  model_id: string;
  version: string;
  novelty: number;
  threshold: number | null;
  unknown_object: boolean | null;
  atlas_class: string | null;
  second_opinion_differs: boolean | null;
  similar: SimilarReferenceCell[];
}

export interface CellAnalysis {
  cell_id: string;
  display_id: string;
  canonical_type: "RBC" | "WBC" | "Platelets";
  canonical_bbox_xyxy: [number, number, number, number];
  crop_artifact_id: string;
  expert_assessments: ExpertAssessment[];
  fused_cell_status: string;
  review_required: boolean;
  reason_codes: string[];
  reference_similarity?: ReferenceSimilarity | null;
}

export interface ConsensusReason {
  reason_id: string;
  code: string;
  severity: string;
  message: string;
  evidence_refs: string[];
}

export interface ModelRun {
  model_run_id: string;
  brain_id: string;
  expert_role: string;
  model_id: string;
  model_number: number;
  model_version: string;
  framework: string;
  checkpoint_sha256: string;
  state: string;
  device: string;
  thresholds: Record<string, number>;
}

export interface CaseBundle {
  schema_version: string;
  bundle_revision: number;
  case_id: string;
  sample_id: string;
  patient_pseudonym: string;
  analysis_id: string;
  created_at: string;
  lifecycle_status: string;
  research_only: boolean;
  artifacts: BundleArtifact[];
  model_runs: ModelRun[];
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
  integrity: { bundle_content_sha256: string };
}

/**
 * One 128x128 grid patch scored by both anemia experts.
 *
 * A patch carries its two brains the same way a cell does — as entries in
 * `expert_assessments` keyed by `brain_id` — not as `pytorch` / `keras`
 * objects. This type once claimed otherwise, which was invisible against the
 * mocks and threw on the first real bundle.
 */
export interface AnemiaPatch {
  patch_id: string;
  display_id: string;
  bbox_xyxy: [number, number, number, number];
  expert_assessments: ExpertAssessment[];
  fused_status: string;
  review_required: boolean;
  safety_union_candidate: boolean;
  disagreement_codes: string[];
  related_cell_ids: string[];
}

/** Did one brain flag this patch as an anemia candidate. */
export function patchCandidate(
  patch: AnemiaPatch,
  brain: "pytorch_brain" | "keras_brain",
): boolean {
  // Optional chaining on purpose: a patch without assessments is "not flagged",
  // never a reason to take the whole case screen down.
  return (
    patch.expert_assessments?.find((a) => a.brain_id === brain)?.candidate === true
  );
}

// --- Workflow ---

export interface AlertOut {
  id: string;
  case_pk: string;
  analysis_pk: string;
  severity: AlertSeverity;
  code: string;
  message: string;
  consensus_status: ConsensusStatus;
  status: AlertStatus;
  evidence: Record<string, unknown> | null;
  acknowledged_by_user_id: string | null;
  acknowledged_at: string | null;
  resolved_by_user_id: string | null;
  resolved_at: string | null;
  created_at: string;
}

export interface AlertListOut {
  items: AlertOut[];
  total: number;
  open_critical: number;
}

export type AlertTimelineKind = "raised" | "notified" | "notify_failed" | "acknowledged" | "resolved";

export interface AlertTimelineEvent {
  at: string;
  kind: AlertTimelineKind;
  level: number | null;
  channel: string | null;
  recipient: string | null;
  actor: string | null;
  detail: string | null;
}

/** Who was told, when, and how long until a person looked (plan §8). */
export interface AlertTimelineOut {
  alert_id: string;
  status: AlertStatus;
  events: AlertTimelineEvent[];
  minutes_to_first_notice: number | null;
  minutes_to_acknowledge: number | null;
  minutes_to_resolve: number | null;
}

export interface TaskOut {
  id: string;
  case_pk: string;
  alert_pk: string | null;
  task_type: TaskType;
  priority: TaskPriority;
  status: TaskStatus;
  title: string;
  detail: string | null;
  assigned_to_user_id: string | null;
  due_at: string | null;
  completed_at: string | null;
  created_at: string;
}

export interface TaskListOut {
  items: TaskOut[];
  total: number;
}

// --- Active Learning ---

export interface FeedbackLabelOut {
  id: string;
  case_pk: string;
  analysis_pk: string;
  review_pk: string;
  cell_id: string;
  target_task: FeedbackTargetTask | null;
  source_case_id?: string | null;
  bundle_revision?: number | null;
  crop_artifact_id?: string | null;
  canonical_type?: string | null;
  canonical_bbox_xyxy?: number[] | null;
  reason_code: ReviewReasonCode;
  corrected_class: string | null;
  comment: string | null;
  model_prediction: Record<string, unknown> | null;
  bundle_content_sha256: string;
  reviewer_user_id: string;
  reviewer_role: UserRole;
  validation_status: FeedbackValidationStatus;
  validated_by_user_id: string | null;
  validated_at: string | null;
  validation_note: string | null;
  created_at: string;
}

export interface FeedbackListOut {
  items: FeedbackLabelOut[];
  total: number;
  pending_validation: number;
}

export interface CreateGoldenDatasetRequest {
  target_task: FeedbackTargetTask;
  data_use_basis:
    | "public_dataset"
    | "synthetic"
    | "deidentified_with_permission"
    | "internal_research_approval";
  license_reference: string;
  deidentified_attested: true;
  data_use_attested: true;
  note?: string | null;
}

export interface GoldenDatasetVersionOut {
  id: string;
  dataset_id: string;
  target_task: FeedbackTargetTask;
  version_number: number;
  parent_version_pk: string | null;
  ontology_version: string;
  item_count: number;
  patient_group_count: number;
  split_counts: Record<string, number>;
  class_counts: Record<string, number>;
  data_use_basis: string;
  license_reference: string;
  deidentified_attested: boolean;
  data_use_attested: boolean;
  note: string | null;
  manifest_sha256: string;
  created_by_user_id: string;
  created_at: string;
}

export interface GoldenDatasetVersionListOut {
  items: GoldenDatasetVersionOut[];
  total: number;
}

export interface RegisterModelCandidateRequest {
  model_id: string;
  candidate_version: string;
  framework: string;
  stack: "pytorch" | "keras";
  dataset_version_id: string;
  checkpoint_sha256: string;
  training_config_sha256: string;
  locked_test_set_sha256: string;
  training_metrics: Record<string, number | string | boolean | null>;
  independent_test_metrics: Record<string, number | string | boolean | null>;
  note?: string | null;
}

export interface ModelCandidateOut {
  id: string;
  candidate_id: string;
  model_id: string;
  base_model_version: string;
  base_checkpoint_sha256: string;
  base_registry_sha256: string;
  candidate_version: string;
  framework: string;
  stack: string;
  dataset_version_pk: string;
  checkpoint_sha256: string;
  training_config_sha256: string;
  locked_test_set_sha256: string;
  training_metrics: Record<string, unknown>;
  independent_test_metrics: Record<string, unknown>;
  note: string | null;
  status: ModelCandidateStatus;
  created_by_user_id: string;
  status_updated_by_user_id: string;
  created_at: string;
  updated_at: string;
}

export interface ModelCandidateListOut {
  items: ModelCandidateOut[];
  total: number;
}

// --- Audit ---

export interface AuditEntryOut {
  id: string;
  actor_type: string;
  actor_id: string;
  action: string;
  entity_type: string;
  entity_id: string;
  payload: Record<string, unknown> | null;
  ip_address: string | null;
  created_at: string;
}

export interface AuditListOut {
  items: AuditEntryOut[];
  total: number;
  limit: number;
  offset: number;
}

export interface HealthOut {
  status: string;
  database: boolean;
  redis: boolean;
  object_storage: boolean;
  queue_depth: number | null;
  version: string;
}

/** Operations panel (GET /api/ops/metrics): figures from analysis rows and the disk. */
export interface OpsDuration {
  count: number;
  median_seconds: number | null;
  p95_seconds: number | null;
  max_seconds: number | null;
}

export interface OpsMetricsOut {
  generated_at: string;
  window_hours: number;
  queue_ok: boolean;
  queue_depth: number | null;
  analyses_by_state: Record<string, number>;
  completed_in_window: number;
  failed_in_window: number;
  failure_rate: number | null;
  run_time: OpsDuration;
  queue_wait: OpsDuration;
  stuck_running: number;
  queued_over_30_min: number;
  recent_failures: { analysis_id: string; case_id: string; finished_at: string | null; attempts: number; error: string }[];
  disk: { total_gb: number; free_gb: number; free_fraction: number; low: boolean };
}

// --- Analytics (real aggregates; a null field means the lab has no such fact) ---

export interface MicroscopeRow {
  microscope: string;
  cases: number;
  unreadable_crops: number;
  discordance_pct: number;
  red_pct: number;
  graded_cases: number;
}

export interface LabRadarDay {
  day: string;
  cases: number;
  red: number;
  yellow: number;
  green: number;
  unreadable_crops: number;
}

export interface LabRadarLatency {
  day: string;
  critical_minutes: number | null;
  standard_minutes: number | null;
}

/** Physician decision against the consensus colour (pilot metric). */
export interface AgreementRow {
  status: ConsensusStatus;
  reviewed: number;
  confirmed: number;
  not_confirmed: number;
  insufficient_material: number;
  technical_failure: number;
  /** confirmed / (confirmed + not_confirmed); null if nothing was decided. */
  confirm_rate: number | null;
  /** 95 % Wilson interval, fractions. */
  confirm_interval: [number, number] | null;
}

export interface LabRadarOut {
  window_days: number;
  total_cases: number;
  graded_cases: number;
  by_microscope: MicroscopeRow[];
  daily: LabRadarDay[];
  review_latency: LabRadarLatency[];
  review_agreement?: AgreementRow[];
  rejection_reasons?: { reason: string; count: number }[];
  /** Plan §11: last 7 days against the 28 before, per microscope and operator. */
  drift?: DriftAlarmRow[];
}

export interface DriftAlarmRow {
  scope_type: "microscope" | "operator";
  scope: string;
  metric: "no_result" | "discordant" | "unreadable";
  recent_events: number;
  recent_cases: number;
  baseline_events: number;
  baseline_cases: number;
  recent_rate: number;
  baseline_rate: number;
  upper_limit: number;
  message: string;
}

/**
 * One point on a patient's history.
 *
 * Two kinds share this shape, and telling them apart matters clinically. A
 * `case` is a smear HemoScan analysed — it has a consensus colour and an
 * evidence chain behind every figure. A `prior_study` is a laboratory result
 * imported from CSV: measured numbers and nothing else, with no case to open,
 * no status and no cell shares, because no smear was ever examined.
 */
export interface TimelinePoint {
  /** Null for an imported result: there is no case to open. */
  case_id: string | null;
  kind?: "case" | "prior_study";
  date: string;
  status: ConsensusStatus | null;
  hb: number | null;
  mcv: number | null;
  wbc: number | null;
  plt: number | null;
  oval_pct: number | null;
  all_like: number | null;
  /** Where an imported result came from — an analyser, a LIS, an archive. */
  source?: string | null;
}

export interface PatientTimelineOut {
  pseudonym: string | null;
  available: string[];
  points: TimelinePoint[];
}

// --- Virtual council (Stage 6) ---

/**
 * One fact an opinion rests on.
 *
 * `value` and `source` are filled in by the server from the fact sheet, never
 * by the model — so the figure shown is the one the Twin Brain produced, and
 * `source` is a path that genuinely resolves inside the Case Bundle.
 */
export interface CouncilEvidence {
  fact_id: string;
  label: string;
  value: string;
  /** Path into the Case Bundle, for following the Evidence Chain. */
  source: string;
  /** The agent's own words on why this fact matters. */
  note: string;
}

/**
 * How serious an agent judged its own domain to be.
 *
 * Deliberately not the Green/Yellow/Red vocabulary: that belongs to the
 * Consensus Engine, and an agent has no standing to restate it. A platelet
 * agent may report `info` on a case the engine called Red.
 * `unknown` means the model did not answer, not that nothing was found.
 */
export type OpinionSeverity = "info" | "attention" | "critical" | "unknown";
export type OpinionConfidence = "limited" | "moderate" | "high";

/**
 * One agent's opinion.
 *
 * The Stage 7 fields are optional on purpose. A council run is stored verbatim
 * as the runner produced it — that is what makes it an audit record — so runs
 * recorded before those fields existed will never have them, and rewriting
 * history to tidy the shape would falsify what was actually validated. Marking
 * them optional puts the compiler in charge of remembering that at every
 * access site.
 */
export interface CouncilOpinion {
  agent: string;
  title: string;
  summary: string;
  severity?: OpinionSeverity;
  confidence?: OpinionConfidence;
  findings: string[];
  limitations: string[];
  /** Workflow steps for a human. Never treatment. */
  recommended_human_review?: string[];
  evidence?: CouncilEvidence[];
  cited_facts: string[];
  model: string;
  /** Failed a safety check: kept for review, excluded from the report. */
  rejected: boolean;
}

export interface CouncilSafetyFinding {
  code: string;
  severity: "blocking" | "warning";
  agent: string;
  message: string;
}

export interface CouncilReport {
  short_report: string;
  detailed_report: string;
  key_findings: string[];
  limitations: string[];
  recommended_next_steps: string[];
}

export interface CouncilResult {
  case_id: string;
  bundle_sha256: string;
  model: string;
  plan: { plan: Record<string, boolean>; rationale: Record<string, string> };
  opinions: CouncilOpinion[];
  /**
   * Every field here is optional because a `failed` run never reached the
   * safety pass at all — the runner stores it with `safety` left empty, and
   * that record is still persisted and listed. Treating the verdict as always
   * present is what made a failed run crash the whole screen.
   */
  safety: {
    passed?: boolean;
    reviewer_note?: string;
    /** Agents whose opinion was thrown out before the report was written. */
    rejected?: string[];
    /** False when the reviewer could not be read: one safety layer is absent. */
    reviewer_available?: boolean;
    findings?: CouncilSafetyFinding[];
  };
  /** Null whenever the run was blocked — a rejected opinion never becomes a report. */
  report: CouncilReport | null;
  status: "completed" | "blocked" | "failed";
  error: string | null;
  usage: {
    input_tokens: number;
    output_tokens: number;
    by_model: {
      model: string;
      provider: string;
      input_tokens: number;
      output_tokens: number;
    }[];
    /** List-price estimate. The invoice is the provider's, not this. */
    estimated_usd: number | null;
  };
  duration_seconds: number;
  research_only_notice: string;
}

export interface CouncilRunOut {
  id: string;
  case_pk: string;
  bundle_sha256: string;
  model: string;
  status: "completed" | "blocked" | "failed";
  result: CouncilResult;
  input_tokens: number;
  output_tokens: number;
  error_message: string | null;
  created_at: string;
  /** The case has been re-analysed since; this opinion describes an older bundle. */
  stale: boolean;
}

// --- Laboratory CSV imports (Stage 8) ---

/** One problem, addressed as the operator's spreadsheet numbers it. */
export interface ImportRowError {
  /** Counted as Excel does: the header is row 1, so data starts at 2. */
  row: number;
  column: string;
  message: string;
}

export interface ImportReport {
  kind: "cbc" | "prior_studies";
  total_rows: number;
  accepted_rows: number;
  /** Cases updated, or prior studies created. */
  affected: number;
  /** Rows already present. Not an error — re-uploading an export is routine. */
  duplicates: number;
  /** False for a dry run: the file was read and nothing was written. */
  applied: boolean;
  ok: boolean;
  errors: ImportRowError[];
  /** Header columns we do not use. Shown because a misspelled `hb` looks the same. */
  ignored_columns: string[];
}

export interface AskFinding {
  code: string;
  severity: "blocking" | "warning";
  message: string;
}

export interface AskAnswerOut {
  question: string;
  /** False when the bundle simply lacks what was asked — a correct answer. */
  answerable: boolean;
  answer: string;
  cited_facts: string[];
  /** Fact rows behind the answer, materialised server-side. */
  evidence: CouncilEvidence[];
  limitations: string[];
  /** True when a safety check rejected it; `answer` is then empty by design. */
  blocked: boolean;
  findings: AskFinding[];
  model: string;
  usage: { input_tokens: number; output_tokens: number };
  research_only_notice: string;
}

// --- HemoScan LIVE (research module, 2.0) ---

export interface LiveVideoCheck {
  code: string;
  value: number;
  warn: number;
  fail: number;
  direction: "below" | "above";
  status: "ok" | "warn" | "fail";
  message: string;
}

export interface LiveVideoQuality {
  verdict: "good" | "usable" | "retake";
  summary: string;
  checks: LiveVideoCheck[];
  policy_version: string;
  policy_status: string;
}

export interface LiveAnalysisOut {
  schema_version: string;
  frames: number;
  fps: number;
  duration_s: number;
  um_per_px: number | null;
  centerline: { source: "automatic" | "operator"; length_px: number; points: [number, number][] };
  velocity: {
    px_per_frame: number;
    um_per_s: number | null;
    direction_along_path: "forward" | "reverse";
    segments: { from_px: number; to_px: number; px_per_frame: number; um_per_s: number | null; sharpness: number }[];
    timeline: { t_s: number; px_per_frame: number; um_per_s: number | null }[];
    sharpness: number;
  };
  events: { count: number; per_minute: number; gate_index: number; frames: number[] };
  quality: {
    max_stabilisation_shift_px: number;
    flow_signal_sharpness: number;
    reliable: boolean;
    /** Plan §7.4: is the clip itself good enough to measure? */
    video?: LiveVideoQuality;
  };
  decoded: { frames: number; width_px: number; height_px: number; downscale_factor: number; fps_source: string };
  images: { kymograph_png_base64: string; overlay_png_base64: string };
  limitations: string[];
  research_only_notice: string;
}

/* ---------------------------------------------------------------- academy */

export interface AcademySource {
  title: string;
  citation: string;
  license: string;
}

export interface AcademyLevels {
  levels: { level: number; cells: string[]; items: number }[];
  sources: Record<string, AcademySource>;
}

/** A cell to name. The label is not here: it comes back with the answer. */
export interface AcademyQuestion {
  item_id: string;
  level: number;
  cells: string[];
}

export interface AcademyAnswer {
  correct: boolean;
  cell: string;
  answer: string;
  subtype: string | null;
  source: string;
}

export interface AcademyCellScore {
  cell: string;
  attempts: number;
  correct: number;
}

export interface AcademyConfusion {
  cell: string;
  answer: string;
  count: number;
}

export interface AcademyStats {
  attempts: number;
  correct: number;
  recent_attempts: number;
  recent_correct: number;
  by_cell: AcademyCellScore[];
  confusions: AcademyConfusion[];
}

export interface AcademyTeam {
  people: {
    user_id: string;
    full_name: string;
    role: string;
    attempts: number;
    correct: number;
    last_at: string;
    weakest_cell: string | null;
  }[];
  by_cell: AcademyCellScore[];
  confusions: AcademyConfusion[];
}
