import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Check,
  Database,
  Download,
  GitBranch,
  ShieldCheck,
  X,
} from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Page } from "../components/layout/AppShell";
import {
  Button,
  Card,
  Chip,
  Empty,
  Label,
  Loading,
  Notice,
  SectionTitle,
  Table,
  Td,
  Th,
  inputClass,
} from "../components/ui";
import { api, ApiError } from "../lib/api";
import { absolute } from "../lib/format";
import type {
  FeedbackLabelOut,
  FeedbackTargetTask,
  FeedbackValidationStatus,
  ModelCandidateOut,
  ModelCandidateStatus,
} from "../lib/types";
import { useArtifactUrl } from "../lib/useArtifact";
import { useSession } from "../store/session";

const FILTERS: { value: FeedbackValidationStatus | "all"; label: string }[] = [
  { value: "pending_validation", label: "Ждут валидации" },
  { value: "accepted", label: "Приняты" },
  { value: "rejected", label: "Отклонены" },
  { value: "all", label: "Все" },
];

const REASON_LABEL: Record<string, string> = {
  cell_overlapped: "клетка перекрыта",
  poor_crop: "некачественный кроп",
  detector_false_object: "YOLO выделила не клетку",
  model_false_positive: "ложноположительное срабатывание",
  model_false_negative: "ложноотрицательное срабатывание",
  insufficient_material: "недостаточно материала",
  staining_artefact: "артефакт окраски",
  agrees_with_model: "согласен с моделью",
  other: "другое",
};

const TASK_LABEL: Record<FeedbackTargetTask, string> = {
  detector: "YOLO / тип объекта",
  rbc_sickle: "RBC / серпы",
  rbc_oval: "RBC / овалы",
  wbc_leukemia: "WBC / ALL-like",
  wbc_formula: "WBC / формула",
  platelet_adjudication: "Тромбоциты / AE",
};

const CANDIDATE_STATUS: Record<ModelCandidateStatus, string> = {
  registered: "зарегистрирован",
  independent_test_passed: "independent test пройден",
  shadow_running: "shadow запущен",
  shadow_passed: "shadow пройден",
  release_approved: "controlled release одобрен",
  rejected: "отклонён",
};

const BASE_MODELS: Record<
  FeedbackTargetTask,
  Record<"pytorch" | "keras", { modelId: string; framework: string }>
> = {
  detector: {
    pytorch: {
      modelId: "pt_0_yolo_bccd_detector",
      framework: "pytorch_ultralytics",
    },
    keras: {
      modelId: "keras_8_yolo_saved_model",
      framework: "tensorflow_saved_model",
    },
  },
  rbc_sickle: {
    pytorch: {
      modelId: "pt_1_sickle_mobilenetv3_small",
      framework: "pytorch_torchvision",
    },
    keras: {
      modelId: "keras_9_sickle_mobilenetv3_large",
      framework: "tensorflow_keras",
    },
  },
  rbc_oval: {
    pytorch: {
      modelId: "pt_2_oval_mobilenetv3_small",
      framework: "pytorch_torchvision",
    },
    keras: {
      modelId: "keras_10_oval_mobilenetv3_large",
      framework: "tensorflow_keras",
    },
  },
  wbc_leukemia: {
    pytorch: {
      modelId: "pt_4_leukemia_mobilenetv3_small",
      framework: "pytorch_torchvision",
    },
    keras: {
      modelId: "keras_12_leukemia_densenet121",
      framework: "tensorflow_keras",
    },
  },
  wbc_formula: {
    pytorch: {
      modelId: "pt_5_wbc_formula_mobilenetv3_small",
      framework: "pytorch_torchvision",
    },
    keras: {
      modelId: "keras_13_wbc_formula_mobilenetv3_large",
      framework: "tensorflow_keras",
    },
  },
  platelet_adjudication: {
    pytorch: {
      modelId: "pt_6_platelet_autoencoder",
      framework: "pytorch_custom_autoencoder",
    },
    keras: {
      modelId: "keras_14_platelet_autoencoder",
      framework: "tensorflow_keras",
    },
  },
};

const EMPTY_CROP =
  "data:image/svg+xml;charset=utf-8," +
  encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" width="72" height="72"><rect width="72" height="72" fill="#17191d"/><path d="M20 36h32M36 20v32" stroke="#555b65" stroke-width="1"/></svg>',
  );

type Assessment = {
  brain_id?: string;
  expert_role?: string;
  predicted_label?: string;
  scores?: Record<string, number>;
};

function errorMessage(error: unknown): string {
  return error instanceof ApiError
    ? error.message
    : "Операция не выполнена. Проверьте данные и повторите.";
}

function saveBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

function FeedbackCrop({ label }: { label: FeedbackLabelOut }) {
  const { url, loading, error } = useArtifactUrl(
    label.source_case_id ?? "",
    label.crop_artifact_id ?? undefined,
    EMPTY_CROP,
    label.bundle_revision,
  );
  return (
    <div>
      <img
        src={url}
        alt={`Кроп ${label.cell_id}`}
        className="h-[64px] w-[64px] rounded-md border border-slate-elevated object-cover"
      />
      {(loading || error) && (
        <div className="mt-1 max-w-[72px] text-[9px] leading-tight text-smoke">
          {loading ? "загрузка…" : "кроп недоступен"}
        </div>
      )}
    </div>
  );
}

function evidenceLines(label: FeedbackLabelOut): string[] {
  const prediction = label.model_prediction as
    | { expert_assessments?: Assessment[]; scores?: Record<string, number> }
    | null;
  const assessments = prediction?.expert_assessments ?? [];
  if (assessments.length) {
    return assessments.flatMap((assessment) => {
      const prefix = [assessment.brain_id, assessment.expert_role]
        .filter(Boolean)
        .join(" / ");
      const scores = Object.entries(assessment.scores ?? {})
        .map(([name, value]) => `${name}=${Number(value).toFixed(3)}`)
        .join(", ");
      const verdict = assessment.predicted_label
        ? ` → ${assessment.predicted_label}`
        : "";
      return scores ? [`${prefix}: ${scores}${verdict}`] : [];
    });
  }
  return Object.entries(prediction?.scores ?? {}).map(
    ([name, value]) => `${name}=${Number(value).toFixed(3)}`,
  );
}

function nextCandidateStatus(
  candidate: ModelCandidateOut,
): ModelCandidateStatus | null {
  if (candidate.status === "registered") return "independent_test_passed";
  if (candidate.status === "independent_test_passed") return "shadow_running";
  if (candidate.status === "shadow_running") return "shadow_passed";
  if (candidate.status === "shadow_passed") return "release_approved";
  return null;
}

function transitionDraft(
  candidate: ModelCandidateOut,
  toStatus: ModelCandidateStatus,
) {
  return {
    candidate,
    toStatus,
    evidenceSha256: "",
    testCaseCount: "",
    shadowRunId: "",
    shadowProtocolSha256: "",
    shadowCaseCount: "",
    criticalFalseNegativeCount: "",
    disagreementRate: "",
    changeTicket: "",
    rejectionReason: "",
    note: "",
  };
}

export function ActiveLearning() {
  const queryClient = useQueryClient();
  const { user, can } = useSession();
  const [filter, setFilter] =
    useState<FeedbackValidationStatus | "all">("pending_validation");
  const [validation, setValidation] = useState<{
    id: string;
    status: "accepted" | "rejected";
    note: string;
  } | null>(null);
  const [task, setTask] = useState<FeedbackTargetTask>("wbc_formula");
  const [dataUseBasis, setDataUseBasis] =
    useState<"public_dataset" | "deidentified_with_permission">(
      "deidentified_with_permission",
    );
  const [licenseReference, setLicenseReference] = useState("");
  const [datasetNote, setDatasetNote] = useState("");
  const [deidentified, setDeidentified] = useState(false);
  const [dataUseAllowed, setDataUseAllowed] = useState(false);
  const [downloadBusy, setDownloadBusy] = useState<string | null>(null);

  const [candidateFormOpen, setCandidateFormOpen] = useState(false);
  const [candidateDataset, setCandidateDataset] = useState("");
  const [candidateVersion, setCandidateVersion] = useState("");
  const [candidateStack, setCandidateStack] = useState<"pytorch" | "keras">(
    "pytorch",
  );
  const [checkpointHash, setCheckpointHash] = useState("");
  const [configHash, setConfigHash] = useState("");
  const [testHash, setTestHash] = useState("");
  const [trainingF1, setTrainingF1] = useState("");
  const [testF1, setTestF1] = useState("");
  const [trainingSensitivity, setTrainingSensitivity] = useState("");
  const [trainingSpecificity, setTrainingSpecificity] = useState("");
  const [testSensitivity, setTestSensitivity] = useState("");
  const [testSpecificity, setTestSpecificity] = useState("");
  const [candidateNote, setCandidateNote] = useState("");
  const [transition, setTransition] = useState<{
    candidate: ModelCandidateOut;
    toStatus: ModelCandidateStatus;
    evidenceSha256: string;
    testCaseCount: string;
    shadowRunId: string;
    shadowProtocolSha256: string;
    shadowCaseCount: string;
    criticalFalseNegativeCount: string;
    disagreementRate: string;
    changeTicket: string;
    rejectionReason: string;
    note: string;
  } | null>(null);

  const feedback = useQuery({
    queryKey: ["feedback", filter],
    queryFn: () => api.listFeedback(filter === "all" ? undefined : filter),
  });
  const datasets = useQuery({
    queryKey: ["golden-datasets"],
    queryFn: () => api.listGoldenDatasets(),
    enabled: can("golden_dataset:read"),
  });
  const candidates = useQuery({
    queryKey: ["model-candidates"],
    queryFn: () => api.listModelCandidates(),
    enabled: can("model_candidate:read"),
  });
  const datasetItems = datasets.data?.items ?? [];
  const selectedCandidateDataset = datasetItems.find(
    (version) => version.id === candidateDataset,
  );
  const candidateTask = selectedCandidateDataset?.target_task ?? "wbc_formula";
  const candidateBaseModel = BASE_MODELS[candidateTask][candidateStack];
  const primaryMetric =
    candidateTask === "detector"
      ? "map50"
      : candidateTask === "platelet_adjudication"
        ? "roc_auc"
        : "macro_f1";
  const secondaryMetric =
    candidateTask === "detector" ? "precision" : "sensitivity";
  const tertiaryMetric =
    candidateTask === "detector" ? "recall" : "specificity";

  const validate = useMutation({
    mutationFn: (payload: {
      id: string;
      status: FeedbackValidationStatus;
      note?: string;
    }) => api.validateFeedback(payload.id, payload.status, payload.note),
    onSuccess: () => {
      setValidation(null);
      void queryClient.invalidateQueries({ queryKey: ["feedback"] });
    },
  });

  const seal = useMutation({
    mutationFn: () =>
      api.sealGoldenDataset({
        target_task: task,
        data_use_basis: dataUseBasis,
        license_reference: licenseReference,
        deidentified_attested: true,
        data_use_attested: true,
        note: datasetNote || null,
      }),
    onSuccess: (created) => {
      setDatasetNote("");
      setLicenseReference("");
      setDeidentified(false);
      setDataUseAllowed(false);
      setCandidateDataset(created.id);
      void queryClient.invalidateQueries({ queryKey: ["golden-datasets"] });
    },
  });

  const registerCandidate = useMutation({
    mutationFn: () =>
      api.registerModelCandidate({
        model_id: candidateBaseModel.modelId,
        candidate_version: candidateVersion,
        framework: candidateBaseModel.framework,
        stack: candidateStack,
        dataset_version_id: candidateDataset,
        checkpoint_sha256: checkpointHash,
        training_config_sha256: configHash,
        locked_test_set_sha256: testHash,
        training_metrics: {
          [primaryMetric]: Number(trainingF1),
          [secondaryMetric]: Number(trainingSensitivity),
          [tertiaryMetric]: Number(trainingSpecificity),
        },
        independent_test_metrics: {
          [primaryMetric]: Number(testF1),
          [secondaryMetric]: Number(testSensitivity),
          [tertiaryMetric]: Number(testSpecificity),
        },
        note: candidateNote || null,
      }),
    onSuccess: () => {
      setCandidateFormOpen(false);
      void queryClient.invalidateQueries({ queryKey: ["model-candidates"] });
    },
  });

  const transitionCandidate = useMutation({
    mutationFn: (payload: NonNullable<typeof transition>) => {
      const evidence: Record<string, number | string | boolean | null> =
        payload.toStatus === "rejected"
          ? { reason_code: payload.rejectionReason.trim() }
          : { evidence_sha256: payload.evidenceSha256 };
      if (payload.toStatus === "independent_test_passed") {
        evidence.test_case_count = Number(payload.testCaseCount);
      } else if (payload.toStatus === "shadow_running") {
        evidence.shadow_run_id = payload.shadowRunId.trim();
        evidence.shadow_protocol_sha256 =
          payload.shadowProtocolSha256.trim();
      } else if (payload.toStatus === "shadow_passed") {
        evidence.shadow_case_count = Number(payload.shadowCaseCount);
        evidence.critical_false_negative_count = Number(
          payload.criticalFalseNegativeCount,
        );
        evidence.disagreement_rate = Number(payload.disagreementRate);
      } else if (payload.toStatus === "release_approved") {
        evidence.change_ticket = payload.changeTicket.trim();
      }
      return api.transitionModelCandidate(
        payload.candidate.id,
        payload.toStatus,
        evidence,
        payload.note,
      );
    },
    onSuccess: () => {
      setTransition(null);
      void queryClient.invalidateQueries({ queryKey: ["model-candidates"] });
    },
  });

  async function downloadDataset(
    versionId: string,
    datasetId: string,
    kind: "manifest" | "package",
  ) {
    const busyKey = `${versionId}:${kind}`;
    setDownloadBusy(busyKey);
    try {
      const blob =
        kind === "manifest"
          ? await api.downloadGoldenManifest(versionId)
          : await api.downloadGoldenPackage(versionId);
      saveBlob(
        blob,
        kind === "manifest"
          ? `${datasetId}_manifest.json`
          : `${datasetId}.zip`,
      );
    } finally {
      setDownloadBusy(null);
    }
  }

  if (feedback.isLoading) {
    return (
      <Page title="Active Learning">
        <Loading />
      </Page>
    );
  }

  const items = feedback.data?.items ?? [];
  const candidateItems = candidates.data?.items ?? [];
  const shaFieldsValid = [checkpointHash, configHash, testHash].every((hash) =>
    /^[0-9a-f]{64}$/.test(hash),
  );
  const metricFieldsValid = [
    trainingF1,
    trainingSensitivity,
    trainingSpecificity,
    testF1,
    testSensitivity,
    testSpecificity,
  ].every((value) => {
    const parsed = Number(value);
    return value !== "" && Number.isFinite(parsed) && parsed >= 0 && parsed <= 1;
  });
  const transitionEvidenceValid =
    transition === null
      ? false
      : transition.toStatus === "rejected"
        ? transition.rejectionReason.trim().length > 0
        : /^[0-9a-f]{64}$/.test(transition.evidenceSha256) &&
          (transition.toStatus === "independent_test_passed"
            ? transition.testCaseCount !== "" &&
              Number.isInteger(Number(transition.testCaseCount)) &&
              Number(transition.testCaseCount) > 0
            : transition.toStatus === "shadow_running"
              ? transition.shadowRunId.trim().length > 0 &&
                /^[0-9a-f]{64}$/.test(transition.shadowProtocolSha256)
              : transition.toStatus === "shadow_passed"
                ? transition.shadowCaseCount !== "" &&
                  transition.criticalFalseNegativeCount !== "" &&
                  transition.disagreementRate !== "" &&
                  Number.isInteger(Number(transition.shadowCaseCount)) &&
                  Number(transition.shadowCaseCount) > 0 &&
                  Number(transition.criticalFalseNegativeCount) === 0 &&
                  Number(transition.disagreementRate) >= 0 &&
                  Number(transition.disagreementRate) <= 1
                : transition.toStatus === "release_approved"
                  ? transition.changeTicket.trim().length > 0
                  : false);

  return (
    <Page
      title="Active Learning"
      subtitle="Проверяемая цепочка: исправление врача → вторая проверка → Golden Dataset → независимый test → shadow."
    >
      <Notice tone="limitation">
        <strong className="text-bone">Один клик никогда не переобучает production.</strong>{" "}
        Врачебная правка сначала проверяется другим специалистом. Golden Dataset
        запечатывается отдельной версией, а challenger остаётся изолированным от
        Consensus Engine и 14 рабочих моделей.
      </Notice>

      <Card className="mt-6">
        <SectionTitle
          hint={`${feedback.data?.pending_validation ?? 0} ждут второй проверки`}
        >
          Очередь врачебных исправлений
        </SectionTitle>

        <div className="mb-4 flex flex-wrap items-center gap-1.5">
          {FILTERS.map((item) => (
            <button
              key={item.value}
              onClick={() => setFilter(item.value)}
              className={`rounded-md border px-3 py-1.5 text-[12px] transition-colors ${
                filter === item.value
                  ? "border-bone/70 bg-slate-elevated text-bone"
                  : "border-slate-elevated text-fog hover:text-bone"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>

        {items.length === 0 ? (
          <Empty>Записей нет</Empty>
        ) : (
          <Table>
            <thead>
              <tr>
                <Th>Клетка и кроп</Th>
                <Th>ML-задача</Th>
                <Th>Исправление</Th>
                <Th>Доказательства двух стеков</Th>
                <Th>Статус</Th>
                <Th className="text-right">Вторая проверка</Th>
              </tr>
            </thead>
            <tbody>
              {items.map((label) => {
                const isOwnCorrection = label.reviewer_user_id === user?.id;
                const mayValidate =
                  can("feedback:validate") &&
                  label.validation_status === "pending_validation" &&
                  !isOwnCorrection;
                const evidence = evidenceLines(label);
                return (
                  <tr key={label.id} className="align-top">
                    <Td>
                      <div className="flex min-w-[150px] gap-2.5">
                        <FeedbackCrop label={label} />
                        <div>
                          <div className="font-mono text-[12px] text-bone">
                            {label.cell_id}
                          </div>
                          <div className="mt-1 text-[10px] text-smoke">
                            {label.canonical_type ?? "тип не записан"}
                          </div>
                          {label.source_case_id && (
                            <Link
                              to={`/app/cases/${label.source_case_id}`}
                              className="mt-1 block text-[10px] text-fog underline-offset-2 hover:underline"
                            >
                              {label.source_case_id}
                            </Link>
                          )}
                          {label.canonical_bbox_xyxy && (
                            <div className="mt-1 font-mono text-[9px] text-smoke">
                              bbox [{label.canonical_bbox_xyxy.join(", ")}]
                            </div>
                          )}
                        </div>
                      </div>
                    </Td>
                    <Td>
                      <div className="text-[12px] text-fog">
                        {label.target_task
                          ? TASK_LABEL[label.target_task]
                          : "legacy: задача не указана"}
                      </div>
                      <div className="mt-1 text-[10px] text-smoke">
                        {REASON_LABEL[label.reason_code] ?? label.reason_code}
                      </div>
                    </Td>
                    <Td>
                      <Chip>{label.corrected_class ?? "исключить кроп"}</Chip>
                      {label.comment && (
                        <div className="mt-2 max-w-[220px] text-[11px] leading-relaxed text-fog">
                          {label.comment}
                        </div>
                      )}
                      <div className="mt-2 text-[9px] text-smoke">
                        автор: {label.reviewer_role} · {absolute(label.created_at)}
                      </div>
                    </Td>
                    <Td>
                      {evidence.length ? (
                        <div className="max-w-[360px] space-y-1 font-mono text-[10px] text-fog">
                          {evidence.map((line, index) => (
                            <div key={`${line}-${index}`}>{line}</div>
                          ))}
                        </div>
                      ) : (
                        <span className="text-[10px] text-smoke">
                          В legacy-записи нет структурированных expert_assessments
                        </span>
                      )}
                      <div className="mt-2 font-mono text-[9px] text-smoke">
                        bundle {label.bundle_content_sha256.slice(0, 16)}…
                      </div>
                    </Td>
                    <Td>
                      <Chip>
                        {label.validation_status === "pending_validation"
                          ? "ждёт"
                          : label.validation_status === "accepted"
                            ? "принята"
                            : "отклонена"}
                      </Chip>
                      {label.validation_note && (
                        <div className="mt-2 max-w-[180px] text-[10px] text-smoke">
                          {label.validation_note}
                        </div>
                      )}
                    </Td>
                    <Td className="text-right">
                      {mayValidate ? (
                        <span className="inline-flex gap-1.5">
                          <button
                            onClick={() =>
                              setValidation({
                                id: label.id,
                                status: "accepted",
                                note: "",
                              })
                            }
                            className="rounded-md border border-slate-elevated p-1.5 text-fog hover:border-pewter hover:text-bone"
                            title="Принять после ручной проверки"
                          >
                            <Check size={14} strokeWidth={1.5} />
                          </button>
                          <button
                            onClick={() =>
                              setValidation({
                                id: label.id,
                                status: "rejected",
                                note: "",
                              })
                            }
                            className="rounded-md border border-slate-elevated p-1.5 text-fog hover:border-pewter hover:text-bone"
                            title="Отклонить"
                          >
                            <X size={14} strokeWidth={1.5} />
                          </button>
                        </span>
                      ) : isOwnCorrection &&
                        label.validation_status === "pending_validation" ? (
                        <span className="text-[11px] text-smoke">ваша правка</span>
                      ) : (
                        <span className="text-[11px] text-smoke">—</span>
                      )}
                    </Td>
                  </tr>
                );
              })}
            </tbody>
          </Table>
        )}

        {validation && (
          <div className="mt-4 rounded-md border border-slate-elevated bg-obsidian p-4">
            <Label>
              {validation.status === "accepted"
                ? "ПОДТВЕРЖДЕНИЕ РАЗМЕТКИ"
                : "ОТКЛОНЕНИЕ РАЗМЕТКИ"}
            </Label>
            <textarea
              className={`${inputClass} mt-2 min-h-[72px] resize-y`}
              placeholder={
                validation.status === "rejected"
                  ? "Почему разметка отклонена (обязательно)"
                  : "Что проверено вторым специалистом (рекомендуется)"
              }
              value={validation.note}
              onChange={(event) =>
                setValidation({ ...validation, note: event.target.value })
              }
            />
            {validate.isError && (
              <div className="mt-2 text-[11px] text-signal-red">
                {errorMessage(validate.error)}
              </div>
            )}
            <div className="mt-3 flex justify-end gap-2">
              <Button variant="quiet" onClick={() => setValidation(null)}>
                Отмена
              </Button>
              <Button
                variant="ghost"
                disabled={
                  validate.isPending ||
                  (validation.status === "rejected" &&
                    !validation.note.trim())
                }
                onClick={() =>
                  validate.mutate({
                    id: validation.id,
                    status: validation.status,
                    note: validation.note || undefined,
                  })
                }
              >
                Зафиксировать
              </Button>
            </div>
          </div>
        )}
      </Card>

      <Card className="mt-6">
        <SectionTitle
          hint="Версия неизменяема: новое исправление создаёт следующую версию."
          right={
            <span className="inline-flex items-center gap-1.5 text-[10px] text-smoke">
              <ShieldCheck size={13} /> SHA-256 manifest
            </span>
          }
        >
          Golden Dataset
        </SectionTitle>

        {can("golden_dataset:seal") && (
          <div className="mb-5 grid gap-3 rounded-md border border-slate-elevated bg-obsidian p-4 lg:grid-cols-2">
            <div>
              <Label>ML-задача</Label>
              <select
                className={`${inputClass} mt-1.5`}
                value={task}
                onChange={(event) =>
                  setTask(event.target.value as FeedbackTargetTask)
                }
              >
                {Object.entries(TASK_LABEL).map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <Label>Основание использования данных</Label>
              <select
                className={`${inputClass} mt-1.5`}
                value={dataUseBasis}
                onChange={(event) =>
                  setDataUseBasis(
                    event.target.value as
                      | "public_dataset"
                      | "deidentified_with_permission",
                  )
                }
              >
                <option value="deidentified_with_permission">
                  Обезличено и есть разрешение
                </option>
                <option value="public_dataset">Публичный датасет</option>
              </select>
            </div>
            <div className="lg:col-span-2">
              <Label>Документ / лицензия / номер разрешения</Label>
              <input
                className={`${inputClass} mt-1.5`}
                value={licenseReference}
                onChange={(event) => setLicenseReference(event.target.value)}
                placeholder="Например: LAB-RESEARCH-APPROVAL-2026-01"
              />
            </div>
            <div className="lg:col-span-2">
              <Label>Комментарий к версии</Label>
              <input
                className={`${inputClass} mt-1.5`}
                value={datasetNote}
                onChange={(event) => setDatasetNote(event.target.value)}
                placeholder="Что вошло в эту версию"
              />
            </div>
            <label className="flex items-start gap-2 text-[11px] text-fog">
              <input
                type="checkbox"
                checked={deidentified}
                onChange={(event) => setDeidentified(event.target.checked)}
              />
              Подтверждаю отсутствие прямых идентификаторов пациента.
            </label>
            <label className="flex items-start gap-2 text-[11px] text-fog">
              <input
                type="checkbox"
                checked={dataUseAllowed}
                onChange={(event) => setDataUseAllowed(event.target.checked)}
              />
              Подтверждаю разрешение на использование этих данных для research ML.
            </label>
            <div className="lg:col-span-2">
              {seal.isError && (
                <div className="mb-2 text-[11px] text-signal-red">
                  {errorMessage(seal.error)}
                </div>
              )}
              {seal.isSuccess && (
                <div className="mb-2 text-[11px] text-fog">
                  Запечатана версия {seal.data.dataset_id}.
                </div>
              )}
              <Button
                variant="ghost"
                disabled={
                  seal.isPending ||
                  !deidentified ||
                  !dataUseAllowed ||
                  licenseReference.trim().length < 3
                }
                onClick={() => seal.mutate()}
              >
                <Database size={13} />
                Запечатать новую версию
              </Button>
            </div>
          </div>
        )}

        {datasets.isLoading ? (
          <Loading />
        ) : datasetItems.length === 0 ? (
          <Empty>Запечатанных версий пока нет</Empty>
        ) : (
          <Table>
            <thead>
              <tr>
                <Th>Версия</Th>
                <Th>Задача</Th>
                <Th>Состав</Th>
                <Th>Group-wise split</Th>
                <Th>Manifest</Th>
                <Th className="text-right">Экспорт</Th>
              </tr>
            </thead>
            <tbody>
              {datasetItems.map((version) => (
                <tr key={version.id}>
                  <Td>
                    <div className="font-mono text-[12px] text-bone">
                      {version.dataset_id}
                    </div>
                    <div className="mt-1 text-[10px] text-smoke">
                      {absolute(version.created_at)}
                    </div>
                  </Td>
                  <Td className="text-[12px] text-fog">
                    {TASK_LABEL[version.target_task]}
                  </Td>
                  <Td className="font-mono text-[10px] text-fog">
                    {version.item_count} клеток ·{" "}
                    {Object.entries(version.class_counts)
                      .map(([name, count]) => `${name}: ${count}`)
                      .join(" · ")}
                  </Td>
                  <Td className="font-mono text-[10px] text-fog">
                    {version.patient_group_count} patient groups ·{" "}
                    {Object.entries(version.split_counts)
                      .map(([name, count]) => `${name}: ${count}`)
                      .join(" · ")}
                    <div className="mt-1 text-smoke">
                      physician feedback никогда не попадает в locked test
                    </div>
                  </Td>
                  <Td className="font-mono text-[10px] text-smoke">
                    {version.manifest_sha256.slice(0, 20)}…
                  </Td>
                  <Td className="text-right">
                    {can("golden_dataset:export") ? (
                      <span className="inline-flex gap-1.5">
                        <Button
                          variant="quiet"
                          disabled={downloadBusy !== null}
                          onClick={() =>
                            void downloadDataset(
                              version.id,
                              version.dataset_id,
                              "manifest",
                            )
                          }
                        >
                          JSON
                        </Button>
                        <Button
                          variant="quiet"
                          disabled={downloadBusy !== null}
                          onClick={() =>
                            void downloadDataset(
                              version.id,
                              version.dataset_id,
                              "package",
                            )
                          }
                        >
                          <Download size={12} /> ZIP
                        </Button>
                      </span>
                    ) : (
                      <span className="text-[10px] text-smoke">только чтение</span>
                    )}
                  </Td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>

      {can("model_candidate:read") && (
        <Card className="mt-6">
          <SectionTitle
            hint="Challenger хранится отдельно и не участвует в диагнозе или Consensus."
            right={
              can("model_candidate:manage") ? (
                <Button
                  variant="quiet"
                  onClick={() => setCandidateFormOpen(!candidateFormOpen)}
                >
                  <GitBranch size={13} />
                  Зарегистрировать challenger
                </Button>
              ) : undefined
            }
          >
            Candidate / Shadow registry
          </SectionTitle>

          {candidateFormOpen && (
            <div className="mb-5 grid gap-3 rounded-md border border-slate-elevated bg-obsidian p-4 md:grid-cols-2">
              <select
                className={inputClass}
                value={candidateDataset}
                onChange={(event) => setCandidateDataset(event.target.value)}
              >
                <option value="">Golden Dataset version</option>
                {datasetItems.map((version) => (
                  <option key={version.id} value={version.id}>
                    {version.dataset_id}
                  </option>
                ))}
              </select>
              <select
                className={inputClass}
                value={candidateStack}
                onChange={(event) =>
                  setCandidateStack(event.target.value as "pytorch" | "keras")
                }
              >
                <option value="pytorch">PyTorch</option>
                <option value="keras">Keras</option>
              </select>
              <div className="rounded-md border border-slate-elevated bg-graphite-card px-3 py-2">
                <Label>Base model из production registry</Label>
                <div className="mt-1 font-mono text-[10px] text-fog">
                  {candidateBaseModel.modelId}
                </div>
                <div className="mt-0.5 text-[9px] text-smoke">
                  {candidateBaseModel.framework}
                </div>
              </div>
              <input
                className={inputClass}
                placeholder="candidate version, например 1.1.0-candidate.1"
                value={candidateVersion}
                onChange={(event) => setCandidateVersion(event.target.value)}
              />
              <input
                className={`${inputClass} font-mono`}
                placeholder="checkpoint SHA-256"
                value={checkpointHash}
                onChange={(event) => setCheckpointHash(event.target.value.trim())}
              />
              <input
                className={`${inputClass} font-mono`}
                placeholder="training config SHA-256"
                value={configHash}
                onChange={(event) => setConfigHash(event.target.value.trim())}
              />
              <input
                className={`${inputClass} font-mono md:col-span-2`}
                placeholder="locked independent test set SHA-256"
                value={testHash}
                onChange={(event) => setTestHash(event.target.value.trim())}
              />
              <input
                className={inputClass}
                type="number"
                step="0.001"
                min="0"
                max="1"
                placeholder={`training ${primaryMetric}`}
                value={trainingF1}
                onChange={(event) => setTrainingF1(event.target.value)}
              />
              <input
                className={inputClass}
                type="number"
                step="0.001"
                min="0"
                max="1"
                placeholder={`independent test ${primaryMetric}`}
                value={testF1}
                onChange={(event) => setTestF1(event.target.value)}
              />
              <input
                className={inputClass}
                type="number"
                step="0.001"
                min="0"
                max="1"
                placeholder={`training ${secondaryMetric}`}
                value={trainingSensitivity}
                onChange={(event) => setTrainingSensitivity(event.target.value)}
              />
              <input
                className={inputClass}
                type="number"
                step="0.001"
                min="0"
                max="1"
                placeholder={`independent test ${secondaryMetric}`}
                value={testSensitivity}
                onChange={(event) => setTestSensitivity(event.target.value)}
              />
              <input
                className={inputClass}
                type="number"
                step="0.001"
                min="0"
                max="1"
                placeholder={`training ${tertiaryMetric}`}
                value={trainingSpecificity}
                onChange={(event) => setTrainingSpecificity(event.target.value)}
              />
              <input
                className={inputClass}
                type="number"
                step="0.001"
                min="0"
                max="1"
                placeholder={`independent test ${tertiaryMetric}`}
                value={testSpecificity}
                onChange={(event) => setTestSpecificity(event.target.value)}
              />
              <input
                className={`${inputClass} md:col-span-2`}
                placeholder="Комментарий к offline training run"
                value={candidateNote}
                onChange={(event) => setCandidateNote(event.target.value)}
              />
              {registerCandidate.isError && (
                <div className="text-[11px] text-signal-red md:col-span-2">
                  {errorMessage(registerCandidate.error)}
                </div>
              )}
              <div className="md:col-span-2">
                <Button
                  variant="ghost"
                  disabled={
                     registerCandidate.isPending ||
                     !candidateDataset ||
                     !candidateVersion ||
                     !shaFieldsValid ||
                     !metricFieldsValid
                  }
                  onClick={() => registerCandidate.mutate()}
                >
                  Зарегистрировать без запуска и без deployment
                </Button>
              </div>
            </div>
          )}

          {candidates.isLoading ? (
            <Loading />
          ) : candidateItems.length === 0 ? (
            <Empty>Challenger-моделей пока нет</Empty>
          ) : (
            <Table>
              <thead>
                <tr>
                  <Th>Candidate</Th>
                  <Th>Модель</Th>
                  <Th>Стек</Th>
                  <Th>Статус</Th>
                  <Th>Хэши</Th>
                  <Th className="text-right">Governed gate</Th>
                </tr>
              </thead>
              <tbody>
                {candidateItems.map((candidate) => {
                  const next = nextCandidateStatus(candidate);
                  const mayRelease =
                    next !== "release_approved" || can("model_release:approve");
                  return (
                    <tr key={candidate.id}>
                      <Td>
                        <div className="font-mono text-[11px] text-bone">
                          {candidate.candidate_id}
                        </div>
                        <div className="mt-1 text-[10px] text-smoke">
                          {candidate.candidate_version}
                        </div>
                      </Td>
                      <Td className="font-mono text-[10px] text-fog">
                        {candidate.model_id}
                      </Td>
                      <Td className="text-[11px] text-fog">
                        {candidate.stack} · {candidate.framework}
                      </Td>
                      <Td>
                        <Chip>{CANDIDATE_STATUS[candidate.status]}</Chip>
                      </Td>
                      <Td className="font-mono text-[9px] text-smoke">
                        checkpoint {candidate.checkpoint_sha256.slice(0, 12)}…
                        <br />
                        test {candidate.locked_test_set_sha256.slice(0, 12)}…
                      </Td>
                      <Td className="text-right">
                        {can("model_candidate:manage") &&
                        next &&
                        mayRelease ? (
                          <span className="inline-flex gap-1.5">
                            <Button
                              variant="quiet"
                              onClick={() =>
                                setTransition(transitionDraft(candidate, next))
                              }
                            >
                              {CANDIDATE_STATUS[next]}
                            </Button>
                            <Button
                              variant="quiet"
                              onClick={() =>
                                setTransition(
                                  transitionDraft(candidate, "rejected"),
                                )
                              }
                            >
                              Отклонить
                            </Button>
                          </span>
                        ) : (
                          <span className="text-[10px] text-smoke">
                            {next === "release_approved" && !mayRelease
                              ? "ожидает заведующего"
                              : "—"}
                          </span>
                        )}
                      </Td>
                    </tr>
                  );
                })}
              </tbody>
            </Table>
          )}

          {transition && (
            <div className="mt-4 grid gap-2 rounded-md border border-slate-elevated bg-obsidian p-4 md:grid-cols-2">
              <div className="md:col-span-2">
                <Label>
                  {transition.candidate.candidate_id} →{" "}
                  {CANDIDATE_STATUS[transition.toStatus]}
                </Label>
              </div>
              {transition.toStatus === "rejected" ? (
                <input
                  className={`${inputClass} md:col-span-2`}
                  placeholder="Код причины отклонения"
                  value={transition.rejectionReason}
                  onChange={(event) =>
                    setTransition({
                      ...transition,
                      rejectionReason: event.target.value,
                    })
                  }
                />
              ) : (
                <input
                  className={`${inputClass} font-mono md:col-span-2`}
                  placeholder="SHA-256 проверенного evidence-отчёта"
                  value={transition.evidenceSha256}
                  onChange={(event) =>
                    setTransition({
                      ...transition,
                      evidenceSha256: event.target.value.trim(),
                    })
                  }
                />
              )}
              {transition.toStatus === "independent_test_passed" && (
                <input
                  className={`${inputClass} md:col-span-2`}
                  type="number"
                  min="1"
                  step="1"
                  placeholder="Количество случаев в locked test"
                  value={transition.testCaseCount}
                  onChange={(event) =>
                    setTransition({
                      ...transition,
                      testCaseCount: event.target.value,
                    })
                  }
                />
              )}
              {transition.toStatus === "shadow_running" && (
                <>
                  <input
                    className={inputClass}
                    placeholder="Shadow run ID"
                    value={transition.shadowRunId}
                    onChange={(event) =>
                      setTransition({
                        ...transition,
                        shadowRunId: event.target.value,
                      })
                    }
                  />
                  <input
                    className={`${inputClass} font-mono`}
                    placeholder="Shadow protocol SHA-256"
                    value={transition.shadowProtocolSha256}
                    onChange={(event) =>
                      setTransition({
                        ...transition,
                        shadowProtocolSha256: event.target.value.trim(),
                      })
                    }
                  />
                </>
              )}
              {transition.toStatus === "shadow_passed" && (
                <>
                  <input
                    className={inputClass}
                    type="number"
                    min="1"
                    step="1"
                    placeholder="Количество shadow-кейсов"
                    value={transition.shadowCaseCount}
                    onChange={(event) =>
                      setTransition({
                        ...transition,
                        shadowCaseCount: event.target.value,
                      })
                    }
                  />
                  <input
                    className={inputClass}
                    type="number"
                    min="0"
                    step="1"
                    placeholder="Критические false negatives (должно быть 0)"
                    value={transition.criticalFalseNegativeCount}
                    onChange={(event) =>
                      setTransition({
                        ...transition,
                        criticalFalseNegativeCount: event.target.value,
                      })
                    }
                  />
                  <input
                    className={`${inputClass} md:col-span-2`}
                    type="number"
                    min="0"
                    max="1"
                    step="0.001"
                    placeholder="Disagreement rate [0..1]"
                    value={transition.disagreementRate}
                    onChange={(event) =>
                      setTransition({
                        ...transition,
                        disagreementRate: event.target.value,
                      })
                    }
                  />
                </>
              )}
              {transition.toStatus === "release_approved" && (
                <input
                  className={`${inputClass} md:col-span-2`}
                  placeholder="Change ticket / номер разрешения на выпуск"
                  value={transition.changeTicket}
                  onChange={(event) =>
                    setTransition({
                      ...transition,
                      changeTicket: event.target.value,
                    })
                  }
                />
              )}
              <textarea
                className={`${inputClass} min-h-[72px] resize-y md:col-span-2`}
                placeholder="Что проверено и на каком основании выполнен переход"
                value={transition.note}
                onChange={(event) =>
                  setTransition({ ...transition, note: event.target.value })
                }
              />
              {transitionCandidate.isError && (
                <div className="text-[11px] text-signal-red md:col-span-2">
                  {errorMessage(transitionCandidate.error)}
                </div>
              )}
              <div className="flex justify-end gap-2 md:col-span-2">
                <Button variant="quiet" onClick={() => setTransition(null)}>
                  Отмена
                </Button>
                <Button
                  variant="ghost"
                   disabled={
                     transitionCandidate.isPending ||
                     !transitionEvidenceValid ||
                     transition.note.trim().length < 3
                   }
                  onClick={() => transitionCandidate.mutate(transition)}
                >
                  Зафиксировать gate
                </Button>
              </div>
            </div>
          )}
        </Card>
      )}

      <Card className="mt-6">
        <SectionTitle>Безопасный маршрут улучшения модели</SectionTitle>
        <ol className="grid gap-px overflow-hidden rounded-lg bg-slate-elevated sm:grid-cols-3 lg:grid-cols-7">
          {[
            "Исправление врача",
            "Вторая проверка",
            "Golden Dataset",
            "Offline training",
            "Locked test",
            "Shadow mode",
            "Controlled release",
          ].map((step, index) => (
            <li key={step} className="bg-graphite-card px-4 py-4">
              <Label>{String(index + 1).padStart(2, "0")}</Label>
              <div className="mt-1.5 text-[12px] leading-snug text-fog">
                {step}
              </div>
            </li>
          ))}
        </ol>
      </Card>
    </Page>
  );
}
