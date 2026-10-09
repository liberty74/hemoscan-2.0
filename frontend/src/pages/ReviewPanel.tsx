import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Plus, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import {
  Button,
  Card,
  Chip,
  Empty,
  Notice,
  SectionTitle,
  StatusBadge,
  inputClass,
} from "../components/ui";
import { CellCrop } from "../components/ui/SmearCanvas";
import { api, ApiError } from "../lib/api";
import { absolute } from "../lib/format";
import { useSession } from "../store/session";
import type {
  CellAnalysis,
  CellCorrection,
  ConsensusStatus,
  FeedbackTargetTask,
  ReviewDecision,
  ReviewOut,
  ReviewReasonCode,
} from "../lib/types";

const DECISIONS: { value: ReviewDecision; label: string; closesRed: boolean }[] = [
  { value: "confirmed_for_further_review", label: "Подтверждаю необходимость дальнейшей оценки", closesRed: true },
  { value: "not_confirmed", label: "Модельный сигнал не подтверждён", closesRed: true },
  { value: "insufficient_material", label: "Недостаточно материала", closesRed: true },
  { value: "technical_failure", label: "Техническая ошибка", closesRed: false },
];

const REASONS: { value: ReviewReasonCode; label: string }[] = [
  { value: "agrees_with_model", label: "Согласен с моделью" },
  { value: "model_false_positive", label: "Ложноположительное срабатывание" },
  { value: "model_false_negative", label: "Ложноотрицательное срабатывание" },
  { value: "cell_overlapped", label: "Клетка перекрыта" },
  { value: "poor_crop", label: "Некачественный кроп" },
  { value: "detector_false_object", label: "YOLO выделила не клетку" },
  { value: "staining_artefact", label: "Артефакт окраски" },
  { value: "insufficient_material", label: "Недостаточно материала" },
  { value: "other", label: "Другое" },
];

const TARGET_TASKS: Record<
  CellAnalysis["canonical_type"],
  { value: FeedbackTargetTask; label: string }[]
> = {
  RBC: [
    { value: "detector", label: "YOLO: тип объекта" },
    { value: "rbc_sickle", label: "RBC: серповидная форма" },
    { value: "rbc_oval", label: "RBC: овальная форма" },
  ],
  WBC: [
    { value: "detector", label: "YOLO: тип объекта" },
    { value: "wbc_leukemia", label: "WBC: ALL-like / нормальная" },
    { value: "wbc_formula", label: "WBC: лейкоцитарная формула" },
  ],
  Platelets: [
    { value: "detector", label: "YOLO: тип объекта" },
    { value: "platelet_adjudication", label: "Тромбоцит: normal / outlier" },
  ],
};

const TARGET_CLASSES: Record<FeedbackTargetTask, string[]> = {
  detector: ["RBC", "WBC", "Platelets", "not_object"],
  rbc_sickle: ["normal", "sickle"],
  rbc_oval: ["normal", "oval"],
  wbc_leukemia: ["hem", "all"],
  wbc_formula: ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"],
  platelet_adjudication: ["normal", "outlier"],
};

/**
 * The correction a flagged cell most likely needs: the model that flagged it
 * was wrong, so the cell goes back to that task's normal class. A cell no
 * model flagged falls back to the detector task.
 */
function suggestedCorrection(cell: CellAnalysis): CellCorrection {
  const flaggedBy = cell.expert_assessments.find((a) => a.decision === "candidate");
  const target: FeedbackTargetTask | null =
    flaggedBy?.expert_role === "rbc_shape" && "sickle" in flaggedBy.scores ? "rbc_sickle"
    : flaggedBy?.expert_role === "rbc_shape" && "oval" in flaggedBy.scores ? "rbc_oval"
    : flaggedBy?.expert_role === "leukemia" ? "wbc_leukemia"
    : flaggedBy?.expert_role === "platelet_autoencoder" ? "platelet_adjudication"
    : null;
  if (!target) return defaultCorrection(cell);
  return {
    cell_id: cell.cell_id,
    target_task: target,
    reason_code: "model_false_positive",
    corrected_class: TARGET_CLASSES[target][0],
  };
}

function defaultCorrection(cell: CellAnalysis): CellCorrection {
  const target = TARGET_TASKS[cell.canonical_type][0].value;
  return {
    cell_id: cell.cell_id,
    target_task: target,
    reason_code: "model_false_positive",
    corrected_class: TARGET_CLASSES[target][0],
  };
}

const CHECKLIST = [
  "Просмотрены все WBC с P(ALL-like) выше порога",
  "Проверено качество окраски и фокуса",
  "Оценена достаточность числа WBC",
  "Сопоставлено с ОАК, если он доступен",
  "Принято решение по модельному сигналу",
];

/**
 * Human review.
 *
 * The rules here are the frontend half of the backend's guarantees:
 *  · closing a Red case requires one of the three approved clinical decisions
 *    — technical_failure is disabled for that path, which is what the server
 *    enforces with a 422;
 *  · a review never changes the consensus colour, and the panel says so;
 *  · per-cell corrections go to the Active Learning queue for senior
 *    validation, never straight to a model.
 */
export function ReviewPanel({
  caseId,
  analysisId,
  consensusStatus,
  bundleHash,
  existing,
  cells,
  imageUrl,
  correctionRequest = null,
}: {
  caseId: string;
  analysisId: string;
  consensusStatus: ConsensusStatus | null;
  bundleHash: string;
  existing: ReviewOut[];
  cells: CellAnalysis[];
  imageUrl: string;
  /** Cells marked in the gallery; each new request adds them once. */
  correctionRequest?: { ids: string[]; nonce: number } | null;
}) {
  const queryClient = useQueryClient();
  const { can } = useSession();

  const [decision, setDecision] = useState<ReviewDecision>("confirmed_for_further_review");
  const [reason, setReason] = useState<ReviewReasonCode>("agrees_with_model");
  const [comment, setComment] = useState("");
  const [closeCase, setCloseCase] = useState(false);
  const [checked, setChecked] = useState<boolean[]>(CHECKLIST.map(() => false));
  const [corrections, setCorrections] = useState<CellCorrection[]>([]);

  useEffect(() => {
    if (!correctionRequest) return;
    setCorrections((current) => {
      const present = new Set(current.map((c) => c.cell_id));
      const added = correctionRequest.ids
        .filter((id) => !present.has(id))
        .map((id) => cells.find((cell) => cell.cell_id === id))
        .filter((cell): cell is CellAnalysis => Boolean(cell))
        .map(suggestedCorrection);
      return [...current, ...added];
    });
    // cells is stable for a loaded bundle; the nonce is what asks for a new batch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [correctionRequest?.nonce]);

  const isRed = consensusStatus === "Red";
  const decisionClosesRed = DECISIONS.find((d) => d.value === decision)?.closesRed ?? false;
  const checklistDone = !isRed || checked.every(Boolean);
  const canSubmit = can("review:submit");
  const blockedByDecision = closeCase && isRed && !decisionClosesRed;

  const submit = useMutation({
    mutationFn: () =>
      api.submitReview(caseId, {
        analysis_id: analysisId,
        decision,
        reason_code: reason,
        comment: comment || null,
        cell_corrections: corrections.length ? corrections : null,
        close_case: closeCase,
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["case", caseId] });
      void queryClient.invalidateQueries({ queryKey: ["alerts"] });
      void queryClient.invalidateQueries({ queryKey: ["tasks"] });
      setComment("");
      setCorrections([]);
      setCloseCase(false);
      setChecked(CHECKLIST.map(() => false));
    },
  });

  const firstCell = cells.find((cell) => cell.review_required) ?? cells[0];

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_400px]">
      <div className="space-y-6">
        {!canSubmit ? (
          <Notice tone="limitation">
            Ваша роль не может подавать врачебные решения. Просмотр доказательств
            доступен, подтверждение или отклонение модельного сигнала — нет.
          </Notice>
        ) : (
          <Card>
            <SectionTitle hint="Решение добавляется отдельной записью и не переписывает результат модели.">
              Новое решение
            </SectionTitle>

            <div className="space-y-4">
              <div>
                <span className="label-caps">Решение</span>
                <div className="mt-2 space-y-1.5">
                  {DECISIONS.map((d) => {
                    const disabled = closeCase && isRed && !d.closesRed;
                    return (
                      <label
                        key={d.value}
                        className={`flex cursor-pointer items-start gap-2.5 rounded-md border px-3 py-2.5 text-[13px] transition-colors ${
                          decision === d.value
                            ? "border-bone/60 bg-slate-elevated text-bone"
                            : "border-slate-elevated text-fog hover:text-bone"
                        } ${disabled ? "cursor-not-allowed opacity-40" : ""}`}
                      >
                        <input
                          type="radio"
                          name="decision"
                          className="mt-0.5 accent-[#2b7fff]"
                          checked={decision === d.value}
                          disabled={disabled}
                          onChange={() => setDecision(d.value)}
                        />
                        <span>{d.label}</span>
                      </label>
                    );
                  })}
                </div>
                {closeCase && isRed && (
                  <p className="mt-2 text-[11px] text-smoke">
                    Red-кейс закрывается только явным клиническим решением.
                    «Техническая ошибка» для этого недоступна.
                  </p>
                )}
              </div>

              <div>
                <span className="label-caps">Причина</span>
                <select
                  className={`${inputClass} mt-1.5`}
                  value={reason}
                  onChange={(e) => setReason(e.target.value as ReviewReasonCode)}
                >
                  {REASONS.map((r) => (
                    <option key={r.value} value={r.value}>{r.label}</option>
                  ))}
                </select>
              </div>

              <div>
                <span className="label-caps">Комментарий</span>
                <textarea
                  className={`${inputClass} mt-1.5 min-h-[92px] resize-y`}
                  value={comment}
                  onChange={(e) => setComment(e.target.value)}
                  placeholder="Что именно проверено и на каком основании принято решение"
                />
              </div>
            </div>
          </Card>
        )}

        {canSubmit && (
          <Card>
            <SectionTitle
              hint="Правки уходят в очередь Active Learning и требуют валидации другим специалистом."
              right={
                <Button
                  variant="quiet"
                  disabled={!firstCell}
                  onClick={() => {
                    if (firstCell) {
                      setCorrections([...corrections, defaultCorrection(firstCell)]);
                    }
                  }}
                >
                  <Plus size={13} /> Добавить
                </Button>
              }
            >
              Поклеточные правки
            </SectionTitle>

            {corrections.length === 0 ? (
              <Empty>Правок нет</Empty>
            ) : (
              <div className="space-y-2">
                {corrections.map((correction, i) => {
                  const cell = cells.find((c) => c.cell_id === correction.cell_id);
                  return (
                    <div key={i} className="flex items-start gap-3 rounded-md border border-slate-elevated p-3">
                      {cell && <CellCrop cell={cell} size={44} imageUrl={imageUrl} />}
                      <div className="grid flex-1 gap-2 sm:grid-cols-2">
                        <select
                          className={inputClass}
                          value={correction.cell_id}
                          onChange={(e) => {
                            const selected = cells.find(
                              (candidate) => candidate.cell_id === e.target.value,
                            );
                            if (!selected) return;
                            const next = [...corrections];
                            next[i] = defaultCorrection(selected);
                            setCorrections(next);
                          }}
                        >
                          {cells.map((c) => (
                            <option key={c.cell_id} value={c.cell_id}>
                              {c.display_id} · {c.canonical_type}
                            </option>
                          ))}
                        </select>
                        <select
                          className={inputClass}
                          value={correction.target_task}
                          onChange={(e) => {
                            const target = e.target.value as FeedbackTargetTask;
                            const next = [...corrections];
                            next[i] = {
                              ...correction,
                              target_task: target,
                              reason_code:
                                correction.reason_code === "detector_false_object" &&
                                target !== "detector"
                                  ? "model_false_positive"
                                  : correction.reason_code,
                              corrected_class: TARGET_CLASSES[target][0],
                            };
                            setCorrections(next);
                          }}
                        >
                          {(cell ? TARGET_TASKS[cell.canonical_type] : []).map((task) => (
                            <option key={task.value} value={task.value}>
                              {task.label}
                            </option>
                          ))}
                        </select>
                        <select
                          className={inputClass}
                          value={correction.reason_code}
                          onChange={(e) => {
                            const reasonCode = e.target.value as ReviewReasonCode;
                            const next = [...corrections];
                            next[i] = {
                              ...correction,
                              reason_code: reasonCode,
                              corrected_class:
                                reasonCode === "detector_false_object"
                                  ? "not_object"
                                  : correction.corrected_class,
                            };
                            setCorrections(next);
                          }}
                        >
                          {REASONS.filter(
                            (item) =>
                              item.value !== "detector_false_object" ||
                              correction.target_task === "detector",
                          ).map((r) => (
                            <option key={r.value} value={r.value}>{r.label}</option>
                          ))}
                        </select>
                        <select
                          className={inputClass}
                          value={correction.corrected_class ?? ""}
                          onChange={(e) => {
                            const next = [...corrections];
                            next[i] = { ...correction, corrected_class: e.target.value };
                            setCorrections(next);
                          }}
                        >
                          {TARGET_CLASSES[correction.target_task].map((label) => (
                            <option key={label} value={label}>{label}</option>
                          ))}
                        </select>
                        <input
                          className={`${inputClass} sm:col-span-2`}
                          placeholder="Комментарий к этой клетке (необязательно)"
                          value={correction.comment ?? ""}
                          onChange={(e) => {
                            const next = [...corrections];
                            next[i] = { ...correction, comment: e.target.value };
                            setCorrections(next);
                          }}
                        />
                      </div>
                      <button
                        onClick={() => setCorrections(corrections.filter((_, j) => j !== i))}
                        className="p-1 text-fog hover:text-bone"
                      >
                        <Trash2 size={14} strokeWidth={1.5} />
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </Card>
        )}

        {/* --------------------------------------------------- past reviews */}
        <div>
          <SectionTitle hint="Записи только добавляются — редактировать или удалять их нельзя.">
            История решений
          </SectionTitle>
          {existing.length === 0 ? (
            <Empty>Решений по этому кейсу ещё нет</Empty>
          ) : (
            <div className="space-y-2">
              {existing.map((review) => (
                <Card key={review.id}>
                  <div className="flex flex-wrap items-center gap-2.5">
                    <Chip>{review.reviewer_role}</Chip>
                    <span className="text-[13px] text-bone">
                      {DECISIONS.find((d) => d.value === review.decision)?.label ?? review.decision}
                    </span>
                    <span className="ml-auto font-mono text-[11px] text-smoke">
                      {absolute(review.created_at)}
                    </span>
                  </div>
                  {review.comment && (
                    <p className="mt-2.5 text-[13px] leading-relaxed text-fog">{review.comment}</p>
                  )}
                  <div className="mt-3 flex flex-wrap items-center gap-4 border-t border-slate-elevated pt-3 text-[11px]">
                    <span className="text-smoke">Статус на момент решения:</span>
                    <StatusBadge status={review.consensus_status_at_review} size="sm" />
                    <span className="font-mono text-smoke">
                      bundle {review.bundle_content_sha256.slice(0, 16)}…
                    </span>
                  </div>
                </Card>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* -------------------------------------------------------- side rail */}
      <div className="space-y-4">
        {isRed && canSubmit && (
          <Card>
            <SectionTitle hint="Обязателен перед закрытием Red-кейса.">Чек-лист</SectionTitle>
            <div className="space-y-2">
              {CHECKLIST.map((item, i) => (
                <label key={item} className="flex cursor-pointer items-start gap-2.5 text-[12px] text-fog">
                  <input
                    type="checkbox"
                    className="mt-0.5 accent-[#2b7fff]"
                    checked={checked[i]}
                    onChange={(e) => {
                      const next = [...checked];
                      next[i] = e.target.checked;
                      setChecked(next);
                    }}
                  />
                  {item}
                </label>
              ))}
            </div>
          </Card>
        )}

        {canSubmit && (
          <Card>
            <label className="flex cursor-pointer items-start gap-2.5 text-[13px] text-bone">
              <input
                type="checkbox"
                className="mt-1 accent-[#2b7fff]"
                checked={closeCase}
                onChange={(e) => setCloseCase(e.target.checked)}
              />
              <span>
                Закрыть кейс
                <span className="mt-1 block text-[11px] text-smoke">
                  Закрытие разрешает открытые тревоги и задачи этого кейса — со
                  ссылкой на это решение.
                </span>
              </span>
            </label>

            <div className="mt-4 space-y-2.5">
              <Notice tone="limitation">
                Решение врача <strong className="text-bone">не меняет</strong> цвет
                консенсуса. Отклонение сигнала закрывает рабочий процесс, но статус{" "}
                <StatusBadge status={consensusStatus} size="sm" /> остаётся за
                кейсом навсегда.
              </Notice>

              {submit.isError && (
                <Notice tone="limitation">
                  {submit.error instanceof ApiError ? submit.error.message : "Не удалось сохранить."}
                </Notice>
              )}
              {submit.isSuccess && (
                <Notice>Решение записано и добавлено в журнал аудита.</Notice>
              )}

              <Button
                variant="ghost"
                className="w-full"
                disabled={submit.isPending || !checklistDone || blockedByDecision}
                onClick={() => submit.mutate()}
              >
                {submit.isPending ? "Сохранение…" : "Подписать решение"}
              </Button>

              {!checklistDone && (
                <p className="text-center text-[11px] text-smoke">
                  Заполните чек-лист ручной проверки
                </p>
              )}
            </div>

            <p className="mt-4 border-t border-slate-elevated pt-3 font-mono text-[10px] text-smoke">
              bundle {bundleHash.slice(0, 24)}…
            </p>
          </Card>
        )}
      </div>
    </div>
  );
}
