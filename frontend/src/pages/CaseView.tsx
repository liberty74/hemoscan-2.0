import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Check, Link2, MessageSquareText, RefreshCw, ShieldAlert } from "lucide-react";
import { Suspense, lazy, useEffect, useMemo, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { Page } from "../components/layout/AppShell";
import {
  Button,
  Card,
  Chip,
  Empty,
  EvidenceTriple,
  Label,
  Loading,
  Notice,
  SectionTitle,
  StatusBadge,
  Table,
  Td,
  Th,
} from "../components/ui";
import { QualityGatePanel } from "../components/quality/QualityGatePanel";
import { CaseTrustCard, CellTrust } from "../components/trust/TrustViews";
import { CellReference } from "../components/trust/ReferenceCells";

// The interval maths and the sampling demonstration load with their tab.
const PrecisionPanel = lazy(() =>
  import("../components/precision/PrecisionPanel").then((m) => ({ default: m.PrecisionPanel })),
);
import { useQualityGate } from "../lib/useQualityGate";
import { CellCrop, SmearCanvas } from "../components/ui/SmearCanvas";
import { api, ApiError } from "../lib/api";
import { caseImage } from "../lib/caseImages";
import { useArtifactUrl } from "../lib/useArtifact";
import { statusOf } from "../lib/consensus";
import { absolute, percent, relative, shortHash } from "../lib/format";
import { patchCandidate } from "../lib/types";
import type { AnemiaPatch, CaseDetail, CellAnalysis, ExpertAssessment } from "../lib/types";
import { useSession } from "../store/session";
import { CaseExport } from "./CaseExport";
import { CellGallery } from "./CellGallery";
import { CouncilPanel, CouncilSummary } from "./CouncilPanel";
import { ReviewPanel } from "./ReviewPanel";

type Tab = "overview" | "precision" | "quality" | "evidence" | "gallery" | "map" | "council" | "reviews" | "audit";

const TABS: { id: Tab; label: string }[] = [
  { id: "overview", label: "Обзор" },
  { id: "precision", label: "Точность" },
  { id: "quality", label: "Качество снимка" },
  { id: "evidence", label: "Evidence Chain" },
  { id: "gallery", label: "Галерея клеток" },
  { id: "map", label: "Карта клеток" },
  { id: "council", label: "Консилиум" },
  { id: "reviews", label: "Решения врача" },
  { id: "audit", label: "Audit trail" },
];

/**
 * Pull one expert's score out of a cell.
 *
 * Matching must include the score key, not just role and brain: a real run
 * emits sickle and oval as two separate assessments that share the role
 * `rbc_shape`, so matching on role alone always returns the first one and
 * every oval column reads as missing.
 */
function score(cell: CellAnalysis, role: string, key: string, brain: "pytorch_brain" | "keras_brain") {
  const assessment = cell.expert_assessments.find(
    (a) => a.expert_role === role && a.brain_id === brain && key in a.scores,
  );
  return assessment?.scores[key];
}

function thresholdOf(cell: CellAnalysis, role: string, key: string) {
  const assessment = cell.expert_assessments.find(
    (a) => a.expert_role === role && key in a.thresholds,
  );
  return assessment?.thresholds[key];
}

/**
 * Share of grid patches one brain flagged as anemia candidates.
 *
 * Guarded against an empty patch list: a smear with no gradable patches would
 * otherwise divide by zero and print "NaN%" on a clinical screen.
 */
function patchShare(patches: AnemiaPatch[], brain: "pytorch_brain" | "keras_brain") {
  if (patches.length === 0) return "—";
  const flagged = patches.filter((p) => patchCandidate(p, brain)).length;
  return percent((flagged / patches.length) * 100);
}

function acceptedClass(cell: CellAnalysis, brain: "pytorch_brain" | "keras_brain") {
  return cell.expert_assessments.find(
    (a) => a.expert_role === "wbc_formula" && a.brain_id === brain,
  )?.accepted_label;
}

export function CaseView() {
  const { caseId = "" } = useParams();
  const { can } = useSession();
  // ?tab=precision opens a tab directly, so a colleague can be sent the exact screen.
  const [searchParams] = useSearchParams();
  const requestedTab = searchParams.get("tab") as Tab | null;
  const [tab, setTab] = useState<Tab>(
    requestedTab && TABS.some((t) => t.id === requestedTab) ? requestedTab : "overview",
  );
  const [selectedCell, setSelectedCell] = useState<string | null>(null);
  const [typeFilter, setTypeFilter] = useState<"all" | "RBC" | "WBC" | "Platelets">("all");
  const [onlyFlagged, setOnlyFlagged] = useState(false);
  // Cells marked in the gallery, handed to the decision form as corrections.
  const [correctionRequest, setCorrectionRequest] = useState<{ ids: string[]; nonce: number } | null>(null);

  const detail = useQuery({ queryKey: ["case", caseId], queryFn: () => api.getCase(caseId) });
  const bundle = useQuery({ queryKey: ["bundle", caseId], queryFn: () => api.getBundle(caseId) });
  // Only fetched for roles that may read it. A lab technician deliberately
  // cannot, so firing this unconditionally meant a 403 on every case they
  // opened and an empty table with no explanation of why.
  const canReadAudit = can("audit:read");
  const audit = useQuery({
    queryKey: ["audit", caseId],
    queryFn: () => api.listAudit(caseId),
    enabled: canReadAudit,
  });

  const cells = bundle.data?.cells_analysis ?? [];

  // Resolved before the early returns below: hooks must not sit behind a
  // branch. In real-backend mode the artifact needs a bearer token, which an
  // <img src> cannot carry, so it is fetched and handed over as a blob.
  const sourceArtifactId = bundle.data?.artifacts.find(
    (artifact) => artifact.kind === "source_image",
  )?.artifact_id;
  const resolvedImage = caseImage(caseId, sourceArtifactId);
  const { url: smearUrl } = useArtifactUrl(caseId, resolvedImage.artifactId, resolvedImage.url);
  const smearImage = { ...resolvedImage, url: smearUrl };
  // Measured lazily: only once the tab is opened does the passport run.
  const [qualityRequested, setQualityRequested] = useState(tab === "quality");
  const passport = useQualityGate(qualityRequested && smearUrl ? smearUrl : null);

  // A later ?tab= on the same case (the demo tour, a pasted link) switches the
  // tab in place; the page is not remounted for a query-string change.
  useEffect(() => {
    if (!requestedTab || !TABS.some((t) => t.id === requestedTab)) return;
    setTab(requestedTab);
    if (requestedTab === "quality") setQualityRequested(true);
  }, [requestedTab]);

  // ?cell=CELL_ID opens that cell's evidence card, so a reviewer can send a
  // colleague one cell rather than the whole case.
  const requestedCell = searchParams.get("cell");
  useEffect(() => {
    if (!requestedCell) return;
    setSelectedCell(requestedCell);
    if (!requestedTab) setTab("evidence");
  }, [requestedCell, requestedTab]);
  const bundleReady = Boolean(bundle.data);
  useEffect(() => {
    if (!requestedCell || selectedCell !== requestedCell || !bundleReady) return;
    const id = window.setTimeout(
      () => document.getElementById("cell-detail")?.scrollIntoView({ block: "start" }),
      60,
    );
    return () => window.clearTimeout(id);
  }, [requestedCell, selectedCell, bundleReady]);

  const filteredCells = useMemo(
    () =>
      cells.filter(
        (c) =>
          (typeFilter === "all" || c.canonical_type === typeFilter) &&
          (!onlyFlagged || c.review_required),
      ),
    [cells, typeFilter, onlyFlagged],
  );

  if (detail.isLoading) {
    return (
      <Page title="Кейс">
        <Loading />
      </Page>
    );
  }

  // Only a missing case is "not found". A case whose analysis failed, or is
  // still running, has no bundle yet — reporting that as a missing case hides
  // the failure and leaves the operator with nothing to act on.
  if (!detail.data) {
    return (
      <Page title="Кейс не найден">
        <Empty>Кейс недоступен или не существует</Empty>
      </Page>
    );
  }

  // A refused bundle is not a missing bundle. Reporting "no revision
  // published" to a role that simply may not read clinical evidence states
  // something false about the case itself.
  if (bundle.error instanceof ApiError && bundle.error.status === 403) {
    return <CaseWithoutClinicalAccess detail={detail.data} />;
  }

  if (!bundle.data) {
    return <CaseWithoutBundle detail={detail.data} loading={bundle.isLoading} />;
  }

  const c = detail.data;
  const b = bundle.data;
  const consensus = b.consensus_summary;
  const quality = b.quality_summary;
  const isRed = c.consensus_status === "Red";
  const selected = cells.find((x) => x.cell_id === selectedCell) ?? null;

  return (
    <Page
      title={c.case_id}
      subtitle={`Образец ${c.sample_id} · пациент ${c.patient_pseudonym} · микроскоп ${c.microscope_id} · ${absolute(c.created_at)}`}
      actions={
        isRed ? (
          <Link
            to={`/app/panic?case=${c.case_id}`}
            className="flex items-center gap-2 rounded-md border px-4 py-2 text-[13px] font-medium"
            style={{
              borderColor: "var(--color-consensus-red)",
              color: "var(--color-consensus-red)",
              backgroundColor: "var(--color-consensus-red-dim)",
            }}
          >
            <ShieldAlert size={14} strokeWidth={1.75} />
            Panic Room
          </Link>
        ) : (
          can("council:run") && (
            <Link
              to={`/app/ask?case=${c.case_id}`}
              className="flex items-center gap-2 rounded-md border border-slate-elevated px-4 py-2 text-[13px] text-fog hover:text-bone"
            >
              <MessageSquareText size={14} strokeWidth={1.5} />
              Спросить по кейсу
            </Link>
          )
        )
      }
    >
      {/* ------------------------------------------------------ status bar */}
      <Card className="mb-5">
        <div className="flex flex-wrap items-start justify-between gap-6">
          <div>
            <StatusBadge status={c.consensus_status} size="lg" />
            <p className="mt-3 max-w-[62ch] text-[13px] leading-relaxed text-fog">
              {statusOf(c.consensus_status).meaning}
            </p>
            <p className="mt-1.5 max-w-[62ch] text-[12px] leading-relaxed text-smoke">
              {statusOf(c.consensus_status).action}
            </p>
          </div>

          <dl className="grid grid-cols-2 gap-x-8 gap-y-2.5 text-[12px]">
            {[
              ["Качество решения", consensus.decision_quality],
              ["Техническое согласие", consensus.technical_agreement],
              ["Оба стека завершились", consensus.both_brains_completed ? "да" : "нет"],
              ["Правило слияния", consensus.fusion_rule],
              ["Усреднение вероятностей", consensus.probabilities_averaged ? "да" : "нет"],
              ["Изменяемо LLM", consensus.immutable_by_llm ? "нет" : "да"],
            ].map(([label, value]) => (
              <div key={label as string}>
                <dt className="label-caps">{label}</dt>
                <dd className="mt-0.5 font-mono text-bone [overflow-wrap:anywhere]">{String(value)}</dd>
              </div>
            ))}
          </dl>
        </div>
      </Card>

      {/* Sits under the status bar, not in the header actions: exporting is a
          deliberate archival act, not the thing a doctor opening a Red case
          should reach for first. */}
      <Card className="mb-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="max-w-[58ch]">
            <span className="label-caps">Выгрузка кейса</span>
            <p className="mt-1 text-[12px] leading-relaxed text-smoke">
              Собирается из запечатанного Case Bundle — модели и консилиум
              заново не запускаются, значения тождественны показанным здесь.
            </p>
          </div>
          <CaseExport caseId={c.case_id} />
        </div>
      </Card>

      <CouncilSummary caseId={c.case_id} />

      {/* ----------------------------------------------------------- tabs */}
      <div className="-mx-4 mb-6 flex gap-6 overflow-x-auto border-b border-slate-elevated px-4 sm:mx-0 sm:px-0">
        {TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => {
              setTab(t.id);
              if (t.id === "quality") setQualityRequested(true);
            }}
            className={clsx(
              "-mb-px shrink-0 whitespace-nowrap border-b pb-2.5 text-[13px] transition-colors",
              tab === t.id
                ? "border-bone text-bone"
                : "border-transparent text-fog hover:text-bone",
            )}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* ------------------------------------------------------- overview */}
      {tab === "overview" && (
        <div className="grid gap-6 lg:grid-cols-[1fr_400px]">
          <div className="space-y-6">
            <div>
              <SectionTitle hint="Каждая причина ссылается на конкретные доказательства.">
                Почему такой статус
              </SectionTitle>
              <div className="space-y-2">
                {consensus.reasons.map((reason) => (
                  <div
                    key={reason.reason_id}
                    className="rounded-lg border border-slate-elevated bg-graphite-card p-4"
                    style={
                      reason.severity === "critical"
                        ? { borderColor: "var(--color-consensus-red)" }
                        : undefined
                    }
                  >
                    <div className="flex items-center gap-2.5">
                      <code className="text-[11px] text-fog">{reason.code}</code>
                      <Chip>{reason.severity}</Chip>
                    </div>
                    <p className="mt-2 text-[13px] leading-relaxed text-bone">{reason.message}</p>
                    {/* A reason about the module as a whole cites no single
                        cell; offering "open 0 pieces of evidence" read as a bug. */}
                    {reason.evidence_refs.length > 0 ? (
                      <button
                        onClick={() => {
                          setTab("evidence");
                          setSelectedCell(reason.evidence_refs[0] ?? null);
                          setOnlyFlagged(true);
                        }}
                        className="mt-2.5 text-[12px] text-voltage-blue hover:underline"
                      >
                        Открыть доказательства ({reason.evidence_refs.length}) →
                      </button>
                    ) : (
                      <p className="mt-2.5 text-[11px] text-smoke">
                        Относится к модулю в целом, а не к отдельной клетке.
                      </p>
                    )}
                  </div>
                ))}
              </div>
            </div>

            <Card>
              <SectionTitle hint="Знаменатель — только клетки, по которым оба стека дали один класс.">
                Лейкоцитарная формула
              </SectionTitle>
              <div className="space-y-2.5">
                {consensus.wbc_formula.classes.map((name) => {
                  const pct = consensus.wbc_formula.class_percentages[name] ?? 0;
                  const count = consensus.wbc_formula.class_counts[name] ?? 0;
                  return (
                    <div key={name} className="flex items-center gap-3">
                      <span className="w-[92px] shrink-0 text-[12px] text-fog">{name}</span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-elevated">
                        <div
                          className="h-full rounded-full bg-fog"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      <span className="w-[76px] shrink-0 text-right font-mono text-[12px] tabular-nums text-bone">
                        {percent(pct)}
                      </span>
                      <span className="w-[26px] shrink-0 text-right font-mono text-[11px] text-smoke">
                        {count}
                      </span>
                    </div>
                  );
                })}
              </div>
              <p className="mt-4 text-[11px] text-smoke">
                Знаменатель строгого консенсуса: {consensus.wbc_formula.denominator} клеток
                {" · "}
                {consensus.wbc_formula.adequate ? "достаточно" : "недостаточно для устойчивой оценки"}
              </p>
              <button
                onClick={() => setTab("precision")}
                className="mt-2 text-[12px] text-voltage-blue hover:underline"
              >
                Доверительные интервалы и сколько клеток нужно →
              </button>
            </Card>

            <Card>
              <SectionTitle>Анемический сигнал</SectionTitle>
              <div className="grid grid-cols-3 gap-4">
                {[
                  ["PyTorch", patchShare(b.patches_analysis, "pytorch_brain")],
                  ["Keras", patchShare(b.patches_analysis, "keras_brain")],
                  ["Всего патчей", String(b.patches_analysis.length)],
                ].map(([label, value]) => (
                  <div key={label}>
                    <Label>{label}</Label>
                    <div className="mt-1 font-mono text-[22px] tabular-nums text-bone">{value}</div>
                  </div>
                ))}
              </div>
              <p className="mt-4 text-[11px] leading-relaxed text-smoke">
                Выявлен анемический image-pattern. Требуется сопоставление с ОАК
                и ручной оценкой. Вероятности двух стеков не усредняются.
              </p>
            </Card>
          </div>

          {/* -------------------------------------------------- side rail */}
          <div className="space-y-4">
            {smearImage.url && (
              <button
                onClick={() => setTab("map")}
                className="group block w-full overflow-hidden rounded-lg border border-slate-elevated bg-obsidian text-left"
                title="Открыть карту клеток"
              >
                <img
                  src={smearImage.url}
                  alt="Снимок мазка"
                  className="aspect-[4/3] w-full object-cover opacity-90 transition-opacity group-hover:opacity-100"
                />
                <div className="flex items-center justify-between px-3.5 py-2.5 text-[12px]">
                  <span className="text-fog">Снимок · {cells.length} объектов</span>
                  <span className="text-voltage-blue group-hover:underline">Карта клеток →</span>
                </div>
              </button>
            )}
            <Card>
              <SectionTitle>Найдено объектов</SectionTitle>
              <div className="grid grid-cols-3 gap-3">
                {Object.entries(quality.cell_counts).map(([type, count]) => (
                  <div key={type}>
                    <Label>{type}</Label>
                    <div className="mt-1 font-mono text-[26px] tabular-nums text-bone">{count}</div>
                  </div>
                ))}
              </div>
            </Card>

            <CaseTrustCard cells={cells} patches={b.patches_analysis} />

            <Card>
              <SectionTitle>Качество материала</SectionTitle>
              <dl className="space-y-2 text-[12px]">
                {[
                  ["Общая оценка", quality.overall_quality],
                  ["Снимок читается", quality.input_readable ? "да" : "нет"],
                  ["Полнота анализа", quality.analysis_completeness],
                  ["Адекватность детектора", quality.detector_adequacy],
                  ["Адекватность формулы", quality.formula_adequacy],
                  ["Нечитаемых кропов", String(quality.unreadable_crop_count)],
                ].map(([label, value]) => (
                  <div key={label} className="flex justify-between gap-4 border-b border-slate-elevated pb-2 last:border-0">
                    <dt className="text-fog">{label}</dt>
                    <dd className="text-right font-mono text-bone">{value}</dd>
                  </div>
                ))}
              </dl>
            </Card>

            <div className="space-y-2">
              <Label>Медицинские ограничения</Label>
              {quality.warnings.map((w) => (
                <Notice key={w.code} tone="limitation">
                  <code className="text-[10px] text-smoke">{w.code}</code>
                  <div className="mt-1">{w.message}</div>
                </Notice>
              ))}
            </div>

            <Card>
              <SectionTitle>ОАК</SectionTitle>
              <dl className="grid grid-cols-3 gap-3 text-[12px]">
                {Object.entries(c.cbc).map(([key, value]) => (
                  <div key={key}>
                    <dt className="label-caps">{key}</dt>
                    <dd className="mt-0.5 font-mono text-bone">{value ?? "—"}</dd>
                  </div>
                ))}
              </dl>
            </Card>

            {c.scan_id && (
              <Card>
                <SectionTitle hint="Это одно поле стекла. Статус всего скана считается по всем его полям.">
                  Скан
                </SectionTitle>
                <Link to={`/app/scans/${c.scan_id}`} className="font-mono text-[13px] text-voltage-blue hover:underline">
                  {c.scan_id}
                </Link>
                <span className="ml-2 text-[12px] text-fog">· поле {c.field_index}</span>
              </Card>
            )}

            {c.acquisition && (
              <Card>
                <SectionTitle hint="Как снято поле: прибор, положение столика, резкость, калибровка и скан вокруг него.">
                  Паспорт съёмки
                </SectionTitle>
                <dl className="grid grid-cols-2 gap-3 text-[12px]">
                  {[
                    ["Кибердек", c.acquisition.device_id],
                    ["Скан", c.acquisition.scan.scan_id],
                    ["Поле", `r${c.acquisition.field.row} c${c.acquisition.field.col}`],
                    ["Столик XYZ, шаги", c.acquisition.field.stage_xyz_steps.join(" / ")],
                    ["Резкость", c.acquisition.sharpness.toFixed(1)],
                    ["Масштаб", `${c.acquisition.calibration.um_per_px} мкм/пикс`],
                    ["Полей принято", `${c.acquisition.scan.fields_accepted} из ${c.acquisition.scan.fields_captured}`],
                    [
                      "Лейкоцитов на кибердеке",
                      c.acquisition.scan.wbc_target
                        ? `${c.acquisition.scan.wbc_counted ?? 0} из ${c.acquisition.scan.wbc_target}`
                        : "умная остановка выключена",
                    ],
                  ].map(([label, value]) => (
                    <div key={label}>
                      <dt className="label-caps">{label}</dt>
                      <dd className="mt-0.5 font-mono text-bone">{value}</dd>
                    </div>
                  ))}
                </dl>
                <p className="mt-3 text-[11px] text-smoke">
                  SHA-256 кадра в паспорте совпал со снимком при загрузке. Подсчёт кибердека — ориентир для остановки
                  скана, в отчёт идут подсчёты моделей.
                </p>
              </Card>
            )}

            <Card>
              <SectionTitle>Целостность</SectionTitle>
              <dl className="space-y-2 text-[11px]">
                {[
                  ["Bundle SHA-256", b.integrity.bundle_content_sha256],
                  ["Ревизия", `#${b.bundle_revision}`],
                  ["Analysis ID", b.analysis_id],
                  ["Model registry", c.analyses[0]?.model_registry_sha256 ?? "—"],
                  ["Исходный снимок", c.source_image_sha256],
                ].map(([label, value]) => (
                  <div key={label as string}>
                    <dt className="label-caps">{label}</dt>
                    <dd className="mt-0.5 break-all font-mono text-fog">{shortHash(value as string, 32)}</dd>
                  </div>
                ))}
              </dl>
            </Card>
          </div>
        </div>
      )}

      {/* ------------------------------------------------------ precision */}
      {tab === "precision" && (
        <Suspense fallback={<Loading label="Расчёт точности" />}>
          <PrecisionPanel bundle={b} />
        </Suspense>
      )}

      {/* -------------------------------------------------- image passport */}
      {tab === "quality" && (
        <div className="grid gap-6 lg:grid-cols-[1fr_440px]">
          <div className="overflow-hidden rounded-lg border border-slate-elevated bg-obsidian">
            {smearImage.url ? (
              <img src={smearImage.url} alt="Исходный снимок мазка" className="w-full object-contain" />
            ) : (
              <Empty>Исходный снимок недоступен</Empty>
            )}
          </div>
          <div className="space-y-4">
            <QualityGatePanel
              title="Паспорт снимка"
              report={passport.report}
              loading={passport.loading || (!passport.report && !passport.error && Boolean(smearImage.url))}
              error={passport.error}
            />
            <Notice>
              Паспорт пересчитывается из запечатанного исходника и не меняет статус консенсуса. Он
              объясняет, насколько можно доверять входу: размытый или засвеченный кадр снижает
              надёжность любого модельного вывода.
            </Notice>
          </div>
        </div>
      )}

      {/* -------------------------------------------------- evidence chain */}
      {tab === "evidence" && (
        <div>
          <div className="mb-4 flex flex-wrap items-center gap-1.5">
            {(["all", "RBC", "WBC", "Platelets"] as const).map((t) => (
              <button
                key={t}
                onClick={() => setTypeFilter(t)}
                className={clsx(
                  "rounded-md border px-3 py-1.5 text-[12px] transition-colors",
                  typeFilter === t
                    ? "border-bone/70 bg-slate-elevated text-bone"
                    : "border-slate-elevated text-fog hover:text-bone",
                )}
              >
                {t === "all" ? "Все типы" : t}
              </button>
            ))}
            <button
              onClick={() => setOnlyFlagged(!onlyFlagged)}
              className={clsx(
                "rounded-md border px-3 py-1.5 text-[12px] transition-colors",
                onlyFlagged
                  ? "border-bone/70 bg-slate-elevated text-bone"
                  : "border-slate-elevated text-fog hover:text-bone",
              )}
            >
              Только помеченные
            </button>
            <span className="ml-auto font-mono text-[11px] text-smoke">
              {filteredCells.length} из {cells.length}
            </span>
          </div>

          <div className="rounded-lg border border-slate-elevated bg-graphite-card px-5 pt-4">
            <Table>
              <thead>
                <tr>
                  <Th>ID</Th>
                  <Th>Кроп</Th>
                  <Th>Тип</Th>
                  <Th>bbox</Th>
                  <Th>P(sickle) PT / KR</Th>
                  <Th>P(oval) PT / KR</Th>
                  <Th>P(ALL) PT / KR</Th>
                  <Th>WBC формула</Th>
                  <Th>Platelet MSE</Th>
                  <Th>Статус</Th>
                  <Th>Флаги</Th>
                </tr>
              </thead>
              <tbody>
                {filteredCells.slice(0, 60).map((cell) => {
                  const isRbc = cell.canonical_type === "RBC";
                  const isWbc = cell.canonical_type === "WBC";
                  const isPlt = cell.canonical_type === "Platelets";
                  return (
                    <tr
                      key={cell.cell_id}
                      onClick={() => setSelectedCell(cell.cell_id)}
                      className={clsx(
                        "cursor-pointer transition-colors hover:bg-slate-elevated",
                        selectedCell === cell.cell_id && "bg-slate-elevated",
                      )}
                    >
                      <Td className="font-mono text-[12px] text-bone">{cell.display_id}</Td>
                      <Td>
                        <CellCrop cell={cell} size={36} imageUrl={smearImage.url} />
                      </Td>
                      <Td className="text-[12px] text-fog">{cell.canonical_type}</Td>
                      <Td className="font-mono text-[10px] text-smoke">
                        {cell.canonical_bbox_xyxy.join(",")}
                      </Td>
                      <Td>
                        {isRbc ? (
                          <span className="flex gap-2">
                            <EvidenceTriple score={score(cell, "rbc_shape", "sickle", "pytorch_brain")} threshold={thresholdOf(cell, "rbc_shape", "sickle")} compact />
                            <EvidenceTriple score={score(cell, "rbc_shape", "sickle", "keras_brain")} compact />
                          </span>
                        ) : <span className="text-smoke">—</span>}
                      </Td>
                      <Td>
                        {isRbc ? (
                          <span className="flex gap-2">
                            <EvidenceTriple score={score(cell, "rbc_shape", "oval", "pytorch_brain")} threshold={thresholdOf(cell, "rbc_shape", "oval")} compact />
                            <EvidenceTriple score={score(cell, "rbc_shape", "oval", "keras_brain")} compact />
                          </span>
                        ) : <span className="text-smoke">—</span>}
                      </Td>
                      <Td>
                        {isWbc ? (
                          <span className="flex gap-2">
                            <EvidenceTriple score={score(cell, "leukemia", "all", "pytorch_brain")} threshold={thresholdOf(cell, "leukemia", "all")} compact />
                            <EvidenceTriple score={score(cell, "leukemia", "all", "keras_brain")} compact />
                          </span>
                        ) : <span className="text-smoke">—</span>}
                      </Td>
                      <Td className="text-[12px] text-fog">
                        {isWbc ? (acceptedClass(cell, "pytorch_brain") ?? "исключён blast-gate") : "—"}
                      </Td>
                      <Td>
                        {isPlt ? (
                          <EvidenceTriple
                            score={score(cell, "platelet_autoencoder", "reconstruction_mse", "pytorch_brain")}
                            threshold={thresholdOf(cell, "platelet_autoencoder", "anomaly")}
                            compact
                          />
                        ) : <span className="text-smoke">—</span>}
                      </Td>
                      <Td>
                        <StatusBadge
                          status={cell.fused_cell_status as "Green" | "Yellow" | "Red"}
                          size="sm"
                        />
                      </Td>
                      <Td>
                        <span className="flex flex-wrap gap-1">
                          {cell.reason_codes.map((code) => (
                            <code key={code} className="text-[9px] text-smoke">{code}</code>
                          ))}
                        </span>
                      </Td>
                    </tr>
                  );
                })}
              </tbody>
            </Table>
            {filteredCells.length > 60 && (
              <p className="py-3 text-[11px] text-smoke">
                Показаны первые 60 из {filteredCells.length}. Используйте фильтры.
              </p>
            )}
          </div>

          {selected && (
            <div id="cell-detail" className="scroll-mt-6">
              <CellDetail
                cell={selected}
                models={b.model_runs}
                imageUrl={smearImage.url}
              />
            </div>
          )}
        </div>
      )}

      {/* --------------------------------------------------- cell gallery */}
      {tab === "gallery" && (
        <div className="space-y-5">
          <CellGallery
            cells={cells}
            imageUrl={smearImage.url}
            selectedId={selectedCell}
            onSelect={setSelectedCell}
            canCorrect={can("review:submit")}
            onSendToReview={(ids) => {
              setCorrectionRequest({ ids, nonce: Date.now() });
              setTab("reviews");
            }}
          />
          {selected && (
            <CellDetail cell={selected} models={b.model_runs} imageUrl={smearImage.url} />
          )}
        </div>
      )}

      {/* ------------------------------------------------------- cell map */}
      {tab === "map" && (
        <div className="grid gap-5 lg:grid-cols-[1fr_360px]">
          <SmearCanvas
            cells={cells}
            selectedId={selectedCell}
            onSelect={setSelectedCell}
            filter={onlyFlagged ? "flagged" : "all"}
            className="aspect-[3/2]"
            imageUrl={smearImage.url}
            synthetic={!smearImage.detectionsAreReal}
          />
          <div className="space-y-4">
            <Card>
              <SectionTitle hint="Клик по рамке на мазке открывает клетку здесь.">
                Выбранная клетка
              </SectionTitle>
              {selected ? (
                <div className="space-y-3">
                  <div className="flex items-center gap-3">
                    <CellCrop cell={selected} size={72} imageUrl={smearImage.url} />
                    <div>
                      <div className="font-mono text-[16px] text-bone">{selected.display_id}</div>
                      <div className="text-[12px] text-fog">{selected.canonical_type}</div>
                      <div className="mt-1.5">
                        <StatusBadge status={selected.fused_cell_status as "Green" | "Yellow" | "Red"} size="sm" />
                      </div>
                    </div>
                  </div>
                  <dl className="space-y-2 text-[11px]">
                    <div>
                      <dt className="label-caps">Cell ID</dt>
                      <dd className="font-mono text-fog">{selected.cell_id}</dd>
                    </div>
                    <div>
                      <dt className="label-caps">bbox (x1,y1,x2,y2)</dt>
                      <dd className="font-mono text-fog">{selected.canonical_bbox_xyxy.join(", ")}</dd>
                    </div>
                  </dl>
                </div>
              ) : (
                <Empty>Клетка не выбрана</Empty>
              )}
            </Card>
            <Notice>
              Невыделенные объекты нарисованы тонкой линией, а не скрыты: каждый
              обнаруженный объект должен оставаться доступным для проверки.
            </Notice>
          </div>
        </div>
      )}

      {/* -------------------------------------------------------- reviews */}
      {tab === "reviews" && (
        <ReviewPanel
          caseId={c.case_id}
          analysisId={c.analyses[0]?.id ?? ""}
          consensusStatus={c.consensus_status}
          bundleHash={b.integrity.bundle_content_sha256}
          existing={c.reviews}
          cells={cells}
          imageUrl={smearImage.url}
          correctionRequest={correctionRequest}
        />
      )}

      {/* -------------------------------------------------------- council */}
      {tab === "council" && <CouncilPanel caseId={c.case_id} />}

      {/* ---------------------------------------------------------- audit */}
      {tab === "audit" && !canReadAudit && (
        <Empty>
          Журнал аудита доступен ролям с правом «audit:read» — аудитору и
          администратору. Разделение обязанностей: тот, кто подписывает кейсы,
          не проверяет собственный след.
        </Empty>
      )}

      {tab === "audit" && canReadAudit && (
        <div className="rounded-lg border border-slate-elevated bg-graphite-card px-5 pt-4">
          <Table>
            <thead>
              <tr>
                <Th>Время</Th>
                <Th>Актор</Th>
                <Th>Действие</Th>
                <Th>Объект</Th>
                <Th>Детали</Th>
              </tr>
            </thead>
            <tbody>
              {(audit.data?.items ?? []).map((entry) => (
                <tr key={entry.id}>
                  <Td className="whitespace-nowrap font-mono text-[11px] text-smoke">
                    {absolute(entry.created_at)}
                  </Td>
                  <Td>
                    <div className="text-[12px] text-fog">{entry.actor_type}</div>
                    <div className="font-mono text-[10px] text-smoke">{entry.actor_id}</div>
                  </Td>
                  <Td>
                    <code className="text-[11px] text-bone">{entry.action}</code>
                  </Td>
                  <Td className="font-mono text-[11px] text-fog">{entry.entity_id}</Td>
                  <Td className="font-mono text-[10px] text-smoke">
                    {entry.payload ? JSON.stringify(entry.payload) : "—"}
                  </Td>
                </tr>
              ))}
            </tbody>
          </Table>
          <p className="py-4 text-[11px] text-smoke">
            Журнал только пополняется. Прошлое событие нельзя отредактировать или
            удалить; исправление оформляется новым компенсирующим событием.
          </p>
        </div>
      )}
    </Page>
  );
}

/* --------------------------------------- case with no published bundle */

/**
 * A case that has not produced a bundle: still queued, running, or failed.
 *
 * The failure text is shown verbatim because it is usually actionable — a
 * rejected identifier, a missing image, an exhausted retry — and hiding it
 * behind "not found" is what makes the product feel broken.
 */
function CaseWithoutBundle({
  detail,
  loading,
}: {
  detail: CaseDetail;
  loading: boolean;
}) {
  const queryClient = useQueryClient();
  const { can } = useSession();
  const analysis = detail.analyses[0];
  const failed = analysis?.state === "failed" || detail.lifecycle_status === "failed";
  const running =
    analysis?.state === "queued" ||
    analysis?.state === "running_inference" ||
    analysis?.state === "building_bundle";

  const rerun = useMutation({
    mutationFn: () => api.rerunAnalysis(detail.case_id),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["case", detail.case_id] });
      void queryClient.invalidateQueries({ queryKey: ["bundle", detail.case_id] });
    },
  });

  return (
    <Page
      title={detail.case_id}
      subtitle={`Образец ${detail.sample_id} · пациент ${detail.patient_pseudonym} · микроскоп ${detail.microscope_id} · ${absolute(detail.created_at)}`}
    >
      <Card className="mb-5">
        <div className="flex flex-wrap items-start justify-between gap-6">
          <div className="max-w-[70ch]">
            <Chip>{failed ? "анализ не завершён" : running ? "анализ выполняется" : "нет результата"}</Chip>
            <h2 className="mt-3 font-display text-[22px] leading-snug text-bone">
              {failed
                ? "Case Bundle не опубликован"
                : running
                  ? "Twin Brain ещё работает"
                  : "Результат недоступен"}
            </h2>
            <p className="mt-2 text-[13px] leading-relaxed text-fog">
              {failed
                ? "Кейс существует, снимок сохранён, но анализ завершился ошибкой. Модельного вывода по нему нет — статус консенсуса не присвоен."
                : running
                  ? "Оба стека обрабатывают мазок последовательно. Экран обновится сам."
                  : "Для этого кейса ещё нет опубликованной ревизии Case Bundle."}
            </p>
          </div>

          <dl className="grid gap-2.5 text-[12px]">
            {[
              ["Состояние анализа", analysis?.state ?? "—"],
              ["Попыток", String(analysis?.attempts ?? 0)],
              ["Этап кейса", detail.lifecycle_status],
            ].map(([label, value]) => (
              <div key={label}>
                <dt className="label-caps">{label}</dt>
                <dd className="mt-0.5 font-mono text-bone">{value}</dd>
              </div>
            ))}
          </dl>
        </div>
      </Card>

      {analysis?.error_message && (
        <div className="mb-5">
          <SectionTitle hint="Сообщение воркера, без изменений.">
            Причина сбоя
          </SectionTitle>
          <div
            className="rounded-lg border bg-graphite-card p-4"
            style={{ borderColor: "var(--color-consensus-red)" }}
          >
            <pre className="overflow-x-auto whitespace-pre-wrap font-mono text-[12px] leading-relaxed text-bone">
              {analysis.error_message}
            </pre>
          </div>
        </div>
      )}

      {loading && <Loading label="Проверка наличия бандла" />}

      <div className="flex flex-wrap gap-2">
        {can("analysis:run") && (
          <Button
            variant="ghost"
            disabled={rerun.isPending || running}
            onClick={() => rerun.mutate()}
          >
            <RefreshCw size={13} strokeWidth={1.5} />
            {rerun.isPending ? "Постановка в очередь…" : "Повторить анализ"}
          </Button>
        )}
        <Link
          to="/app/cases"
          className="inline-flex items-center rounded-md border border-slate-elevated px-4 py-2 text-[13px] text-fog hover:text-bone"
        >
          К списку кейсов
        </Link>
      </div>

      {rerun.isError && (
        <div className="mt-4">
          <Notice tone="limitation">
            {rerun.error instanceof ApiError
              ? rerun.error.message
              : "Не удалось поставить анализ в очередь."}
          </Notice>
        </div>
      )}
      {rerun.isSuccess && (
        <div className="mt-4">
          <Notice>Анализ поставлен в очередь. Обновите страницу через минуту.</Notice>
        </div>
      )}

      <div className="mt-6">
        <Notice>
          Исходный снимок и запись о кейсе сохранены. Повторный анализ создаёт
          новый запуск, а не переписывает предыдущий: история попыток остаётся в
          журнале аудита.
        </Notice>
      </div>
    </Page>
  );
}

/**
 * The case exists and has a result — this role may not read the evidence.
 *
 * Administration is not a clinical privilege (steps.md: "Admin — управляет
 * пользователями, доступами, интеграциями"), so an administrator sees the
 * case and its colour but not the cells behind it. Saying that plainly is the
 * point: the previous screen claimed no Case Bundle had been published, which
 * was a statement about the case, and it was false.
 */
function CaseWithoutClinicalAccess({ detail }: { detail: CaseDetail }) {
  return (
    <Page
      title={detail.case_id}
      subtitle={`Образец ${detail.sample_id} · пациент ${detail.patient_pseudonym} · микроскоп ${detail.microscope_id} · ${absolute(detail.created_at)}`}
    >
      <Card className="mb-5">
        <div className="flex flex-wrap items-start justify-between gap-6">
          <div className="max-w-[70ch]">
            <Chip>нет доступа к доказательствам</Chip>
            <h2 className="mt-3 font-display text-[22px] leading-snug text-bone">
              Клинические данные кейса закрыты для вашей роли
            </h2>
            <p className="mt-2 text-[13px] leading-relaxed text-fog">
              Анализ выполнен, Case Bundle опубликован. Разбор клеток,
              вероятности моделей и снимок мазка доступны только клиническим
              ролям — врачу-гематологу, заведующему лабораторией и аудитору.
            </p>
            <p className="mt-2 text-[12px] leading-relaxed text-smoke">
              Управление пользователями и доступами намеренно не даёт права
              смотреть материал пациента и тем более подтверждать модельный
              сигнал.
            </p>
          </div>

          <div>
            <span className="label-caps">Статус консенсуса</span>
            <div className="mt-2">
              <StatusBadge status={detail.consensus_status} size="lg" />
            </div>
          </div>
        </div>
      </Card>

      <Link
        to="/app/cases"
        className="inline-flex items-center rounded-md border border-slate-elevated px-4 py-2 text-[13px] text-fog hover:text-bone"
      >
        К списку кейсов
      </Link>
    </Page>
  );
}

/* ------------------------------------------------- per-cell evidence card */

function CellDetail({
  cell,
  models,
  imageUrl,
}: {
  cell: CellAnalysis;
  models: { model_run_id: string; model_id: string; model_version: string; framework: string; device: string }[];
  imageUrl: string;
}) {
  const modelOf = (a: ExpertAssessment) => models.find((m) => m.model_run_id === a.model_run_id);
  const [copied, setCopied] = useState(false);
  // A link to this one cell, for a colleague's second look.
  const copyLink = async () => {
    const url = `${window.location.origin}${window.location.pathname}?cell=${encodeURIComponent(cell.cell_id)}`;
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      window.prompt("Ссылка на клетку", url);
    }
  };

  return (
    <Card className="mt-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <SectionTitle hint="Полная цепочка: score → порог → модель → кроп → положение на мазке.">
          Клетка {cell.display_id}
        </SectionTitle>
        <button
          onClick={copyLink}
          className="flex items-center gap-1.5 rounded-md border border-slate-elevated px-3 py-1.5 text-[12px] text-fog transition-colors hover:border-pewter hover:text-bone"
        >
          {copied ? <Check size={13} strokeWidth={1.5} /> : <Link2 size={13} strokeWidth={1.5} />}
          {copied ? "Ссылка скопирована" : "Ссылка на клетку"}
        </button>
      </div>

      <div className="flex flex-wrap gap-6">
        <div className="flex gap-4">
          <CellCrop cell={cell} size={132} imageUrl={imageUrl} />
          <dl className="space-y-2 text-[11px]">
            <div>
              <dt className="label-caps">Cell ID</dt>
              <dd className="font-mono text-fog">{cell.cell_id}</dd>
            </div>
            <div>
              <dt className="label-caps">Тип по YOLO</dt>
              <dd className="font-mono text-fog">{cell.canonical_type}</dd>
            </div>
            <div>
              <dt className="label-caps">Позиция на мазке</dt>
              <dd className="font-mono text-fog">{cell.canonical_bbox_xyxy.join(", ")}</dd>
            </div>
            <div>
              <dt className="label-caps">Финальный статус</dt>
              <dd className="mt-1">
                <StatusBadge status={cell.fused_cell_status as "Green" | "Yellow" | "Red"} size="sm" />
              </dd>
            </div>
          </dl>
        </div>

        <div className="min-w-[420px] flex-1">
          <Table>
            <thead>
              <tr>
                <Th>Стек</Th>
                <Th>Эксперт</Th>
                <Th>Score</Th>
                <Th>Порог</Th>
                <Th>Решение</Th>
                <Th>Модель</Th>
              </tr>
            </thead>
            <tbody>
              {cell.expert_assessments.map((a, i) => {
                const model = modelOf(a);
                const [key, value] = Object.entries(a.scores)[0] ?? ["—", null];
                const threshold = Object.values(a.thresholds)[0];
                return (
                  // sickle and oval can share one evidence_id per brain, so the position keeps rows apart
                  <tr key={`${a.evidence_id}-${i}`}>
                    <Td className="text-[12px] text-fog">
                      {a.brain_id === "pytorch_brain" ? "PyTorch" : "Keras"}
                    </Td>
                    <Td className="text-[12px] text-fog">{a.expert_role}</Td>
                    <Td>
                      <span className="font-mono text-[12px] text-smoke">{key}</span>{" "}
                      <EvidenceTriple score={value as number} compact />
                    </Td>
                    <Td className="font-mono text-[12px] text-smoke">{threshold ?? "—"}</Td>
                    <Td className="text-[12px] text-fog">{a.accepted_label ?? a.decision}</Td>
                    <Td className="font-mono text-[10px] text-smoke">
                      {model ? `${model.model_id} v${model.model_version} · ${model.framework} · ${model.device}` : a.model_run_id}
                    </Td>
                  </tr>
                );
              })}
            </tbody>
          </Table>
        </div>
      </div>
      <CellTrust cell={cell} />
      <CellReference cell={cell} />
    </Card>
  );
}

export { relative };
