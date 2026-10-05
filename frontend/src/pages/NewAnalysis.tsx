import { useMutation } from "@tanstack/react-query";
import { Camera, Check, Cpu, Eye, EyeOff, ImageUp, Layers, ScanEye, ScanLine } from "lucide-react";
import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Page } from "../components/layout/AppShell";
import { Button, Card, Field, Notice, SectionTitle, inputClass } from "../components/ui";
import { api, ApiError } from "../lib/api";
import { registerUploadedImage } from "../lib/caseImages";
import { QualityGatePanel } from "../components/quality/QualityGatePanel";
import { useQualityGate } from "../lib/useQualityGate";

/**
 * Intake. Mirrors POST /api/cases exactly: multipart with image + sample_id +
 * patient_pseudonym + microscope_id, and optional stain/magnification/CBC.
 *
 * The pseudonym field validates client-side against the same rule the backend
 * enforces, so a technician learns immediately that a patient name is not
 * acceptable rather than after the upload round-trips.
 */

/**
 * The Canonical Case Bundle only accepts uppercase hyphenated identifiers
 * (`_safe_contract_id` in the builder). Checking the same shape here means a
 * technician is told immediately, instead of the upload succeeding, the GPU
 * running for twenty seconds, and the case dying in the worker.
 */
const CONTRACT_ID_RULE = /^[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+$/;
const ID_HINT = "Заглавные латинские буквы, цифры и дефисы — например LAB-2026-00122";

const STAGES = [
  { key: "gate", label: "Quality Gate · снимок пригоден?", icon: ScanEye },
  { key: "queued", label: "В очереди", icon: Layers },
  { key: "pytorch", label: "PyTorch Brain №0–6 · cuda:0", icon: Cpu },
  { key: "keras", label: "Keras Brain №8–14 · CPU", icon: Cpu },
  { key: "consensus", label: "Consensus Engine", icon: ScanLine },
  { key: "bundle", label: "Публикация Case Bundle", icon: Layers },
];

/**
 * A sample number in the shape the Case Bundle contract requires.
 *
 * Prefilled rather than left blank: the format is not guessable, and an
 * identifier the builder rejects used to be discovered only after the upload
 * succeeded and the worker had already spent a GPU pass on it.
 */
function newSampleId() {
  const year = new Date().getFullYear();
  const serial = String(Math.floor(Math.random() * 100_000)).padStart(5, "0");
  return `LAB-${year}-${serial}`;
}

function newPseudonym() {
  const token = Math.floor(Math.random() * 0xffff)
    .toString(16)
    .toUpperCase()
    .padStart(4, "0");
  return `PT-${token}`;
}

export function NewAnalysis() {
  const navigate = useNavigate();
  const fileInput = useRef<HTMLInputElement>(null);

  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [sampleId, setSampleId] = useState(newSampleId);
  const [pseudonym, setPseudonym] = useState("");
  const [microscope, setMicroscope] = useState("MIC-01");
  const [stain, setStain] = useState("Романовский–Гимза");
  const [magnification, setMagnification] = useState("100x");
  const [cbc, setCbc] = useState({ hb: "", mcv: "", mch: "", wbc: "", plt: "" });
  const [stage, setStage] = useState(-1);
  const [cameraStreamUrl, setCameraStreamUrl] = useState(
    () => localStorage.getItem("hemoscan.esp32.streamUrl") ?? "",
  );
  const [livePreview, setLivePreview] = useState(false);
  const [acceptRisk, setAcceptRisk] = useState(false);
  const gate = useQualityGate(file);

  // The stock ESP32-CAM firmware serves its MJPEG stream to one client at a
  // time. Leaving the preview open would starve the server's capture and end
  // in a timeout, so any server-side grab closes it first.
  const cameraCheck = useMutation({
    mutationFn: async () => {
      setLivePreview(false);
      await new Promise((r) => setTimeout(r, 250));
      return api.cameraQualityCheck(cameraStreamUrl.trim());
    },
  });

  const pseudonymValid = pseudonym === "" || CONTRACT_ID_RULE.test(pseudonym);
  const sampleValid = sampleId === "" || CONTRACT_ID_RULE.test(sampleId);
  const microscopeValid = CONTRACT_ID_RULE.test(microscope);

  const metadataForm = () => {
    const form = new FormData();
    form.append("sample_id", sampleId);
    form.append("patient_pseudonym", pseudonym);
    form.append("microscope_id", microscope);
    if (stain) form.append("stain", stain);
    if (magnification) form.append("magnification", magnification);
    for (const [key, value] of Object.entries(cbc)) {
      if (value) form.append(key, value);
    }
    return form;
  };

  const showPipelineStages = async () => {
    for (let i = 0; i < STAGES.length; i += 1) {
      setStage(i);
      await new Promise((r) => setTimeout(r, 620));
    }
  };

  const submit = useMutation({
    mutationFn: async () => {
      const form = metadataForm();
      form.append("image", file!);
      await showPipelineStages();
      return api.createCase(form);
    },
    onSuccess: (result) => {
      if (file) registerUploadedImage(result.case.case_id, file);
      navigate(`/app/cases/${result.case.case_id}`);
    },
    onError: () => setStage(-1),
  });

  const cameraSubmit = useMutation({
    mutationFn: async () => {
      setLivePreview(false);
      await showPipelineStages();
      const form = metadataForm();
      form.append("stream_url", cameraStreamUrl.trim());
      return api.captureCameraCase(form);
    },
    onSuccess: (result) => navigate(`/app/cases/${result.case.case_id}`),
    onError: () => setStage(-1),
  });

  const pickFile = (selected: File | undefined) => {
    if (!selected) return;
    setAcceptRisk(false);
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
  };

  const metadataReady = Boolean(
    sampleId && pseudonym && microscope &&
    pseudonymValid && sampleValid && microscopeValid,
  );
  const gateBlocks = gate.report?.verdict === "retake_required" && !acceptRisk;
  const ready = Boolean(file && metadataReady && !gate.loading && !gateBlocks);
  const isPending = submit.isPending || cameraSubmit.isPending;
  const activeError = submit.error ?? cameraSubmit.error;

  if (isPending) {
    return (
      <Page title="Анализ запущен" subtitle="Оба стека обрабатывают мазок последовательно.">
        <Card className="max-w-[640px]">
          <div className="space-y-1">
            {STAGES.map((s, i) => {
              const done = i < stage;
              const active = i === stage;
              return (
                <div
                  key={s.key}
                  className={`flex items-center gap-3 rounded-md px-3 py-3 transition-colors ${
                    active ? "bg-slate-elevated" : ""
                  }`}
                >
                  <span
                    className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full border ${
                      done
                        ? "border-fog text-fog"
                        : active
                          ? "border-bone text-bone"
                          : "border-iron-peak text-smoke"
                    }`}
                  >
                    {done ? <Check size={12} strokeWidth={2} /> : <s.icon size={12} strokeWidth={1.5} />}
                  </span>
                  <span
                    className={`text-[13px] ${
                      done ? "text-fog" : active ? "text-bone" : "text-smoke"
                    }`}
                  >
                    {s.label}
                  </span>
                  {active && (
                    <span className="ml-auto h-1.5 w-1.5 animate-pulse rounded-full bg-bone" />
                  )}
                </div>
              );
            })}
          </div>
          <div className="mt-5">
            <Notice>
              GPU обрабатывает один мазок за раз: PyTorch на cuda:0, затем
              освобождение кэша CUDA, затем Keras на CPU. Параллельный запуск
              привёл бы к конкуренции TensorFlow и PyTorch за 4 ГБ видеопамяти.
            </Notice>
          </div>
        </Card>
      </Page>
    );
  }

  return (
    <Page
      title="Новый анализ"
      subtitle="Загрузка мазка периферической крови и постановка кейса в очередь Twin Brain."
    >
      <div className="grid gap-6 lg:grid-cols-[1fr_380px]">
        <div className="space-y-6">
          <Card>
            <SectionTitle hint="JPEG, PNG или TIFF, минимум 256×256 пикселей, до 64 МБ.">
              Изображение мазка
            </SectionTitle>

            <div
              onClick={() => fileInput.current?.click()}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                pickFile(e.dataTransfer.files[0]);
              }}
              className="cursor-pointer overflow-hidden rounded-lg border border-dashed border-iron-peak transition-colors hover:border-pewter"
            >
              {preview ? (
                <div className="relative">
                  <img src={preview} alt="Предпросмотр мазка" className="h-[300px] w-full object-cover" />
                  <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-obsidian to-transparent px-4 pb-3 pt-8">
                    <span className="font-mono text-[11px] text-fog">{file?.name}</span>
                  </div>
                </div>
              ) : (
                <div className="flex flex-col items-center justify-center gap-3 py-16 text-center">
                  <ImageUp size={26} strokeWidth={1.25} className="text-fog" />
                  <div className="text-[13px] text-bone">Перетащите снимок или нажмите</div>
                  <div className="text-[11px] text-smoke">
                    Файл полностью декодируется при загрузке — повреждённый снимок
                    будет отклонён сразу, а не в воркере через две минуты
                  </div>
                </div>
              )}
            </div>
            <input
              ref={fileInput}
              type="file"
              accept="image/jpeg,image/png,image/tiff"
              className="hidden"
              onChange={(e) => pickFile(e.target.files?.[0])}
            />

            <div className="mt-4 flex items-center justify-between gap-3 rounded-lg border border-slate-elevated bg-slate-deep px-4 py-3">
              <div className="min-w-0 flex-1">
                <div className="text-[12px] text-bone">ESP32-CAM</div>
                <div className="mt-1 text-[11px] text-smoke">
                  Один JPEG будет взят из MJPEG-потока, сохранён и отправлен в анализ. На камере выберите VGA 640×480 или выше.
                </div>
                <input
                  className={`${inputClass} mt-3 font-mono text-[11px]`}
                  value={cameraStreamUrl}
                  onChange={(event) => {
                    const value = event.target.value;
                    setCameraStreamUrl(value);
                    localStorage.setItem("hemoscan.esp32.streamUrl", value);
                  }}
                  placeholder="http://192.168.4.1:81/stream"
                  aria-label="Ссылка на поток ESP32-CAM"
                />
              </div>
              <div className="flex shrink-0 flex-col gap-2">
                <Button
                  variant="ghost"
                  disabled={!metadataReady || !cameraStreamUrl.trim()}
                  onClick={() => cameraSubmit.mutate()}
                >
                  <Camera size={14} strokeWidth={1.5} />
                  Снять кадр
                </Button>
                <Button
                  variant="quiet"
                  disabled={!cameraStreamUrl.trim() || cameraCheck.isPending}
                  onClick={() => cameraCheck.mutate()}
                  title="Взять один кадр и проверить качество, ничего не сохраняя"
                >
                  <ScanEye size={14} strokeWidth={1.5} />
                  {cameraCheck.isPending ? "Проверка…" : "Проверить кадр"}
                </Button>
                <Button
                  variant="quiet"
                  disabled={!cameraStreamUrl.trim()}
                  onClick={() => setLivePreview((v) => !v)}
                >
                  {livePreview ? <EyeOff size={14} strokeWidth={1.5} /> : <Eye size={14} strokeWidth={1.5} />}
                  {livePreview ? "Скрыть поток" : "Живой поток"}
                </Button>
              </div>
            </div>

            {livePreview && cameraStreamUrl.trim() && (
              <div className="mt-3 overflow-hidden rounded-lg border border-slate-elevated">
                {/* MJPEG renders natively in <img>; nothing is sent to the API. */}
                <img
                  src={cameraStreamUrl.trim()}
                  alt="Живой поток ESP32-CAM"
                  className="max-h-[320px] w-full bg-obsidian object-contain"
                />
                <div className="px-3 py-2 text-[11px] text-smoke">
                  Поток идёт прямо из камеры в браузер. Перед съёмкой он закрывается: прошивка ESP32-CAM
                  обслуживает только одного зрителя.
                </div>
              </div>
            )}

            {(cameraCheck.data || cameraCheck.error) && (
              <div className="mt-3">
                <QualityGatePanel
                  title="Quality Gate · кадр камеры"
                  source="server"
                  report={cameraCheck.data ?? null}
                  error={
                    cameraCheck.error instanceof ApiError
                      ? cameraCheck.error.message
                      : cameraCheck.error
                        ? "Не удалось проверить кадр."
                        : null
                  }
                />
              </div>
            )}
          </Card>

          {file && (
            <QualityGatePanel
              title="Quality Gate · загруженный снимок"
              report={gate.report}
              loading={gate.loading}
              error={gate.error}
            />
          )}

          <Card>
            <SectionTitle>Идентификаторы образца</SectionTitle>
            <div className="grid gap-4 sm:grid-cols-2">
              <Field
                label="Sample ID"
                hint={
                  sampleValid
                    ? `Номер физического образца. ${ID_HINT}`
                    : `Недопустимо. ${ID_HINT}`
                }
              >
                <div className="flex gap-2">
                  <input
                    className={`${inputClass} ${!sampleValid ? "border-fog" : ""}`}
                    value={sampleId}
                    onChange={(e) => setSampleId(e.target.value.toUpperCase())}
                    placeholder="LAB-2026-00122"
                  />
                  <button
                    type="button"
                    onClick={() => setSampleId(newSampleId())}
                    className="shrink-0 rounded-md border border-slate-elevated px-3 text-[12px] text-fog hover:text-bone"
                    title="Сгенерировать номер образца"
                  >
                    Сгенерировать
                  </button>
                </div>
              </Field>
              <Field
                label="Псевдоним пациента"
                hint={
                  pseudonymValid
                    ? `Только токен, не ФИО. ${ID_HINT}`
                    : `Недопустимо. ${ID_HINT}. Никогда не вводите ФИО, дату рождения или номер карты.`
                }
              >
                <div className="flex gap-2">
                  <input
                    className={`${inputClass} ${!pseudonymValid ? "border-fog" : ""}`}
                    value={pseudonym}
                    onChange={(e) => setPseudonym(e.target.value.toUpperCase())}
                    placeholder="PT-2D7A"
                  />
                  {/* Deliberately not prefilled like the sample number: a new
                      pseudonym means a new patient. Auto-generating one per
                      upload would scatter one person's history across many
                      patients and empty out Time Machine. */}
                  <button
                    type="button"
                    onClick={() => setPseudonym(newPseudonym())}
                    className="shrink-0 rounded-md border border-slate-elevated px-3 text-[12px] text-fog hover:text-bone"
                    title="Новый пациент"
                  >
                    Новый
                  </button>
                </div>
              </Field>
              <Field label="Микроскоп">
                <select
                  className={inputClass}
                  value={microscope}
                  onChange={(e) => setMicroscope(e.target.value)}
                >
                  {["MIC-01", "MIC-02", "MIC-03"].map((m) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
              </Field>
              <Field label="Окраска">
                <input className={inputClass} value={stain} onChange={(e) => setStain(e.target.value)} />
              </Field>
              <Field label="Увеличение">
                <input
                  className={inputClass}
                  value={magnification}
                  onChange={(e) => setMagnification(e.target.value)}
                />
              </Field>
            </div>
          </Card>

          <Card>
            <SectionTitle hint="Необязательно. Контекст для проверяющего врача.">
              Общий анализ крови
            </SectionTitle>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
              {[
                { key: "hb", label: "HB", unit: "г/л" },
                { key: "mcv", label: "MCV", unit: "фл" },
                { key: "mch", label: "MCH", unit: "пг" },
                { key: "wbc", label: "WBC", unit: "10⁹/л" },
                { key: "plt", label: "PLT", unit: "10⁹/л" },
              ].map((f) => (
                <Field key={f.key} label={`${f.label} · ${f.unit}`}>
                  <input
                    className={inputClass}
                    inputMode="decimal"
                    value={cbc[f.key as keyof typeof cbc]}
                    onChange={(e) => setCbc({ ...cbc, [f.key]: e.target.value })}
                  />
                </Field>
              ))}
            </div>
            <div className="mt-4">
              <Notice>
                Значения ОАК не влияют на модельный статус: валидированного
                правила, связывающего их с цветом консенсуса, не существует.
              </Notice>
            </div>
          </Card>
        </div>

        <div className="space-y-4">
          <Card>
            <SectionTitle>Что произойдёт</SectionTitle>
            <ol className="space-y-3">
              {STAGES.map((s, i) => (
                <li key={s.key} className="flex gap-3 text-[12px]">
                  <span className="font-mono text-smoke">{String(i + 1).padStart(2, "0")}</span>
                  <span className="text-fog">{s.label}</span>
                </li>
              ))}
            </ol>
          </Card>

          {activeError && (
            <Notice tone="limitation">
              {activeError instanceof ApiError
                ? activeError.message
                : "Не удалось создать кейс."}
            </Notice>
          )}

          {gate.report?.verdict === "retake_required" && (
            <label className="flex cursor-pointer gap-2.5 rounded-md border border-slate-elevated bg-obsidian/60 px-3.5 py-3 text-[12px] leading-relaxed text-fog">
              <input
                type="checkbox"
                checked={acceptRisk}
                onChange={(e) => setAcceptRisk(e.target.checked)}
                className="mt-0.5 accent-[var(--color-bone)]"
              />
              Снимок не прошёл Quality Gate. Я понимаю, что результат по нему может быть ненадёжным,
              и всё равно отправляю его в анализ.
            </label>
          )}

          <Button
            variant="ghost"
            className="w-full"
            disabled={!ready}
            onClick={() => submit.mutate()}
          >
            Запустить Twin Brain
          </Button>

          {!ready && (
            <p className="text-center text-[11px] text-smoke">
              {!file
                ? "Загрузите снимок мазка"
                : gate.loading
                  ? "Quality Gate проверяет снимок…"
                  : gateBlocks
                    ? "Переснимите кадр или подтвердите отправку выше"
                    : !sampleValid || !sampleId
                  ? `Sample ID: ${ID_HINT}`
                  : !pseudonymValid || !pseudonym
                    ? `Псевдоним пациента: ${ID_HINT}`
                    : "Заполните обязательные поля"}
            </p>
          )}
        </div>
      </div>
    </Page>
  );
}
