import { useMutation } from "@tanstack/react-query";
import { Download, FileSpreadsheet, Upload } from "lucide-react";
import { useRef, useState } from "react";
import {
  Button,
  Card,
  Chip,
  Label,
  Notice,
  SectionTitle,
} from "../components/ui";
import { api, ApiError } from "../lib/api";
import type { ImportReport } from "../lib/types";
import { useSession } from "../store/session";

/**
 * Laboratory CSV imports (Stage 8).
 *
 * The screen is built around one rule: **preview, then apply**. A file is
 * always read as a dry run first, and the apply button does not exist until
 * the preview came back clean. An import writes clinical values in bulk, and
 * the cost of a wrong column mapping is a hundred patients carrying somebody
 * else's haemoglobin — seeing what a file would do is cheap, undoing what it
 * did is not.
 */

type Kind = "cbc" | "prior-studies";

const KINDS: Record<
  Kind,
  { title: string; hint: string; columns: string; note: string }
> = {
  cbc: {
    title: "ОАК для существующих кейсов",
    hint: "Проставляет показатели крови кейсам, которые HemoScan уже проанализировал.",
    columns: "sample_id, hb, mcv, mch, wbc, plt",
    note:
      "Строки сопоставляются по номеру образца. Если образец сняли дважды, " +
      "показатели получат оба кейса: ОАК относится к образцу, а не к снимку. " +
      "Закрытый кейс изменить нельзя — под ним уже стоит подпись.",
  },
  "prior-studies": {
    title: "Прошлые исследования пациентов",
    hint: "Загружает историю, которая была до HemoScan: Time Machine и History Agent начнут её видеть.",
    columns: "patient_pseudonym, collected_at, hb, mcv, mch, wbc, plt, source, note",
    note:
      "Это не кейсы: мазок по ним не анализировался, поэтому у них нет ни " +
      "цвета консенсуса, ни доказательной цепочки. Повторная загрузка того же " +
      "файла ничего не удвоит.",
  },
};

export function Imports() {
  const { can } = useSession();
  if (!can("data:import")) {
    return (
      <Notice tone="limitation">
        Импорт лабораторных данных доступен лаборанту, врачу и заведующему.
        Администратор управляет доступами и клинические значения не вносит.
      </Notice>
    );
  }

  return (
    <div className="space-y-6">
      <div className="max-w-[70ch]">
        <SectionTitle hint="Файл сначала проверяется целиком и только потом применяется.">
          Импорт из лаборатории
        </SectionTitle>
        <p className="text-[12px] leading-relaxed text-smoke">
          Читается выгрузка из анализатора или ЛИС. Понимаются кодировки UTF-8 и
          CP1251, разделители «,» и «;», десятичная запятая и русские названия
          столбцов — то, что обычно и отдаёт Excel.
        </p>
      </div>

      <ImportPanel kind="cbc" />
      <ImportPanel kind="prior-studies" />
    </div>
  );
}

function ImportPanel({ kind }: { kind: Kind }) {
  const meta = KINDS[kind];
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  // Held separately from the mutation result so that choosing a new file
  // clears a stale preview instead of leaving one that describes another file.
  const [preview, setPreview] = useState<ImportReport | null>(null);
  const [applied, setApplied] = useState<ImportReport | null>(null);

  const template = useMutation({
    mutationFn: () => api.importTemplate(kind),
    onSuccess: (blob) => {
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download =
        kind === "cbc" ? "hemoscan_cbc_template.csv" : "hemoscan_prior_studies_template.csv";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
    },
  });

  const run = useMutation({
    mutationFn: ({ target, dryRun }: { target: File; dryRun: boolean }) =>
      api.importCsv(kind, target, dryRun),
    onSuccess: (report) => {
      if (report.applied) {
        setApplied(report);
        setPreview(null);
        setFile(null);
        if (inputRef.current) inputRef.current.value = "";
      } else {
        setPreview(report);
      }
    },
  });

  function choose(next: File | null) {
    setFile(next);
    setPreview(null);
    setApplied(null);
    run.reset();
    if (next) run.mutate({ target: next, dryRun: true });
  }

  return (
    <Card>
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="max-w-[62ch]">
          <div className="flex items-center gap-2.5">
            <FileSpreadsheet size={15} strokeWidth={1.5} className="text-fog" />
            <span className="text-[13px] text-bone">{meta.title}</span>
          </div>
          <p className="mt-2 text-[12px] leading-relaxed text-fog">{meta.hint}</p>
          <p className="mt-2 text-[12px] leading-relaxed text-smoke">{meta.note}</p>
          <div className="mt-2.5">
            <Label>Столбцы</Label>
            <code className="mt-1 block text-[11px] text-fog">{meta.columns}</code>
          </div>
        </div>
        <button
          type="button"
          onClick={() => template.mutate()}
          disabled={template.isPending}
          className="inline-flex items-center gap-2 rounded-md border border-iron-peak px-3 py-1.5 text-[12px] text-fog hover:text-bone"
        >
          <Download size={13} strokeWidth={1.5} />
          {template.isPending ? "Загрузка…" : "Шаблон CSV"}
        </button>
      </div>

      {template.error && (
        <Notice tone="limitation">
          {template.error instanceof ApiError
            ? template.error.message
            : "Не удалось скачать шаблон CSV."}
        </Notice>
      )}

      <div className="mt-4 flex flex-wrap items-center gap-3 border-t border-slate-elevated pt-4">
        <input
          ref={inputRef}
          type="file"
          accept=".csv,text/csv"
          onChange={(event) => choose(event.target.files?.[0] ?? null)}
          className="text-[12px] text-fog file:mr-3 file:rounded-md file:border file:border-iron-peak file:bg-transparent file:px-3 file:py-1.5 file:text-[12px] file:text-fog"
        />
        {run.isPending && <span className="text-[12px] text-smoke">Проверка…</span>}
      </div>

      {run.error && (
        <Notice tone="limitation">
          {run.error instanceof ApiError
            ? run.error.message
            : "Не удалось прочитать файл."}
        </Notice>
      )}

      {preview && <Preview report={preview} />}

      {/* Only offered once the whole file validated. There is no way to apply
          a file with a known bad row: it would be half a blood count table. */}
      {preview?.ok && file && (
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <Button
            onClick={() => run.mutate({ target: file, dryRun: false })}
            disabled={run.isPending || preview.affected === 0}
          >
            <Upload size={13} strokeWidth={1.5} />
            Применить: {preview.affected}
            {kind === "cbc" ? " кейсов" : " записей"}
          </Button>
          <span className="text-[12px] text-smoke">
            Проверка пройдена, ничего ещё не записано.
          </span>
        </div>
      )}

      {applied && (
        <Notice>
          Импорт выполнен: {applied.affected}
          {kind === "cbc" ? " кейсов обновлено" : " записей добавлено"}
          {applied.duplicates > 0 && `, пропущено дубликатов: ${applied.duplicates}`}.
        </Notice>
      )}
    </Card>
  );
}

function Preview({ report }: { report: ImportReport }) {
  return (
    <div className="mt-4 border-t border-slate-elevated pt-4">
      <div className="flex flex-wrap items-center gap-2.5">
        <Chip tone="outline">строк: {report.total_rows}</Chip>
        <Chip tone="outline">
          {report.kind === "cbc" ? "кейсов затронуто" : "новых записей"}: {report.affected}
        </Chip>
        {report.duplicates > 0 && (
          <Chip tone="outline">уже загружено: {report.duplicates}</Chip>
        )}
        {!report.ok && <Chip>ошибок: {report.errors.length}</Chip>}
      </div>

      {report.ignored_columns.length > 0 && (
        <p className="mt-2.5 text-[12px] leading-relaxed text-smoke">
          {/* Shown because a misspelled `hb` is indistinguishable from a column
              we legitimately do not use. */}
          Столбцы не использованы: {report.ignored_columns.join(", ")}. Если среди
          них должен быть показатель — проверьте написание заголовка.
        </p>
      )}

      {!report.ok && (
        <>
          <p className="mt-3 text-[12px] leading-relaxed text-fog">
            Файл не применён целиком: одна нечитаемая строка означает, что
            неизвестно, какие значения оказались бы в системе. Номера строк — как
            в Excel, заголовок это строка 1.
          </p>
          <div className="mt-2.5 max-h-64 overflow-y-auto">
            <table className="w-full text-left text-[12px]">
              <thead className="text-smoke">
                <tr>
                  <th className="py-1 pr-3 font-normal">Строка</th>
                  <th className="py-1 pr-3 font-normal">Столбец</th>
                  <th className="py-1 font-normal">Причина</th>
                </tr>
              </thead>
              <tbody className="text-bone">
                {report.errors.map((error, index) => (
                  <tr key={`${error.row}-${error.column}-${index}`} className="align-top">
                    <td className="py-1 pr-3 font-mono">{error.row}</td>
                    <td className="py-1 pr-3 font-mono text-fog">{error.column || "—"}</td>
                    <td className="py-1 leading-relaxed">{error.message}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

export default Imports;
