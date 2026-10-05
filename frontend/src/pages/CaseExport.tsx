import { useState } from "react";
import { Download, FileJson, FileText, Printer } from "lucide-react";
import { api, ApiError } from "../lib/api";
import { useSession } from "../store/session";

/**
 * Downloading one case (Stage 8).
 *
 * Three buttons, one sealed source. JSON is the Case Bundle itself; HTML is
 * the evidence report rendered from it; PDF is that same HTML printed by the
 * browser — which is why there is no PDF request. A server-side PDF would be a
 * second layout engine's idea of the case, and the point of an archive is that
 * it matches what the clinician actually reviewed.
 *
 * Nothing here re-runs a model or the council: the document is assembled from
 * evidence that was sealed and hashed when the analysis finished.
 */
export function CaseExport({ caseId }: { caseId: string }) {
  const { can } = useSession();
  const [busy, setBusy] = useState<null | "json" | "html" | "pdf">(null);
  const [error, setError] = useState<string | null>(null);

  if (!can("bundle:read")) return null;
  // The report embeds crops and the annotated smear, so it needs the artifact
  // right too. A role without it still gets the bundle.
  const canReport = can("artifact:read");

  async function withBusy(kind: "json" | "html" | "pdf", run: () => Promise<void>) {
    setBusy(kind);
    setError(null);
    try {
      await run();
    } catch (caught) {
      setError(
        caught instanceof ApiError ? caught.message : "Не удалось выгрузить кейс.",
      );
    } finally {
      setBusy(null);
    }
  }

  function save(blob: Blob, filename: string) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    // Released on the next tick: revoking synchronously can cancel the
    // download in some browsers before it has read the blob.
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  }

  return (
    <div className="flex flex-wrap items-center gap-2">
      <button
        type="button"
        disabled={busy !== null}
        onClick={() =>
          withBusy("json", async () =>
            save(await api.exportBundle(caseId), `${caseId}_bundle.json`),
          )
        }
        className="inline-flex items-center gap-2 rounded-md border border-slate-elevated px-3 py-1.5 text-[12px] text-fog hover:text-bone disabled:opacity-50"
        title="Запечатанный Case Bundle — исходные данные без интерпретации"
      >
        <FileJson size={13} strokeWidth={1.5} />
        JSON
      </button>

      {canReport && (
        <>
          <button
            type="button"
            disabled={busy !== null}
            onClick={() =>
              withBusy("html", async () =>
                save(await api.exportReport(caseId), `${caseId}_report.html`),
              )
            }
            className="inline-flex items-center gap-2 rounded-md border border-slate-elevated px-3 py-1.5 text-[12px] text-fog hover:text-bone disabled:opacity-50"
            title="Доказательный отчёт одним файлом, с кропами внутри"
          >
            <FileText size={13} strokeWidth={1.5} />
            HTML
          </button>

          <button
            type="button"
            disabled={busy !== null}
            onClick={() =>
              withBusy("pdf", async () => {
                const blob = await api.exportReport(caseId);
                const url = URL.createObjectURL(blob);
                // Opened in a tab rather than a hidden iframe: the report
                // embeds every crop, and a print dialog that fires before the
                // images decode produces a document full of gaps.
                const tab = window.open(url, "_blank");
                if (!tab) {
                  throw new ApiError(
                    0,
                    "Браузер заблокировал новое окно. Разрешите всплывающие окна или выгрузите HTML и напечатайте его.",
                  );
                }
                tab.addEventListener("load", () => tab.print(), { once: true });
                setTimeout(() => URL.revokeObjectURL(url), 60_000);
              })
            }
            className="inline-flex items-center gap-2 rounded-md border border-slate-elevated px-3 py-1.5 text-[12px] text-fog hover:text-bone disabled:opacity-50"
            title="Откроет отчёт и вызовет печать — сохраните как PDF"
          >
            <Printer size={13} strokeWidth={1.5} />
            PDF
          </button>
        </>
      )}

      {busy && (
        <span className="inline-flex items-center gap-1.5 text-[11px] text-smoke">
          <Download size={12} strokeWidth={1.5} />
          готовим файл…
        </span>
      )}
      {error && <span className="text-[11px] text-consensus-red">{error}</span>}
    </div>
  );
}
