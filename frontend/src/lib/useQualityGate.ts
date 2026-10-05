import { useEffect, useState } from "react";
import { assessImageSource, type GateReport } from "./qualityGate";

/**
 * Run the browser Quality Gate on a file, blob or same-origin URL.
 *
 * The computation is local and synchronous once pixels are decoded (a 640 px
 * frame takes tens of milliseconds), so no request leaves the machine: an
 * operator can judge a photograph before deciding to upload it at all.
 */
export function useQualityGate(source: Blob | string | null | undefined) {
  const [report, setReport] = useState<GateReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setReport(null);
    setError(null);
    if (!source) {
      setLoading(false);
      return;
    }
    setLoading(true);
    (async () => {
      try {
        const blob =
          typeof source === "string" ? await (await fetch(source)).blob() : source;
        const result = await assessImageSource(blob);
        if (!cancelled) setReport(result);
      } catch (cause) {
        if (!cancelled) {
          setError(
            cause instanceof Error
              ? `Не удалось оценить снимок: ${cause.message}`
              : "Не удалось оценить снимок.",
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [source]);

  return { report, error, loading };
}
