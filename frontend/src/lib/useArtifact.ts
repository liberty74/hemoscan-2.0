import { useEffect, useState } from "react";
import { api, IS_MOCK_MODE } from "./api";

/**
 * Load an authenticated artifact into an object URL.
 *
 * The artifact route requires a bearer token, and an `<img src>` cannot carry
 * one — pointing an image tag straight at `/api/.../artifacts/...` returns 401
 * and renders a broken image. So the bytes are fetched with the header and
 * handed to the browser as a blob instead.
 */
export function useArtifactUrl(
  caseId: string,
  artifactId: string | undefined,
  fallback: string,
  revision?: number | null,
): { url: string; loading: boolean; error: string | null } {
  const [url, setUrl] = useState(fallback);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    // Mock mode serves plain static files; nothing to authenticate.
    if (IS_MOCK_MODE || !artifactId || !caseId) {
      setUrl(fallback);
      return;
    }

    let objectUrl: string | null = null;
    let cancelled = false;
    setUrl(fallback);
    setLoading(true);
    setError(null);

    void (async () => {
      try {
        const blob = await api.getArtifact(caseId, artifactId, revision);
        if (!blob.type.toLowerCase().startsWith("image/") || blob.size === 0) {
          throw new Error(`Unexpected artifact content type: ${blob.type || "unknown"}`);
        }
        if (cancelled) return;
        objectUrl = URL.createObjectURL(blob);
        setUrl(objectUrl);
      } catch (e) {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : "не удалось загрузить снимок");
          setUrl(fallback);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();

    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [caseId, artifactId, fallback, revision]);

  return { url, loading, error };
}
