/**
 * Resolves the smear image for a case, and says whether the detections drawn
 * on top of it actually belong to that image.
 *
 * This must never fall back silently: showing boxes from one image over
 * another breaks the core promise of the Evidence Chain, where a bounding box
 * is supposed to point at the pixels a model actually saw.
 */

import { IS_MOCK_MODE, REAL_DEMO_CASE_ID } from "./api";
import { realDemo } from "./realDemo";

const uploaded = new Map<string, { url: string; name: string }>();

export function registerUploadedImage(caseId: string, file: File) {
  const previous = uploaded.get(caseId);
  if (previous) URL.revokeObjectURL(previous.url);
  uploaded.set(caseId, { url: URL.createObjectURL(file), name: file.name });
}

export interface CaseImage {
  /** Directly usable URL, or a placeholder until the artifact is fetched. */
  url: string;
  /** Set in real-backend mode; resolve it with useArtifactUrl. */
  artifactId?: string;
  /** True when the boxes were produced by a detector run on THIS image. */
  detectionsAreReal: boolean;
  /** No image may be shown at all — the bundle is absent or not readable. */
  unavailable?: boolean;
  name?: string;
}

export function caseImage(caseId: string, sourceArtifactId?: string): CaseImage {
  // Real backend: image and detections both come from the sealed bundle, so
  // they are guaranteed to belong together. The URL is resolved by
  // useArtifactUrl, which attaches the bearer token an <img> cannot send.
  if (!IS_MOCK_MODE && sourceArtifactId) {
    return {
      url: "",
      artifactId: sourceArtifactId,
      detectionsAreReal: true,
    };
  }

  // Real backend, no artifact — the bundle is missing, still building, or
  // refused. Falling through to the bundled demo sample would put a stranger's
  // smear on a clinical screen under this case's number, which is precisely
  // the confusion the Evidence Chain exists to make impossible.
  if (!IS_MOCK_MODE) {
    return { url: "", detectionsAreReal: false, unavailable: true };
  }

  const own = uploaded.get(caseId);
  if (own) {
    // The operator's own upload. In demo mode nothing analysed it — the
    // pipeline runs in Python, not in the browser — so the boxes on screen
    // belong to a different image and must be labelled as such.
    return { url: own.url, detectionsAreReal: false, name: own.name };
  }

  // The demo sample. Its boxes are real only for the one case the export
  // stands in for, because that script analysed exactly that file.
  return {
    url: "/demo/smear.jpg",
    detectionsAreReal: caseId === REAL_DEMO_CASE_ID && realDemo() !== null,
  };
}
