/**
 * API client.
 *
 * Every function targets a route that genuinely exists in the backend. In
 * mock mode the same functions resolve from `mock.ts`, so no page needs to
 * know which mode it is in.
 */

import * as academyMock from "./academyMock";
import * as mock from "./mock";
import { assessImageSource, type GateReport } from "./qualityGate";
import { loadRealDemo } from "./realDemo";
import { verifyTotp } from "./totp";
import { getLang } from "../i18n/translate";
import type {
  AcademyAnswer,
  AcademyLevels,
  AcademyQuestion,
  AcademyStats,
  AcademyTeam,
  ScanOut,
  AlertListOut,
  AlertOut,
  AlertTimelineOut,
  AuditListOut,
  CaseBundle,
  CaseDetail,
  CaseListOut,
  CreateGoldenDatasetRequest,
  FeedbackListOut,
  GoldenDatasetVersionListOut,
  GoldenDatasetVersionOut,
  AskAnswerOut,
  CouncilRunOut,
  HealthOut,
  OpsMetricsOut,
  ImportReport,
  LabRadarOut,
  LiveAnalysisOut,
  LoginResponse,
  MfaEnrollResponse,
  PatientTimelineOut,
  ModelCandidateListOut,
  ModelCandidateOut,
  ModelCandidateStatus,
  RegisterModelCandidateRequest,
  SubmitReviewRequest,
  TaskListOut,
  TaskOut,
  UserOut,
  UserRole,
} from "./types";

// Medical software must fail closed: a production build with a missing
// environment variable must contact the real API, never silently present demo
// patients and demo results as if they were live data.
const USE_MOCKS = import.meta.env.VITE_USE_MOCKS === "true";
export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

const ACCESS_KEY = "hemoscan.access";
const REFRESH_KEY = "hemoscan.refresh";
const DEMO_ROLE_KEY = "hemoscan.demo.role";
const DEMO_SECRET_KEY = "hemoscan.demo.mfaSecret";

/**
 * Demo-only state.
 *
 * The role picker exists so every permission path in the product can actually
 * be seen without a running backend — an auditor's read-only view and a lab
 * technician's own-cases-only view are as much a part of Stage 5 as the
 * clinician's. It is inert when VITE_USE_MOCKS is false.
 */
export const demo = {
  role: (): UserRole => (localStorage.getItem(DEMO_ROLE_KEY) as UserRole) ?? "hematologist",
  setRole(role: UserRole) {
    localStorage.setItem(DEMO_ROLE_KEY, role);
  },
  mfaSecret: () => localStorage.getItem(DEMO_SECRET_KEY),
  setMfaSecret(secret: string) {
    localStorage.setItem(DEMO_SECRET_KEY, secret);
  },
  clearMfa() {
    localStorage.removeItem(DEMO_SECRET_KEY);
  },
};

/**
 * Session tokens (audit S01).
 *
 * Against a real backend the access token lives only in this module's memory
 * and the refresh token only in an HttpOnly cookie the server sets — script on
 * the page, injected or not, can read neither from storage. A reload loses the
 * access token; `resumeSession` gets a new one through the cookie. The demo
 * (VITE_USE_MOCKS) keeps its fake tokens in localStorage so a reload keeps the
 * chosen role.
 */
let accessInMemory: string | null = null;

export const tokens = {
  access: () => (USE_MOCKS ? localStorage.getItem(ACCESS_KEY) : accessInMemory),
  set(access: string, refresh?: string) {
    if (USE_MOCKS) {
      localStorage.setItem(ACCESS_KEY, access);
      if (refresh) localStorage.setItem(REFRESH_KEY, refresh);
      return;
    }
    accessInMemory = access;
  },
  clear() {
    accessInMemory = null;
    localStorage.removeItem(ACCESS_KEY);
    localStorage.removeItem(REFRESH_KEY);
  },
};

// Tokens an earlier version left in localStorage are dropped, not used.
if (!USE_MOCKS) {
  try {
    localStorage.removeItem(ACCESS_KEY);
    localStorage.removeItem(REFRESH_KEY);
  } catch {
    /* storage blocked: nothing was stored there either */
  }
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

const delay = (ms = 260) => new Promise((r) => setTimeout(r, ms));

/**
 * Persist the session a login path just produced.
 *
 * Every route that can hand back tokens goes through here. They used to store
 * them individually, and `login` — the one path a role without MFA takes —
 * simply did not: the tokens arrived and were dropped, so the session never
 * existed and the app bounced straight back to the login screen.
 */
function completeSession(result: LoginResponse): LoginResponse {
  // The refresh token in the body is ignored: the browser keeps it as an HttpOnly cookie.
  if (result.tokens) tokens.set(result.tokens.access_token, result.tokens.refresh_token);
  return result;
}

/**
 * One refresh at a time. The server rotates the refresh token on every use and
 * treats a reused one as stolen, closing the session — so two requests that
 * hit 401 together must share one refresh instead of racing with the same
 * token. The token is the HttpOnly cookie; the header is what the server asks
 * of a cookie refresh (a page on another site cannot send it). A 409 means
 * another tab rotated the cookie a moment ago: the browser already holds the
 * newest one, so one more try picks it up.
 */
let refreshing: Promise<string | null> | null = null;

async function cookieRefresh(): Promise<Response> {
  return fetch(`${API_BASE_URL}/api/auth/refresh`, {
    method: "POST",
    credentials: "include",
    headers: { "X-HemoScan-Refresh": "1" },
  });
}

function refreshOnce(): Promise<string | null> {
  if (!refreshing) {
    refreshing = (async () => {
      let renewed = await cookieRefresh();
      if (renewed.status === 409) renewed = await cookieRefresh();
      if (!renewed.ok) return null;
      const pair = await renewed.json();
      tokens.set(pair.access_token);
      return pair.access_token as string;
    })()
      .catch(() => null)
      .finally(() => {
        refreshing = null;
      });
  }
  return refreshing;
}

/** After a reload: a new access token from the refresh cookie, if the session is still open. */
export async function resumeSession(): Promise<boolean> {
  if (USE_MOCKS) return Boolean(tokens.access());
  return Boolean(tokens.access() || (await refreshOnce()));
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const access = tokens.access();
  if (access) headers.set("Authorization", `Bearer ${access}`);
  if (init.body && !(init.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(`${API_BASE_URL}${path}`, { ...init, headers, credentials: "include" });

  // A 401 from signing in itself is an answer, not an expired session.
  if (response.status === 401 && !USE_MOCKS && !/^\/api\/auth\/(login|refresh|mfa)/.test(path)) {
    // Silent refresh, then one retry. A failed refresh means the session is
    // genuinely over — including the case where an admin reset MFA, which the
    // backend answers with 403 rather than 401.
    const access = await refreshOnce();
    if (access) {
      headers.set("Authorization", `Bearer ${access}`);
      const retry = await fetch(`${API_BASE_URL}${path}`, { ...init, headers, credentials: "include" });
      if (!retry.ok) throw new ApiError(retry.status, await errorText(retry));
      if (retry.status === 204) return undefined as T;
      return retry.json();
    }
    tokens.clear();
    throw new ApiError(401, "Сессия истекла. Войдите заново.");
  }

  if (!response.ok) throw new ApiError(response.status, await errorText(response));
  if (response.status === 204) return undefined as T;
  return response.json();
}

/**
 * Fetch a file the API guards with a bearer token.
 *
 * A plain `<a download>` cannot carry the Authorization header, so an export
 * link would either 401 or force the token into a query string — where it
 * would land in every proxy and access log between here and the server.
 * Fetching to a blob keeps the credential in the header where it belongs.
 */
async function requestBlob(path: string): Promise<Blob> {
  const headers = new Headers();
  const access = tokens.access();
  if (access) headers.set("Authorization", `Bearer ${access}`);

  const response = await fetch(`${API_BASE_URL}${path}`, { headers });
  if (!response.ok) throw new ApiError(response.status, await errorText(response));
  return response.blob();
}

async function errorText(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d: { msg: string }) => d.msg).join("; ");
    return response.statusText;
  } catch {
    return response.statusText;
  }
}

/* -------------------------------------------------------------------- auth */

/** The one demo case that real exported model output stands in for. */
export const REAL_DEMO_CASE_ID = "CASE-2026-000001";

/** Case list with the real-demo case's status corrected from the export. */
async function patchedCases() {
  const real = await loadRealDemo();
  if (!real) return mock.MOCK_CASES;
  const status = real.consensus_summary.status;
  return mock.MOCK_CASES.map((c) =>
    c.case_id === REAL_DEMO_CASE_ID
      ? { ...c, consensus_status: status, manual_review_required: status !== "Green" }
      : c,
  );
}

const DEMO_TOKENS = {
  access_token: "demo-access-token",
  refresh_token: "demo-refresh-token",
  token_type: "bearer",
  expires_in_seconds: 1800,
};

export const api = {
  async login(email: string, password: string): Promise<LoginResponse> {
    if (USE_MOCKS) {
      await delay();
      if (!email.includes("@") || password.length < 4) {
        throw new ApiError(401, "Incorrect email or password.");
      }

      const role = demo.role();
      const requiresMfa = mock.MFA_REQUIRED_ROLES.includes(role);

      // Roles without clinical or administrative authority sign in on the
      // password alone, exactly as the backend allows.
      if (!requiresMfa) {
        tokens.set(DEMO_TOKENS.access_token, DEMO_TOKENS.refresh_token);
        return { mfa: "complete", mfa_token: null, tokens: DEMO_TOKENS, detail: null };
      }

      // Already enrolled in this browser — ask for the code, not a re-enrol.
      if (demo.mfaSecret()) {
        return {
          mfa: "code_required",
          mfa_token: "demo-mfa-challenge-token",
          tokens: null,
          detail: "Введите 6-значный код из приложения-аутентификатора.",
        };
      }

      return {
        mfa: "enrollment_required",
        mfa_token: "demo-mfa-challenge-token",
        tokens: null,
        detail: `Роль «${role}» требует двухфакторной аутентификации. Пройдите привязку перед продолжением.`,
      };
    }
    return completeSession(
      await request<LoginResponse>("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ email, password }),
      }),
    );
  },

  async mfaEnroll(mfaToken: string | null): Promise<MfaEnrollResponse> {
    if (USE_MOCKS) {
      await delay();
      // A fresh random Base32 secret each time, so the QR code is genuinely
      // scannable and the resulting codes genuinely validate below.
      const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
      const bytes = crypto.getRandomValues(new Uint8Array(32));
      const secret = Array.from(bytes, (b) => alphabet[b % 32]).join("");
      demo.setMfaSecret(secret);

      const label = encodeURIComponent(`${demo.role()}@hemoscan.local`);
      return {
        secret,
        provisioning_uri: `otpauth://totp/HemoScan%20LabOS:${label}?secret=${secret}&issuer=HemoScan%20LabOS&algorithm=SHA1&digits=6&period=30`,
        recovery_codes: Array.from({ length: 10 }, () => {
          const raw = Array.from(crypto.getRandomValues(new Uint8Array(10)), (b) =>
            b.toString(16).padStart(2, "0"),
          ).join("").toUpperCase();
          return `${raw.slice(0, 5)}-${raw.slice(5, 10)}-${raw.slice(10, 15)}-${raw.slice(15, 20)}`;
        }),
        detail:
          "Отсканируйте QR-код приложением-аутентификатором, затем введите показанный им код. Коды восстановления показываются только один раз.",
      };
    }
    return request("/api/auth/mfa/enroll", {
      method: "POST",
      body: JSON.stringify({ mfa_token: mfaToken }),
    });
  },

  /**
   * Drop this account's own enrolment and get a fresh QR.
   *
   * Refused with 403 unless the backend was explicitly started with
   * HEMOSCAN_ALLOW_MFA_SELF_RESET — so this button cannot become a way past
   * the second factor in a deployment.
   */
  async mfaResetSelf(mfaToken: string | null): Promise<MfaEnrollResponse> {
    if (USE_MOCKS) {
      await delay();
      demo.clearMfa();
      return api.mfaEnroll(mfaToken);
    }
    return request("/api/auth/mfa/reset-self", {
      method: "POST",
      body: JSON.stringify({ mfa_token: mfaToken }),
    });
  },

  async mfaActivate(mfaToken: string | null, code: string): Promise<LoginResponse> {
    if (USE_MOCKS) {
      await delay();
      const secret = demo.mfaSecret();
      if (!secret) throw new ApiError(409, "Начните привязку заново.");
      // Real verification: a wrong code genuinely fails here, so the demo
      // does not advertise a control it is not performing.
      if (!(await verifyTotp(secret, code))) {
        throw new ApiError(401, "Неверный или истёкший код.");
      }
      tokens.set(DEMO_TOKENS.access_token, DEMO_TOKENS.refresh_token);
      return { mfa: "complete", mfa_token: null, tokens: DEMO_TOKENS, detail: null };
    }
    return completeSession(
      await request<LoginResponse>("/api/auth/mfa/activate", {
        method: "POST",
        body: JSON.stringify({ mfa_token: mfaToken, code }),
      }),
    );
  },

  async mfaVerify(mfaToken: string, code?: string, recoveryCode?: string): Promise<LoginResponse> {
    if (USE_MOCKS) {
      await delay();
      const secret = demo.mfaSecret();
      if (recoveryCode) {
        // Any well-formed recovery code is accepted in demo; the shape check
        // is what makes the single-use rule visible in the UI.
        if (!/^[A-Z0-9]{5}(-[A-Z0-9]{5}){3}$/.test(recoveryCode.trim())) {
          throw new ApiError(401, "Неверный или уже использованный код восстановления.");
        }
      } else if (!secret || !(await verifyTotp(secret, code ?? ""))) {
        throw new ApiError(401, "Неверный или истёкший код.");
      }
      tokens.set(DEMO_TOKENS.access_token, DEMO_TOKENS.refresh_token);
      return { mfa: "complete", mfa_token: null, tokens: DEMO_TOKENS, detail: null };
    }
    return completeSession(
      await request<LoginResponse>("/api/auth/mfa/verify", {
        method: "POST",
        body: JSON.stringify({ mfa_token: mfaToken, code, recovery_code: recoveryCode }),
      }),
    );
  },

  /** End this session on the server, so its tokens stop working at once. */
  async logout(): Promise<void> {
    if (USE_MOCKS || !tokens.access()) return;
    await request<void>("/api/auth/logout", { method: "POST" });
  },

  /** Sign out on every device — for a lost laptop or a shared computer. */
  async logoutAll(): Promise<{ revoked: number }> {
    if (USE_MOCKS) return { revoked: 1 };
    return request("/api/auth/logout-all", { method: "POST" });
  },

  async me(): Promise<UserOut> {
    if (USE_MOCKS) {
      await delay(120);
      if (!tokens.access()) throw new ApiError(401, "Not authenticated.");
      return mock.userForRole(demo.role());
    }
    return request("/api/auth/me");
  },

  /* --------------------------------------------------- user administration */

  async listUsers(): Promise<UserOut[]> {
    if (USE_MOCKS) {
      await delay(160);
      return mock.MOCK_TEAM;
    }
    return request("/api/auth/users");
  },

  async createUser(body: {
    email: string;
    full_name: string;
    password: string;
    role: UserRole;
  }): Promise<UserOut> {
    if (USE_MOCKS) {
      await delay(420);
      if (mock.MOCK_TEAM.some((u) => u.email === body.email.toLowerCase())) {
        throw new ApiError(409, "A user with this email already exists.");
      }
      if (body.password.length < 12) {
        throw new ApiError(422, "Password must be at least 12 characters.");
      }
      const created = mock.userForRole(body.role, {
        email: body.email.toLowerCase(),
        full_name: body.full_name,
      });
      mock.MOCK_TEAM.push(created);
      return created;
    }
    return request("/api/auth/users", { method: "POST", body: JSON.stringify(body) });
  },

  async resetMfa(userId: string): Promise<UserOut> {
    if (USE_MOCKS) {
      await delay(320);
      const target = mock.MOCK_TEAM.find((u) => u.id === userId);
      if (!target) throw new ApiError(404, "User not found.");
      target.mfa_enabled = false;
      return target;
    }
    return request(`/api/auth/mfa/reset/${userId}`, { method: "POST" });
  },

  /* ----------------------------------------------------------------- cases */

  async listCases(params: { consensus_status?: string; lifecycle_status?: string; limit?: number } = {}): Promise<CaseListOut> {
    if (USE_MOCKS) {
      await delay(180);
      let items = await patchedCases();
      if (params.consensus_status) items = items.filter((c) => c.consensus_status === params.consensus_status);
      if (params.lifecycle_status) items = items.filter((c) => c.lifecycle_status === params.lifecycle_status);
      return { items, total: items.length, limit: params.limit ?? 50, offset: 0 };
    }
    const query = new URLSearchParams(
      Object.entries(params).filter(([, v]) => v != null).map(([k, v]) => [k, String(v)]),
    );
    return request(`/api/cases?${query}`);
  },

  async getScan(scanId: string): Promise<ScanOut> {
    if (USE_MOCKS) {
      await delay(180);
      return mock.mockScan(scanId);
    }
    return request(`/api/scans/${encodeURIComponent(scanId)}`);
  },

  async getCase(caseId: string): Promise<CaseDetail> {
    if (USE_MOCKS) {
      await delay(200);
      const detail = mock.mockCaseDetail(caseId);
      const real = caseId === REAL_DEMO_CASE_ID ? await loadRealDemo() : null;
      if (real) {
        const status = real.consensus_summary.status;
        return {
          ...detail,
          consensus_status: status,
          manual_review_required: status !== "Green",
          analyses: detail.analyses.map((a) => ({ ...a, consensus_status: status })),
          bundle_revisions: detail.bundle_revisions.map((r) => ({
            ...r,
            consensus_status: status,
          })),
        };
      }
      return detail;
    }
    return request(`/api/cases/${caseId}`);
  },

  async getBundle(caseId: string): Promise<CaseBundle> {
    if (USE_MOCKS) {
      await delay(300);
      // The export describes one analysed smear, so it stands in for exactly
      // one case. Answering for every case would contradict the case list,
      // which shows a spread of statuses.
      const real = caseId === REAL_DEMO_CASE_ID ? await loadRealDemo() : null;
      if (real) {
        return {
          ...mock.MOCK_BUNDLE,
          case_id: caseId,
          analysis_id: real.analysis_id,
          cells_analysis: real.cells_analysis,
          patches_analysis: real.patches_analysis,
          consensus_summary: real.consensus_summary,
          quality_summary: real.quality_summary,
        };
      }
      return { ...mock.MOCK_BUNDLE, case_id: caseId };
    }
    return request(`/api/cases/${caseId}/bundle`);
  },

  async getArtifact(
    caseId: string,
    artifactId: string,
    revision?: number | null,
  ): Promise<Blob> {
    const query = revision ? `?revision=${revision}` : "";
    return requestBlob(
      `/api/cases/${encodeURIComponent(caseId)}/artifacts/${encodeURIComponent(artifactId)}${query}`,
    );
  },

  async createCase(form: FormData): Promise<{ case: { case_id: string } }> {
    if (USE_MOCKS) {
      await delay(900);
      return { case: { case_id: "CASE-2026-000013" } };
    }
    return request("/api/cases", { method: "POST", body: form });
  },

  async captureCameraCase(form: FormData): Promise<{ case: { case_id: string } }> {
    if (USE_MOCKS) {
      await delay(900);
      return { case: { case_id: "CASE-2026-000013" } };
    }
    return request("/api/camera/capture", { method: "POST", body: form });
  },

  /**
   * Pre-flight Quality Gate for a chosen file. Nothing is stored.
   *
   * Demo mode runs the browser twin of the gate — the same metrics and
   * thresholds, cross-checked against the server implementation — so the
   * verdict shown is a real measurement of the operator's own file.
   */
  async qualityCheck(file: File): Promise<GateReport> {
    if (USE_MOCKS) return assessImageSource(file);
    const form = new FormData();
    form.append("image", file);
    return request("/api/quality/check", { method: "POST", body: form });
  },

  /**
   * HemoScan LIVE: flow in a capillary video, measured on the server.
   * Research only; the clip is decoded, measured and discarded.
   */
  async liveAnalyze(
    video: File,
    options: { fps?: number; umPerPx?: number; centerline?: [number, number][] | null } = {},
  ): Promise<LiveAnalysisOut> {
    if (USE_MOCKS) {
      await delay(300);
      throw new ApiError(503, "Серверный анализ видео недоступен в демо-режиме.");
    }
    const form = new FormData();
    form.append("video", video);
    if (options.fps) form.append("fps", String(options.fps));
    if (options.umPerPx) form.append("um_per_px", String(options.umPerPx));
    if (options.centerline?.length) form.append("centerline", JSON.stringify(options.centerline));
    return request("/api/live/analyze", { method: "POST", body: form });
  },

  /** Grab one ESP32-CAM frame on the server and judge it. Nothing is stored. */
  async cameraQualityCheck(streamUrl: string): Promise<GateReport> {
    if (USE_MOCKS) {
      await delay(300);
      throw new ApiError(
        503,
        "В демо-режиме нет сервера, который мог бы взять кадр с камеры в локальной сети.",
      );
    }
    const form = new FormData();
    form.append("stream_url", streamUrl);
    return request("/api/quality/camera-check", { method: "POST", body: form });
  },

  /** Queue a fresh Twin Brain run. Creates a new analysis, never overwrites. */
  async rerunAnalysis(caseId: string) {
    if (USE_MOCKS) {
      await delay(400);
      return { id: "demo-rerun", state: "queued" };
    }
    return request(`/api/cases/${caseId}/analyses`, { method: "POST" });
  },

  async submitReview(caseId: string, body: SubmitReviewRequest) {
    if (USE_MOCKS) {
      await delay(500);
      return { id: "new-review", ...body };
    }
    return request(`/api/cases/${caseId}/reviews`, {
      method: "POST",
      body: JSON.stringify(body),
    });
  },

  /* -------------------------------------------------------------- workflow */

  async listAlerts(status?: string): Promise<AlertListOut> {
    if (USE_MOCKS) {
      await delay(160);
      const items = status ? mock.MOCK_ALERTS.filter((a) => a.status === status) : mock.MOCK_ALERTS;
      return {
        items,
        total: items.length,
        open_critical: mock.MOCK_ALERTS.filter((a) => a.status === "open" && a.severity === "critical").length,
      };
    }
    return request(`/api/alerts${status ? `?status=${status}` : ""}`);
  },

  async acknowledgeAlert(alertId: string, note?: string): Promise<AlertOut> {
    if (USE_MOCKS) {
      await delay(320);
      const alert = mock.MOCK_ALERTS.find((a) => a.id === alertId)!;
      return { ...alert, status: "acknowledged", acknowledged_at: new Date().toISOString() };
    }
    return request(`/api/alerts/${alertId}/acknowledge`, {
      method: "POST",
      body: JSON.stringify({ note }),
    });
  },

  async getAlertTimeline(alertId: string): Promise<AlertTimelineOut> {
    if (USE_MOCKS) {
      await delay(140);
      return mock.mockAlertTimeline(alertId);
    }
    return request(`/api/alerts/${alertId}/timeline`);
  },

  async listTasks(params: { status?: string; assigned_to_me?: boolean } = {}): Promise<TaskListOut> {
    if (USE_MOCKS) {
      await delay(150);
      let items = mock.MOCK_TASKS;
      if (params.status) items = items.filter((t) => t.status === params.status);
      return { items, total: items.length };
    }
    const query = new URLSearchParams(
      Object.entries(params).filter(([, v]) => v != null).map(([k, v]) => [k, String(v)]),
    );
    return request(`/api/tasks?${query}`);
  },

  async claimTask(taskId: string): Promise<TaskOut> {
    if (USE_MOCKS) {
      await delay(300);
      const task = mock.MOCK_TASKS.find((t) => t.id === taskId)!;
      return { ...task, status: "in_progress", assigned_to_user_id: mock.MOCK_USER.id };
    }
    return request(`/api/tasks/${taskId}/claim`, { method: "POST" });
  },

  /* ------------------------------------------------------- active learning */

  async listFeedback(status?: string): Promise<FeedbackListOut> {
    if (USE_MOCKS) {
      await delay(180);
      const items = status ? mock.MOCK_FEEDBACK.filter((f) => f.validation_status === status) : mock.MOCK_FEEDBACK;
      return {
        items,
        total: items.length,
        pending_validation: mock.MOCK_FEEDBACK.filter((f) => f.validation_status === "pending_validation").length,
      };
    }
    return request(`/api/feedback${status ? `?validation_status=${status}` : ""}`);
  },

  async validateFeedback(labelId: string, validationStatus: string, note?: string) {
    if (USE_MOCKS) {
      await delay(320);
      return { id: labelId, validation_status: validationStatus, note };
    }
    return request(`/api/feedback/${labelId}/validate`, {
      method: "POST",
      body: JSON.stringify({ validation_status: validationStatus, note }),
    });
  },

  async listGoldenDatasets(): Promise<GoldenDatasetVersionListOut> {
    if (USE_MOCKS) {
      await delay(160);
      return { items: [], total: 0 };
    }
    return request("/api/feedback/datasets");
  },

  async sealGoldenDataset(
    body: CreateGoldenDatasetRequest,
  ): Promise<GoldenDatasetVersionOut> {
    if (USE_MOCKS) {
      await delay(300);
      throw new ApiError(
        409,
        "В демо-режиме нет подтверждённых реальных кропов для запечатывания датасета.",
      );
    }
    return request("/api/feedback/datasets", {
      method: "POST",
      body: JSON.stringify(body),
    });
  },

  async downloadGoldenManifest(versionId: string): Promise<Blob> {
    return requestBlob(`/api/feedback/datasets/${versionId}/manifest.json`);
  },

  async downloadGoldenPackage(versionId: string): Promise<Blob> {
    return requestBlob(`/api/feedback/datasets/${versionId}/package.zip`);
  },

  async listModelCandidates(): Promise<ModelCandidateListOut> {
    if (USE_MOCKS) {
      await delay(160);
      return { items: [], total: 0 };
    }
    return request("/api/feedback/candidates");
  },

  async registerModelCandidate(
    body: RegisterModelCandidateRequest,
  ): Promise<ModelCandidateOut> {
    if (USE_MOCKS) {
      await delay(250);
      throw new ApiError(
        409,
        "В демо-режиме нет запечатанной Golden Dataset version для регистрации кандидата.",
      );
    }
    return request("/api/feedback/candidates", {
      method: "POST",
      body: JSON.stringify(body),
    });
  },

  async transitionModelCandidate(
    candidateId: string,
    toStatus: ModelCandidateStatus,
    evidence: Record<string, number | string | boolean | null>,
    note: string,
  ): Promise<ModelCandidateOut> {
    if (USE_MOCKS) {
      await delay(250);
      throw new ApiError(
        409,
        "В демо-режиме lifecycle кандидатов доступен только для чтения.",
      );
    }
    return request(`/api/feedback/candidates/${candidateId}/transition`, {
      method: "POST",
      body: JSON.stringify({ to_status: toStatus, evidence, note }),
    });
  },

  /* ------------------------------------------------------------------ misc */

  async listAudit(entityId?: string): Promise<AuditListOut> {
    if (USE_MOCKS) {
      await delay(160);
      const items = entityId ? mock.MOCK_AUDIT.filter((a) => a.entity_id === entityId) : mock.MOCK_AUDIT;
      return { items, total: items.length, limit: 100, offset: 0 };
    }
    return request(`/api/audit${entityId ? `?entity_id=${entityId}` : ""}`);
  },

  async health(): Promise<HealthOut> {
    if (USE_MOCKS) {
      await delay(100);
      return mock.MOCK_HEALTH;
    }
    return request("/api/health");
  },

  async opsMetrics(): Promise<OpsMetricsOut> {
    if (USE_MOCKS) {
      await delay(120);
      return mock.MOCK_OPS;
    }
    return request("/api/ops/metrics");
  },

  /* ------------------------------------------------- virtual council (6) */

  async listCouncil(caseId: string): Promise<CouncilRunOut[]> {
    if (USE_MOCKS) {
      await delay(160);
      return [];
    }
    return request(`/api/cases/${caseId}/council`);
  },

  async askYourSmear(
    caseId: string,
    question: string,
    previous: { question: string; answer: string }[] = [],
  ): Promise<AskAnswerOut> {
    if (USE_MOCKS) {
      await delay(400);
      throw new ApiError(
        503,
        "Ask Your Smear недоступен в демо-режиме: он читает запечатанный Case Bundle через внешнюю модель.",
      );
    }
    return request(`/api/cases/${caseId}/ask`, {
      method: "POST",
      // Only the last few turns travel, as context for what is being asked —
      // never as a source of facts.
      body: JSON.stringify({ question, previous: previous.slice(-4) }),
    });
  },

  async runCouncil(caseId: string, force = false): Promise<CouncilRunOut> {
    if (USE_MOCKS) {
      await delay(400);
      throw new ApiError(503, "Консилиум недоступен в демо-режиме: он вызывает внешнюю модель.");
    }
    return request(`/api/cases/${caseId}/council${force ? "?force=true" : ""}`, {
      method: "POST",
    });
  },

  async labRadar(days = 14): Promise<LabRadarOut> {
    if (USE_MOCKS) {
      await delay(200);
      return mock.MOCK_RADAR;
    }
    return request(`/api/analytics/lab-radar?days=${days}`);
  },

  async patientTimeline(pseudonym?: string): Promise<PatientTimelineOut> {
    if (USE_MOCKS) {
      await delay(200);
      return mock.MOCK_TIMELINE;
    }
    const query = pseudonym ? `?pseudonym=${encodeURIComponent(pseudonym)}` : "";
    return request(`/api/analytics/patient-timeline${query}`);
  },

  /**
   * Read a laboratory CSV.
   *
   * `dryRun` defaults to true and the screen always previews first. An import
   * writes clinical values in bulk, and the cost of a wrong column mapping is
   * a hundred patients carrying somebody else's haemoglobin.
   */
  async importCsv(
    kind: "cbc" | "prior-studies",
    file: File,
    dryRun = true,
  ): Promise<ImportReport> {
    const body = new FormData();
    body.append("file", file);
    return request(`/api/imports/${kind}?dry_run=${dryRun}`, {
      method: "POST",
      body,
    });
  },

  async importTemplate(kind: "cbc" | "prior-studies"): Promise<Blob> {
    return requestBlob(`/api/imports/templates/${kind}`);
  },

  /** The sealed Case Bundle, as a file. */
  async exportBundle(caseId: string): Promise<Blob> {
    return requestBlob(`/api/cases/${caseId}/export/bundle.json`);
  },

  /**
   * The evidence report: one self-contained HTML file.
   *
   * The same document is both the HTML export and the source of the PDF — the
   * browser prints it. A server-side PDF would be a second layout engine's
   * idea of the case, which is not what the clinician reviewed.
   */
  async exportReport(caseId: string): Promise<Blob> {
    // The report follows the interface language: Kazakh words, the same sealed evidence.
    const lang = getLang() === "kk" ? "?lang=kk" : "";
    return requestBlob(`/api/cases/${caseId}/export/report.html${lang}`);
  },

  /* ------------------------------------------------------------- academy */

  async academyLevels(): Promise<AcademyLevels> {
    if (USE_MOCKS) return academyMock.levels();
    return request("/api/academy/levels");
  },

  async academyQuestion(level: number): Promise<AcademyQuestion> {
    if (USE_MOCKS) return academyMock.question(level);
    return request(`/api/academy/question?level=${level}`);
  },

  /** A URL the page can put in <img>: the API needs the bearer header, so it is fetched to a blob. */
  async academyImage(itemId: string): Promise<string> {
    if (USE_MOCKS) return academyMock.imageUrl(itemId);
    return URL.createObjectURL(await requestBlob(`/api/academy/items/${encodeURIComponent(itemId)}/image`));
  },

  /** A HemoAtlas reference cell; fetched to a blob like the Academy pictures. */
  async referenceCellImage(referenceId: string): Promise<string> {
    if (USE_MOCKS) return `/demo/reference/${encodeURIComponent(referenceId)}.jpg`;
    return URL.createObjectURL(await requestBlob(`/api/reference-cells/${encodeURIComponent(referenceId)}/image`));
  },

  async academyAnswer(body: { item_id: string; level: number; answer: string }): Promise<AcademyAnswer> {
    if (USE_MOCKS) return academyMock.answer(body);
    return request("/api/academy/answer", { method: "POST", body: JSON.stringify(body) });
  },

  async academyStats(): Promise<AcademyStats> {
    if (USE_MOCKS) return academyMock.stats();
    return request("/api/academy/stats");
  },

  async academyTeam(): Promise<AcademyTeam> {
    if (USE_MOCKS) {
      const me = mock.userForRole(demo.role());
      return academyMock.team(me.full_name, me.role);
    }
    return request("/api/academy/team");
  },
};

export const IS_MOCK_MODE = USE_MOCKS;

/**
 * Explicit, build-time switch for a supervised jury demonstration. It only
 * restores the role-picker and test-account autofill; it does not enable any
 * developer-only MFA reset or expose a valid TOTP code.
 */
export const JURY_DEMO_ROLE_SHORTCUTS =
  import.meta.env.VITE_JURY_DEMO_ROLE_SHORTCUTS === "true";

/**
 * Local convenience affordances: role shortcuts and the on-screen TOTP code.
 *
 * Gated on Vite's DEV flag, so `vite build` strips them from any deployed
 * bundle. They must never ship: a production login page that can display a
 * valid second factor is not a second factor.
 */
export const DEV_HELPERS = import.meta.env.DEV;

/** The password scripts/dev_accounts.py sets on every local role account. */
export const DEV_PASSWORD = "HemoScan2026!Lab";
