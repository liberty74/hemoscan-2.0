/**
 * Client for the CyberDeck's local API (edge/hemoscan_edge/server.py).
 *
 * The deck sits on the lab network next to the microscope, so the browser
 * talks to it directly with the operator's deck key. In demo builds a
 * simulated deck answers instead, so the page can be shown without hardware.
 */

import { IS_MOCK_MODE } from "./api";
import { detectionSampleSize, requiredSampleSize } from "./precision";

export interface DeckConfig {
  url: string;
  key: string;
}

export interface RobotState {
  state: "idle" | "homing" | "moving" | "fault";
  homed: boolean;
  pos: [number, number, number];
  estop: boolean;
  switches: [number, number, number];
  led: number;
  fault: string;
}

export interface ScanSummary {
  scan_id: string;
  status: "scanning" | "complete" | "stopped" | "aborted" | "failed_focus";
  planned: number;
  captured: number;
  accepted: number;
  rejected: number;
  refocus_retries: number;
  seconds: number;
  error: string;
  z_path: number[];
  /** Smart stop (plan §2.3): WBC counted on accepted fields and the target; 0 = off. Older decks omit them. */
  wbc_counted?: number;
  wbc_target?: number;
  stop_reason?: "target_reached" | "plan_exhausted" | "plan_complete" | "operator" | "failed_focus" | "robot_error" | "stop_when" | "";
}

export interface DeckStatus {
  device_id: string;
  /** The deck runs its robot simulator (no stage robot attached). Older decks omit it. */
  simulated?: boolean;
  busy: boolean;
  phase: "idle" | "starting" | "scanning" | "done";
  robot: RobotState | { error: string } | null;
  scan: ScanSummary | null;
  calibration: { um_per_px: number; steps_per_um_x: number; steps_per_um_y: number; frame_px: [number, number] };
}

export interface DeckScanItem {
  scan_id: string;
  started_at: string;
  finished_at: string | null;
  status: string;
  remote_case_id: string | null;
  frames: number;
  accepted: number;
}

export interface DeckFrame {
  frame_id: number;
  row: number;
  col: number;
  x: number;
  y: number;
  z: number;
  accepted: boolean;
  sharpness: number;
  reasons: string[];
  focus_reason: string;
  file: string;
}

export interface DeckScanDetail {
  scan_id: string;
  status: string;
  started_at: string;
  finished_at: string | null;
  remote_case_id: string | null;
  frames: DeckFrame[];
}

export interface ScanRequest {
  fields: number;
  area_um: [number, number];
  origin?: [number, number];
  z_start?: number;
  smart_stop?: SmartStopRequest | null;
}

export interface SmartStopRequest {
  target_half_width: number;
  detect_prevalence?: number | null;
  min_fields?: number;
}

/** Same arithmetic as the deck's StopRule and the Precision Engine. */
export function smartStopTarget(rule: SmartStopRequest): number {
  const formula = requiredSampleSize(0.5, rule.target_half_width);
  return rule.detect_prevalence ? Math.max(formula, detectionSampleSize(rule.detect_prevalence)) : formula;
}

export interface UploadRequest {
  api_base: string;
  token: string;
  sample_id: string;
  patient_pseudonym: string;
  microscope_id: string;
  stain?: string;
  magnification?: string;
  /** Every accepted field as one server scan (each field an ordinary case). */
  all_fields?: boolean;
}

/** Either one case (sharpest field) or one multi-field scan. */
export interface UploadResult {
  case_id?: string;
  scan_id?: string;
}

/* ------------------------------------------------------------------ the bench */

/** Devices around the deck: the face (ESP32 with a screen) and the sensor node (ESP8266). */
export interface BenchDevice {
  device_id: string;
  kind: "face" | "sensors";
  ip: string;
  fw: string;
  rssi: number;
  uptime_s: number;
  online: boolean;
  seen_s_ago: number;
}

export interface BenchSensors {
  has_mpu: boolean;
  has_pulse: boolean;
  g: number;
  finger: boolean;
  bpm: number;
  online: boolean;
  shake_s_ago: number | null;
}

export interface BenchAnalysis {
  state: "idle" | "running" | "done" | "error";
  requested?: string;
  source?: "camera" | "sample";
  file?: string;
  rbc?: number;
  wbc?: number;
  plt?: number;
  seconds?: number;
  tiles?: number;
  error?: string;
  finished_at?: number;
  has_image: boolean;
}

export type FaceMood = "idle" | "thinking" | "happy" | "surprised" | "pulse" | "sad";

export interface BenchState {
  devices: BenchDevice[];
  sensors: BenchSensors;
  analysis: BenchAnalysis;
  face: { mood: FaceMood; line1: string; line2: string; bpm: number };
  camera: { present: boolean; kind: "usb" | "esp32" | null; where: string };
  analyzer: boolean;
}

export type AnalysisSource = "camera" | "sample" | "auto";
export type BenchCommand = { target: "sensors"; action: "beep" } | { target: "face"; action: "surprise" };

export class DeckError extends Error {
  constructor(public status: number, public code: string) {
    super(code);
  }
}

const CONFIG_KEY = "hemoscan.deck";

export function loadDeckConfig(): DeckConfig {
  try {
    const raw = localStorage.getItem(CONFIG_KEY);
    if (raw) return JSON.parse(raw) as DeckConfig;
  } catch {
    /* fall through to defaults */
  }
  if (IS_MOCK_MODE) return { url: "demo://cyberdeck", key: "" };
  // A local .env may point at the bench deck (VITE_DECK_URL, VITE_DECK_KEY); never set them for a public build.
  return {
    url: import.meta.env.VITE_DECK_URL || "http://hemoscan-deck.local:8765",
    key: import.meta.env.VITE_DECK_KEY || "",
  };
}

export function saveDeckConfig(cfg: DeckConfig): void {
  localStorage.setItem(CONFIG_KEY, JSON.stringify(cfg));
}

export interface DeckClient {
  status(): Promise<DeckStatus>;
  startScan(req: ScanRequest): Promise<void>;
  stop(): Promise<void>;
  scans(): Promise<DeckScanItem[]>;
  scan(scanId: string): Promise<DeckScanDetail>;
  /** Object URL (or a static URL in demo) for a frame image; the deck needs its key header. */
  frameSrc(scanId: string, file: string): Promise<string>;
  upload(scanId: string, req: UploadRequest): Promise<UploadResult>;
  bench(): Promise<BenchState>;
  benchAnalyze(source: AnalysisSource): Promise<void>;
  benchCommand(cmd: BenchCommand): Promise<void>;
  /** Object URL (or a static URL in demo) of the last annotated analysis frame. */
  benchImageSrc(): Promise<string>;
}

export function deckClient(cfg: DeckConfig): DeckClient {
  if (IS_MOCK_MODE || cfg.url.startsWith("demo://")) return demoDeck;
  const base = cfg.url.replace(/\/+$/, "");

  async function call<T>(path: string, init?: RequestInit): Promise<T> {
    let res: Response;
    try {
      res = await fetch(`${base}${path}`, {
        ...init,
        headers: { "X-Deck-Key": cfg.key, ...(init?.body ? { "Content-Type": "application/json" } : {}) },
      });
    } catch {
      throw new DeckError(0, "unreachable");
    }
    if (!res.ok) {
      let code = `http_${res.status}`;
      try {
        code = ((await res.json()) as { error?: string }).error ?? code;
      } catch {
        /* keep the HTTP code */
      }
      throw new DeckError(res.status, code);
    }
    return (await res.json()) as T;
  }

  return {
    status: () => call<DeckStatus>("/api/deck/status"),
    startScan: async (req) => {
      await call("/api/deck/scan", { method: "POST", body: JSON.stringify(req) });
    },
    stop: async () => {
      await call("/api/deck/stop", { method: "POST", body: "{}" });
    },
    scans: () => call<DeckScanItem[]>("/api/deck/scans"),
    scan: (scanId) => call<DeckScanDetail>(`/api/deck/scans/${encodeURIComponent(scanId)}`),
    frameSrc: async (scanId, file) => {
      const res = await fetch(`${base}/api/deck/frames/${encodeURIComponent(scanId)}/${encodeURIComponent(file)}`, {
        headers: { "X-Deck-Key": cfg.key },
      });
      if (!res.ok) throw new DeckError(res.status, "frame");
      return URL.createObjectURL(await res.blob());
    },
    upload: async (scanId, req) => {
      return call<UploadResult>(`/api/deck/scans/${encodeURIComponent(scanId)}/upload`, {
        method: "POST",
        body: JSON.stringify(req),
      });
    },
    bench: () => call<BenchState>("/api/bench"),
    benchAnalyze: async (source) => {
      await call("/api/bench/analyze", { method: "POST", body: JSON.stringify({ source }) });
    },
    benchCommand: async (cmd) => {
      await call("/api/bench/command", { method: "POST", body: JSON.stringify(cmd) });
    },
    benchImageSrc: async () => {
      const res = await fetch(`${base}/api/bench/analysis.jpg`, { headers: { "X-Deck-Key": cfg.key } });
      if (!res.ok) throw new DeckError(res.status, "image");
      return URL.createObjectURL(await res.blob());
    },
  };
}

/* ------------------------------------------------------------------ demo deck */

// A scan that unfolds over a few seconds on the demo site: same shapes as the
// real deck, fields accepted except one deliberately defocused.
interface DemoScan {
  detail: DeckScanDetail;
  summary: ScanSummary;
  cols: number;
  startedMs: number;
  stopped: boolean;
  rule: SmartStopRequest | null;
}

const demoState: { scans: DemoScan[]; homed: boolean } = { scans: [], homed: false };
const FIELD_MS = 450;

function demoAdvance(): DemoScan | undefined {
  const s = demoState.scans[0];
  if (!s || s.summary.status !== "scanning") return s;
  const due = Math.min(s.summary.planned, Math.floor((Date.now() - s.startedMs) / FIELD_MS));
  while (s.detail.frames.length < due && !s.stopped) {
    const i = s.detail.frames.length;
    const row = Math.floor(i / s.cols);
    const col = row % 2 === 0 ? i % s.cols : s.cols - 1 - (i % s.cols);
    const accepted = i !== 5;
    const z = 3000 + Math.round(4 * col - 3 * row);
    s.detail.frames.push({
      frame_id: i + 1, row, col, x: 4000 + col * 288, y: 4000 + row * 216, z, accepted,
      sharpness: accepted ? 180 + ((i * 37) % 60) : 64,
      reasons: accepted ? [] : ["defocused"], focus_reason: "", file: `field_r${String(row).padStart(3, "0")}_c${String(col).padStart(3, "0")}.png`,
    });
    s.summary.captured += 1;
    s.summary.accepted += accepted ? 1 : 0;
    s.summary.rejected += accepted ? 0 : 1;
    s.summary.z_path.push(z);
    if (s.rule && accepted) {
      s.summary.wbc_counted = (s.summary.wbc_counted ?? 0) + 2 + ((i * 7) % 4);
      if (s.summary.accepted >= (s.rule.min_fields ?? 5) && s.summary.wbc_counted >= (s.summary.wbc_target ?? 0)) {
        s.summary.stop_reason = "target_reached";
        break;
      }
    }
  }
  const reached = s.summary.stop_reason === "target_reached";
  if (s.stopped || reached || s.detail.frames.length >= s.summary.planned) {
    s.summary.status = s.stopped ? "stopped" : "complete";
    if (!s.summary.stop_reason) s.summary.stop_reason = s.stopped ? "operator" : s.rule ? "plan_exhausted" : "plan_complete";
    s.detail.status = s.summary.status;
    s.detail.finished_at = new Date().toISOString();
  }
  s.summary.seconds = Math.round((Date.now() - s.startedMs) / 100) / 10;
  return s;
}

// The demo bench: both boards online, a pulse on the sensor, an analysis that takes ~4 s.
const demoBench = { startedMs: 0, done: false, pokeMs: 0, analyses: 0 };

function demoBenchState(): BenchState {
  const now = Date.now();
  const running = demoBench.startedMs > 0 && !demoBench.done && now - demoBench.startedMs < 4000;
  if (demoBench.startedMs > 0 && !running) demoBench.done = true;
  const recentDone = demoBench.done && now - demoBench.startedMs < 14000;
  const surprised = now - demoBench.pokeMs < 2000;
  const bpm = 68 + Math.round(4 * Math.sin(now / 5000));
  const analysis: BenchAnalysis = running
    ? { state: "running", requested: "auto", has_image: demoBench.analyses > 1 }
    : demoBench.done
      ? { state: "done", requested: "auto", source: "sample", file: "venus_smear_01.jpg", rbc: 253, wbc: 3, plt: 12,
          seconds: 4.5, tiles: 24, finished_at: demoBench.startedMs / 1000 + 4, has_image: true }
      : { state: "idle", has_image: false };
  const mood: FaceMood = running ? "thinking" : surprised ? "surprised" : recentDone ? "happy" : "pulse";
  return {
    devices: [
      { device_id: "face-esp32", kind: "face", ip: "172.20.10.7", fw: "face-1.0", rssi: -54, uptime_s: 600, online: true, seen_s_ago: 0.3 },
      { device_id: "sensors-esp8266", kind: "sensors", ip: "172.20.10.8", fw: "sensors-1.0", rssi: -61, uptime_s: 590, online: true, seen_s_ago: 0.1 },
    ],
    sensors: { has_mpu: true, has_pulse: true, g: 1.01, finger: true, bpm, online: true,
               shake_s_ago: demoBench.pokeMs ? Math.round((now - demoBench.pokeMs) / 100) / 10 : null },
    analysis,
    face: { mood, line1: analysis.state === "done" ? "RBC 253  WBC 3  PLT 12" : "HemoScan", line2: `PULSE ${bpm}`, bpm },
    camera: { present: false, kind: null, where: "" },
    analyzer: true,
  };
}

const demoDeck: DeckClient = {
  async status() {
    const s = demoAdvance();
    const busy = s?.summary.status === "scanning";
    return {
      device_id: "DECK-DEMO",
      busy,
      phase: busy ? "scanning" : s ? "done" : "idle",
      robot: busy
        ? null
        : { state: demoState.homed ? "idle" : "fault", homed: demoState.homed, pos: [200, 200, 200], estop: false,
            switches: [0, 0, 0], led: 0, fault: demoState.homed ? "" : "not_homed" },
      scan: s ? { ...s.summary, z_path: [...s.summary.z_path] } : null,
      calibration: { um_per_px: 0.25, steps_per_um_x: 2, steps_per_um_y: 2, frame_px: [640, 480] },
    };
  },
  async startScan(req) {
    if (demoState.scans[0]?.summary.status === "scanning") throw new DeckError(409, "busy");
    const cols = Math.max(1, Math.min(8, Math.round(Math.sqrt(req.fields * 1.33))));
    const id = `SCAN-DEMO-${String(demoState.scans.length + 1).padStart(3, "0")}`;
    demoState.homed = true;
    demoState.scans.unshift({
      cols, startedMs: Date.now(), stopped: false, rule: req.smart_stop ?? null,
      summary: { scan_id: id, status: "scanning", planned: req.fields, captured: 0, accepted: 0, rejected: 0,
                 refocus_retries: 0, seconds: 0, error: "", z_path: [], wbc_counted: 0,
                 wbc_target: req.smart_stop ? smartStopTarget(req.smart_stop) : 0, stop_reason: "" },
      detail: { scan_id: id, status: "scanning", started_at: new Date().toISOString(), finished_at: null,
                remote_case_id: null, frames: [] },
    });
  },
  async stop() {
    const s = demoState.scans[0];
    if (s && s.summary.status === "scanning") {
      demoAdvance();
      s.stopped = true;
      demoAdvance();
    }
  },
  async scans() {
    demoAdvance();
    return demoState.scans.map((s) => ({
      scan_id: s.summary.scan_id, started_at: s.detail.started_at, finished_at: s.detail.finished_at,
      status: s.detail.status, remote_case_id: s.detail.remote_case_id, frames: s.detail.frames.length,
      accepted: s.summary.accepted,
    }));
  },
  async scan(scanId) {
    demoAdvance();
    const s = demoState.scans.find((x) => x.summary.scan_id === scanId);
    if (!s) throw new DeckError(404, "no_such_scan");
    return { ...s.detail, frames: [...s.detail.frames] };
  },
  async frameSrc() {
    return "/demo/smear.jpg";
  },
  async upload(scanId, req) {
    const s = demoState.scans.find((x) => x.summary.scan_id === scanId);
    if (!s) throw new DeckError(404, "no_such_scan");
    s.detail.remote_case_id = req.all_fields ? scanId : "CASE-2026-000001";
    s.detail.status = "uploaded";
    return req.all_fields ? { scan_id: scanId } : { case_id: s.detail.remote_case_id };
  },
  async bench() {
    return demoBenchState();
  },
  async benchAnalyze() {
    if (demoBenchState().analysis.state === "running") throw new DeckError(409, "busy");
    demoBench.startedMs = Date.now();
    demoBench.done = false;
    demoBench.analyses += 1;
  },
  async benchCommand(cmd) {
    if (cmd.target === "face") demoBench.pokeMs = Date.now();
  },
  async benchImageSrc() {
    return "/demo/smear.jpg";
  },
};

/** Human wording for robot faults and scan outcomes. */
export const FAULT_TEXT: Record<string, string> = {
  not_homed: "ноль не найден — нажмите «Скан», робот найдёт его сам",
  estop: "нажат аварийный стоп",
  stopped: "остановлен командой",
  limit_hit: "сработал концевик во время движения",
  comm_timeout: "пропала связь с кибердеком во время движения",
  homing_failed: "не удалось найти ноль",
  switch_stuck: "концевик не отпускается",
};

export const SCAN_STATUS_TEXT: Record<string, string> = {
  scanning: "идёт съёмка",
  complete: "готово",
  stopped: "остановлено",
  aborted: "прервано",
  failed_focus: "не найден фокус — есть ли стекло?",
  uploaded: "отправлено на анализ",
};
