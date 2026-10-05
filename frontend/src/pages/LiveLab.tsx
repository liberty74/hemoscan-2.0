import clsx from "clsx";
import {
  Activity,
  Camera,
  Film,
  FlaskConical,
  Pause,
  Play,
  RotateCcw,
  Snowflake,
  Spline,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Chip, Notice } from "../components/ui";
import { api, ApiError, IS_MOCK_MODE } from "../lib/api";
import type { LiveVideoQuality } from "../lib/types";
import {
  CapillarySimulator,
  KymographTracker,
  drawKymograph,
  type Point,
} from "../lib/live/engine";

/**
 * HemoScan LIVE — flow in a capillary, measured in real time.
 *
 * Three sources feed one engine: the built-in capillary simulator (the same
 * model the analyser was validated against), a video file, or a camera such
 * as a USB microscope. For a real video the operator draws the capillary's
 * centreline; the kymograph, speed and gap events then update every frame.
 *
 * Research only, and said so on screen: a bright gap is an optical proxy, not
 * a white-cell count, and µm/s depends on a calibrated scale.
 */

type Source = "simulator" | "video" | "camera";

const WORK_WIDTH = 320;
const KYMO_WIDTH = 360;
const KYMO_HEIGHT = 240;
const SIM_UM_PER_PX = 3.0;

interface Metrics {
  umPerS: number | null;
  pxPerFrame: number | null;
  sharpness: number | null;
  eventsPerMinute: number;
  events: number;
  truthUmPerS: number | null;
  segments: number[];
}

const EMPTY: Metrics = {
  umPerS: null,
  pxPerFrame: null,
  sharpness: null,
  eventsPerMinute: 0,
  events: 0,
  truthUmPerS: null,
  segments: [],
};

export function LiveLab({ embedded = false }: { embedded?: boolean }) {
  const stageRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const kymoRef = useRef<HTMLCanvasElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  const [source, setSource] = useState<Source>("simulator");
  const [running, setRunning] = useState(true);
  const [speedSetting, setSpeedSetting] = useState(7); // arterial px/frame
  const [gapsPerMinute, setGapsPerMinute] = useState(48);
  const [noise, setNoise] = useState(4);
  const [cold, setCold] = useState(false);
  const [metrics, setMetrics] = useState<Metrics>(EMPTY);
  const [history, setHistory] = useState<{ measured: number; truth: number | null }[]>([]);
  const [drawnPath, setDrawnPath] = useState<Point[]>([]);
  const [pathReady, setPathReady] = useState(false);
  const [fps, setFps] = useState(30);
  const [umPerPx, setUmPerPx] = useState(1.0);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [sourceError, setSourceError] = useState<string | null>(null);
  const [workHeight, setWorkHeight] = useState(240);

  const simRef = useRef<CapillarySimulator | null>(null);
  const trackerRef = useRef<KymographTracker | null>(null);
  const frameRef = useRef(0);
  const imageRef = useRef<ImageData | null>(null);

  /* ------------------------------------------------------- source setup */

  const resetSimulator = useCallback(() => {
    const sim = new CapillarySimulator({
      arterialVelocity: speedSetting,
      gapsPerMinute,
      noise,
      umPerPx: SIM_UM_PER_PX,
      seed: Math.floor(Math.random() * 1e9),
    });
    simRef.current = sim;
    trackerRef.current = new KymographTracker(sim.centerline, KYMO_HEIGHT);
    frameRef.current = 0;
    setCold(false);
    setHistory([]);
    setMetrics(EMPTY);
    setWorkHeight(sim.params.height);
  }, [speedSetting, gapsPerMinute, noise]);

  // A new speed rebuilds the vessel; gaps and noise change live.
  useEffect(() => {
    if (source === "simulator") resetSimulator();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, speedSetting]);

  useEffect(() => {
    if (simRef.current) simRef.current.gapsPerMinute = gapsPerMinute;
  }, [gapsPerMinute]);
  useEffect(() => {
    if (simRef.current) simRef.current.noise = noise;
  }, [noise]);
  useEffect(() => {
    simRef.current?.setFlow(cold ? 0.33 : 1);
  }, [cold]);

  // Video and camera sources.
  useEffect(() => {
    const video = videoRef.current;
    if (!video || source === "simulator") return;
    setSourceError(null);
    setDrawnPath([]);
    setPathReady(false);
    trackerRef.current = null;
    setMetrics(EMPTY);
    setHistory([]);
    let stream: MediaStream | null = null;
    let objectUrl: string | null = null;

    const onLoaded = () => {
      const h = Math.round((video.videoHeight / Math.max(1, video.videoWidth)) * WORK_WIDTH) || 240;
      setWorkHeight(h);
    };
    video.addEventListener("loadedmetadata", onLoaded);

    if (source === "camera") {
      navigator.mediaDevices
        ?.getUserMedia({ video: { width: { ideal: 1280 }, frameRate: { ideal: 30 } } })
        .then((s) => {
          stream = s;
          video.srcObject = s;
          const settings = s.getVideoTracks()[0]?.getSettings();
          if (settings?.frameRate) setFps(Math.round(settings.frameRate));
          void video.play();
        })
        .catch(() => setSourceError("Нет доступа к камере. Разрешите доступ в браузере или выберите видеофайл."));
    } else if (videoFile) {
      objectUrl = URL.createObjectURL(videoFile);
      video.srcObject = null;
      video.src = objectUrl;
      video.loop = true;
      video.muted = true;
      void video.play();
    }
    return () => {
      video.removeEventListener("loadedmetadata", onLoaded);
      video.pause();
      stream?.getTracks().forEach((t) => t.stop());
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      video.removeAttribute("src");
      video.srcObject = null;
    };
  }, [source, videoFile]);

  /* ----------------------------------------------------------- the loop */

  // Driven by a timer at the source frame rate rather than by animation
  // frames: the measurement is per video frame, so its clock must be the
  // video's, and it keeps running when the page is not being repainted.
  useEffect(() => {
    if (!running) return;
    const rate = source === "simulator" ? 30 : fps;
    const tick = () => {
      const stage = stageRef.current;
      const kymo = kymoRef.current;
      if (!stage || !kymo) return;
      const ctx = stage.getContext("2d", { willReadFrequently: true });
      const kctx = kymo.getContext("2d");
      if (!ctx || !kctx) return;

      if (source === "simulator") {
        const sim = simRef.current;
        if (!sim) return;
        if (!imageRef.current || imageRef.current.width !== sim.params.width) {
          imageRef.current = ctx.createImageData(sim.params.width, sim.params.height);
        }
        sim.step();
        sim.render(imageRef.current);
        ctx.putImageData(imageRef.current, 0, 0);
        trackerRef.current?.push(imageRef.current.data, sim.params.width, sim.params.height, 2);
      } else {
        const video = videoRef.current;
        if (!video || video.readyState < 2) return;
        ctx.drawImage(video, 0, 0, stage.width, stage.height);
        if (trackerRef.current) {
          const pixels = ctx.getImageData(0, 0, stage.width, stage.height);
          trackerRef.current.push(pixels.data, stage.width, stage.height, 2);
        }
      }

      frameRef.current++;
      const tracker = trackerRef.current;
      if (!tracker) return;
      if (frameRef.current % 2 === 0) {
        const img = kctx.createImageData(KYMO_WIDTH, KYMO_HEIGHT);
        drawKymograph(tracker, img);
        kctx.putImageData(img, 0, 0);
      }
      if (frameRef.current % 15 === 0 && tracker.rows.length >= 45) {
        const est = tracker.estimate(Math.min(90, tracker.rows.length));
        const scale = source === "simulator" ? SIM_UM_PER_PX : umPerPx;
        const rate = source === "simulator" ? 30 : fps;
        const truth = source === "simulator" && simRef.current ? simRef.current.trueVelocity() * rate * scale : null;
        if (est) {
          const measured = est.pxPerFrame * rate * scale;
          setMetrics({
            umPerS: measured,
            pxPerFrame: est.pxPerFrame,
            sharpness: est.sharpness,
            eventsPerMinute: tracker.eventsPerMinute(rate),
            events: tracker.events.length,
            truthUmPerS: truth,
            segments: est.segments.map((v) => v * rate * scale),
          });
          setHistory((h) => [...h.slice(-59), { measured, truth }]);
        }
      }
    };
    const timer = window.setInterval(tick, 1000 / Math.max(1, Math.min(120, rate)));
    return () => window.clearInterval(timer);
  }, [source, running, fps, umPerPx]);

  /* ------------------------------------------------------------ overlay */

  useEffect(() => {
    const overlay = overlayRef.current;
    const ctx = overlay?.getContext("2d");
    if (!overlay || !ctx) return;
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    const path =
      source === "simulator" ? simRef.current?.centerline ?? [] : pathReady ? trackerRef.current?.path ?? [] : drawnPath;
    if (path.length > 1) {
      ctx.strokeStyle = "rgba(255,255,255,0.75)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      path.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (source !== "simulator" && !pathReady) {
      ctx.fillStyle = "#ffffff";
      drawnPath.forEach((p) => {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 2.5, 0, Math.PI * 2);
        ctx.fill();
      });
    }
    const gatePath = source === "simulator" ? simRef.current?.centerline : pathReady ? trackerRef.current?.path : null;
    if (gatePath && gatePath.length) {
      const g = gatePath[Math.floor(gatePath.length / 2)];
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(g.x, g.y, 7, 0, Math.PI * 2);
      ctx.stroke();
    }
  }, [source, drawnPath, pathReady, workHeight, metrics.events]);

  const onOverlayClick = (event: React.MouseEvent<HTMLCanvasElement>) => {
    if (source === "simulator" || pathReady) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * WORK_WIDTH;
    const y = ((event.clientY - rect.top) / rect.height) * workHeight;
    setDrawnPath((p) => [...p, { x, y }]);
  };

  const finishPath = () => {
    if (drawnPath.length < 2) return;
    trackerRef.current = new KymographTracker(drawnPath, KYMO_HEIGHT);
    frameRef.current = 0;
    setPathReady(true);
    setHistory([]);
  };

  /* ------------------------------------------------------ server check */

  const [serverResult, setServerResult] = useState<Awaited<ReturnType<typeof api.liveAnalyze>> | null>(null);
  const [serverBusy, setServerBusy] = useState(false);
  const [serverError, setServerError] = useState<string | null>(null);
  const runServer = async () => {
    if (!videoFile) return;
    setServerBusy(true);
    setServerError(null);
    try {
      const path = pathReady && trackerRef.current ? scalePath(trackerRef.current.path) : null;
      setServerResult(await api.liveAnalyze(videoFile, { fps, umPerPx, centerline: path }));
    } catch (error) {
      setServerError(error instanceof ApiError ? error.message : "Серверный анализ не удался.");
    } finally {
      setServerBusy(false);
    }
  };
  // The server works in the video's own pixels; the stage is 320 px wide.
  const scalePath = (path: Point[]) => {
    const video = videoRef.current;
    const factor = video && video.videoWidth ? video.videoWidth / WORK_WIDTH : 1;
    return path.filter((_, i) => i % 6 === 0).map((p) => [p.x * factor, p.y * factor] as [number, number]);
  };

  /* ---------------------------------------------------------------- UI */

  const error =
    metrics.umPerS != null && metrics.truthUmPerS
      ? Math.abs(metrics.umPerS - metrics.truthUmPerS) / metrics.truthUmPerS
      : null;

  return (
    <div className={embedded ? "" : "mx-auto max-w-[1280px] px-6 pb-16 pt-6 md:px-8"}>
      {!embedded && (
        <div className="mb-8 max-w-[860px]">
          <div className="flex flex-wrap items-center gap-2.5">
            <Chip tone="outline">HemoScan 2.0</Chip>
            <Chip tone="outline">исследовательский модуль</Chip>
          </div>
          <h1 className="mt-4 font-display text-[clamp(32px,4.6vw,56px)] leading-[1.08] text-bone">
            Кровь без иглы
          </h1>
          <p className="mt-4 max-w-[64ch] text-[15px] leading-relaxed text-fog">
            Видео капилляра у основания ногтя превращается в числа: скорость кровотока и светлые
            разрывы в потоке эритроцитов. Ниже — живой расчёт прямо в браузере. Симулятор знает
            истинный ответ, поэтому видно, насколько точно измеряет ИИ.
          </p>
        </div>
      )}

      <div className="mb-4 flex flex-wrap items-center gap-1.5">
        {(
          [
            ["simulator", "Симулятор капилляра", FlaskConical],
            ["video", "Видеофайл", Film],
            ["camera", "Камера / USB-микроскоп", Camera],
          ] as const
        ).map(([id, label, Icon]) => (
          <button
            key={id}
            onClick={() => setSource(id)}
            className={clsx(
              "inline-flex items-center gap-2 rounded-md border px-3 py-1.5 text-[12px] transition-colors",
              source === id
                ? "border-bone/70 bg-slate-elevated text-bone"
                : "border-slate-elevated text-fog hover:text-bone",
            )}
          >
            <Icon size={13} strokeWidth={1.5} />
            {label}
          </button>
        ))}
        <button
          onClick={() => setRunning((r) => !r)}
          className="ml-auto inline-flex items-center gap-2 rounded-md border border-slate-elevated px-3 py-1.5 text-[12px] text-fog hover:text-bone"
        >
          {running ? <Pause size={13} strokeWidth={1.5} /> : <Play size={13} strokeWidth={1.5} />}
          {running ? "Пауза" : "Пуск"}
        </button>
      </div>

      <div className="grid gap-5 lg:grid-cols-[1.25fr_1fr]">
        {/* ----------------------------------------------------- stage */}
        <div className="space-y-4">
          <div className="relative overflow-hidden rounded-lg border border-slate-elevated bg-obsidian">
            <canvas
              ref={stageRef}
              width={WORK_WIDTH}
              height={workHeight}
              className="block w-full"
              aria-label="Видео капилляра"
            />
            <canvas
              ref={overlayRef}
              width={WORK_WIDTH}
              height={workHeight}
              onClick={onOverlayClick}
              className={clsx(
                "absolute inset-0 h-full w-full",
                source !== "simulator" && !pathReady && "cursor-crosshair",
              )}
            />
            <div className="pointer-events-none absolute left-3 top-3 flex gap-1.5">
              <span className="rounded bg-obsidian/80 px-2 py-0.5 font-mono text-[10px] uppercase tracking-[0.08em] text-fog">
                {source === "simulator" ? "симуляция" : source === "video" ? "видео" : "камера"}
              </span>
              {cold && (
                <span className="rounded bg-obsidian/80 px-2 py-0.5 font-mono text-[10px] uppercase tracking-[0.08em] text-bone">
                  холодовой тест
                </span>
              )}
            </div>
            <video ref={videoRef} className="hidden" playsInline muted />
          </div>

          {source === "simulator" && (
            <div className="rounded-lg border border-slate-elevated bg-graphite-card p-4">
              <div className="grid gap-4 sm:grid-cols-3">
                <Slider label="Кровоток" value={speedSetting} min={3} max={12} step={1}
                  display={`${Math.round(speedSetting * 0.74 * 30 * SIM_UM_PER_PX)} мкм/с`}
                  onChange={setSpeedSetting} />
                <Slider label="Светлые разрывы" value={gapsPerMinute} min={0} max={120} step={6}
                  display={`${gapsPerMinute} / мин`} onChange={setGapsPerMinute} />
                <Slider label="Шум камеры" value={noise} min={0} max={14} step={1}
                  display={`σ ${noise}`} onChange={setNoise} />
              </div>
              <div className="mt-4 flex flex-wrap gap-2">
                <button
                  onClick={() => setCold((c) => !c)}
                  className={clsx(
                    "inline-flex items-center gap-2 rounded-md border px-3.5 py-2 text-[13px] transition-colors",
                    cold ? "border-bone bg-slate-elevated text-bone" : "border-bone/70 text-bone hover:bg-slate-elevated",
                  )}
                >
                  <Snowflake size={14} strokeWidth={1.5} />
                  {cold ? "Согреть руку" : "Холодовой тест"}
                </button>
                <button
                  onClick={resetSimulator}
                  className="inline-flex items-center gap-2 rounded-md border border-slate-elevated px-3.5 py-2 text-[13px] text-fog hover:text-bone"
                >
                  <RotateCcw size={14} strokeWidth={1.5} />
                  Новый капилляр
                </button>
              </div>
              <p className="mt-3 text-[11px] leading-relaxed text-smoke">
                Холодовой тест моделирует известную физиологию: при локальном охлаждении медиана
                скорости клеток в капиллярах ногтевого валика падала с 671 до 221 мкм/с (Hahn &amp;
                Shore, J. Physiol. 1994).
              </p>
            </div>
          )}

          {source !== "simulator" && (
            <div className="space-y-3 rounded-lg border border-slate-elevated bg-graphite-card p-4">
              {source === "video" && (
                <label className="inline-flex cursor-pointer items-center gap-2 rounded-md border border-bone/70 px-3.5 py-2 text-[13px] text-bone hover:bg-slate-elevated">
                  <Upload size={14} strokeWidth={1.5} />
                  {videoFile ? videoFile.name : "Выбрать видео капилляра"}
                  <input
                    type="file"
                    accept="video/*"
                    className="hidden"
                    onChange={(e) => setVideoFile(e.target.files?.[0] ?? null)}
                  />
                </label>
              )}
              {sourceError && <Notice tone="limitation">{sourceError}</Notice>}
              <div className="flex flex-wrap items-center gap-2 text-[12px] text-fog">
                <Spline size={14} strokeWidth={1.5} />
                {pathReady
                  ? "Линия капилляра задана. Измерение идёт."
                  : "Кликайте по кадру вдоль капилляра от входа к выходу, затем нажмите «Готово»."}
                {!pathReady && (
                  <button
                    onClick={finishPath}
                    disabled={drawnPath.length < 2}
                    className="rounded-md border border-bone/70 px-3 py-1 text-[12px] text-bone disabled:opacity-40"
                  >
                    Готово ({drawnPath.length})
                  </button>
                )}
                <button
                  onClick={() => {
                    setDrawnPath([]);
                    setPathReady(false);
                    trackerRef.current = null;
                  }}
                  className="rounded-md border border-slate-elevated px-3 py-1 text-[12px] text-fog hover:text-bone"
                >
                  Сбросить линию
                </button>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <NumberField label="Кадров в секунду" value={fps} onChange={setFps} />
                <NumberField label="Калибровка, мкм / пиксель кадра" value={umPerPx} step={0.1} onChange={setUmPerPx} />
              </div>
              {source === "video" && videoFile && (
                <div className="flex flex-wrap items-center gap-3">
                  <button
                    onClick={runServer}
                    disabled={IS_MOCK_MODE || serverBusy}
                    className="inline-flex items-center gap-2 rounded-md border border-slate-elevated px-3.5 py-2 text-[13px] text-fog hover:text-bone disabled:opacity-40"
                    title={IS_MOCK_MODE ? "Серверный анализ доступен при подключённом backend" : undefined}
                  >
                    <Activity size={14} strokeWidth={1.5} />
                    {serverBusy ? "Сервер анализирует…" : "Точный анализ на сервере"}
                  </button>
                  {IS_MOCK_MODE && (
                    <span className="text-[11px] text-smoke">В демо-режиме нет сервера — работает только анализ в браузере.</span>
                  )}
                </div>
              )}
              {serverError && <Notice tone="limitation">{serverError}</Notice>}
              {serverResult && <ServerResult result={serverResult} />}
            </div>
          )}
        </div>

        {/* --------------------------------------------------- metrics */}
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3">
            <Metric
              label="Скорость кровотока"
              value={metrics.umPerS != null ? Math.round(metrics.umPerS).toString() : "—"}
              unit="мкм/с"
              big
            />
            <Metric
              label="Светлые разрывы"
              value={metrics.events ? metrics.eventsPerMinute.toFixed(0) : "—"}
              unit={`/ мин · всего ${metrics.events}`}
              big
            />
            {source === "simulator" ? (
              <Metric
                label="Истина симулятора"
                value={metrics.truthUmPerS != null ? Math.round(metrics.truthUmPerS).toString() : "—"}
                unit={error != null ? `мкм/с · ошибка ${(error * 100).toFixed(1)}%` : "мкм/с"}
              />
            ) : (
              <Metric label="Кадров измерено" value={String(trackerRef.current?.frameCount ?? 0)} unit="" />
            )}
            <Metric
              label="Уверенность сигнала"
              value={metrics.sharpness != null ? metrics.sharpness.toFixed(0) : "—"}
              unit={metrics.sharpness != null ? (metrics.sharpness >= 5 ? "надёжно" : "слабый сигнал") : ""}
            />
          </div>

          <div className="rounded-lg border border-slate-elevated bg-graphite-card p-4">
            <div className="mb-2 flex items-baseline justify-between">
              <span className="label-caps">Кимограф</span>
              <span className="text-[11px] text-smoke">время ↓ · сосуд → · наклон полос = скорость</span>
            </div>
            <canvas
              ref={kymoRef}
              width={KYMO_WIDTH}
              height={KYMO_HEIGHT}
              className="block h-[200px] w-full rounded bg-obsidian"
              aria-label="Кимограф"
            />
            {metrics.segments.length === 3 && (
              <div className="mt-3 grid grid-cols-3 gap-2 text-center">
                {["вход (артериальное колено)", "вершина петли", "выход (венозное колено)"].map((name, i) => (
                  <div key={name} className="rounded border border-slate-elevated px-2 py-1.5">
                    <div className="font-mono text-[13px] text-bone">{Math.round(metrics.segments[i])}</div>
                    <div className="text-[10px] text-smoke">{name}</div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="rounded-lg border border-slate-elevated bg-graphite-card p-4">
            <div className="mb-2 flex items-baseline justify-between">
              <span className="label-caps">Скорость во времени</span>
              {source === "simulator" && (
                <span className="text-[11px] text-smoke">сплошная — ИИ · пунктир — истина</span>
              )}
            </div>
            <Sparkline history={history} />
          </div>
        </div>
      </div>

      <div className="mt-6 grid gap-4 md:grid-cols-3">
        <Notice>
          Метод: стабилизация кадра → линия капилляра → кимограф → скорость по наклону полос
          («сдвиг и выравнивание») → счёт светлых разрывов на контрольной линии. На
          синтетической истине анализатор проверен тестами; отчёт — reports/live_validation.
        </Notice>
        <Notice tone="limitation">
          Светлый разрыв — оптический прокси прохождения лейкоцита (Bourquard et al., Sci. Rep.
          2018; исследования Leuko PointCheck), а не подсчёт лейкоцитов. Клинического значения
          эти числа пока не имеют.
        </Notice>
        <Notice tone="limitation">
          Съёмка пальца — исследование на человеке: только добровольцы, с согласием и по правилам
          конкурса. Скорость в мкм/с верна только при откалиброванном масштабе и частоте кадров.
        </Notice>
      </div>

      {!embedded && (
        <div className="mt-8">
          <Link to="/" className="text-[13px] text-voltage-blue hover:underline">
            ← На главную HemoScan
          </Link>
        </div>
      )}
    </div>
  );
}

function Slider({
  label, value, min, max, step, display, onChange,
}: {
  label: string; value: number; min: number; max: number; step: number; display: string;
  onChange: (value: number) => void;
}) {
  return (
    <label className="block">
      <span className="flex items-baseline justify-between">
        <span className="label-caps">{label}</span>
        <span className="font-mono text-[12px] text-bone">{display}</span>
      </span>
      <input
        type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="mt-2 w-full accent-[var(--color-bone)]"
      />
    </label>
  );
}

function NumberField({
  label, value, onChange, step = 1,
}: { label: string; value: number; onChange: (v: number) => void; step?: number }) {
  return (
    <label className="block">
      <span className="label-caps">{label}</span>
      <input
        type="number" min={step} step={step} value={value}
        onChange={(e) => onChange(Math.max(step, Number(e.target.value) || step))}
        className="mt-1.5 w-full rounded-md border border-iron-peak bg-graphite-card px-3 py-2 font-mono text-[13px] text-bone focus:border-voltage-blue focus:outline-none"
      />
    </label>
  );
}

function Metric({ label, value, unit, big = false }: { label: string; value: string; unit: string; big?: boolean }) {
  return (
    <div className="rounded-lg border border-slate-elevated bg-graphite-card px-4 py-3.5">
      <div className="label-caps">{label}</div>
      <div className={clsx("mt-1 font-mono tabular-nums text-bone", big ? "text-[34px] leading-tight" : "text-[22px]")}>
        {value}
      </div>
      <div className="text-[11px] text-smoke">{unit}</div>
    </div>
  );
}

function Sparkline({ history }: { history: { measured: number; truth: number | null }[] }) {
  if (history.length < 2) {
    return <div className="flex h-[110px] items-center justify-center text-[12px] text-smoke">Собираем данные…</div>;
  }
  const values = history.flatMap((h) => [h.measured, h.truth ?? h.measured]);
  const max = Math.max(...values) * 1.15;
  const x = (i: number) => (i / (history.length - 1)) * 100;
  const y = (v: number) => 100 - (v / max) * 100;
  const line = (pick: (h: { measured: number; truth: number | null }) => number | null) =>
    history
      .map((h, i) => {
        const v = pick(h);
        return v == null ? null : `${x(i)},${y(v)}`;
      })
      .filter(Boolean)
      .join(" ");
  return (
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="h-[110px] w-full" role="img" aria-label="Скорость во времени">
      <polyline points={line((h) => h.truth)} fill="none" stroke="var(--color-fog)" strokeWidth={1} strokeDasharray="2 2" vectorEffect="non-scaling-stroke" />
      <polyline points={line((h) => h.measured)} fill="none" stroke="var(--color-bone)" strokeWidth={1.75} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

const VERDICT_LABEL = { good: "видео пригодно", usable: "с оговорками", retake: "переснять" } as const;

/** Plan §7.4: what is wrong with the clip and what to change at the rig. */
function VideoQuality({ video }: { video: LiveVideoQuality }) {
  const problems = video.checks.filter((c) => c.status !== "ok");
  return (
    <div className="rounded border border-slate-elevated p-2.5 text-[12px]">
      <div className="flex items-baseline justify-between gap-2">
        <span className="label-caps">Качество видео</span>
        <span className="font-mono text-bone">{VERDICT_LABEL[video.verdict]}</span>
      </div>
      <p className="mt-1 text-fog">{video.summary}</p>
      {problems.length > 0 && (
        <ul className="mt-2 space-y-1.5">
          {problems.map((check) => (
            <li key={check.code} className={check.status === "fail" ? "text-bone" : "text-fog"}>
              {check.status === "fail" ? "Переснять · " : "Внимание · "}
              {check.message}
            </li>
          ))}
        </ul>
      )}
      {video.policy_status === "simulator_only" && (
        <p className="mt-2 text-[10px] text-smoke">Пороги пока подобраны на синтетических видео.</p>
      )}
    </div>
  );
}

function ServerResult({ result }: { result: Awaited<ReturnType<typeof api.liveAnalyze>> }) {
  return (
    <div className="space-y-3 rounded-md border border-slate-elevated bg-obsidian/60 p-3">
      <div className="label-caps">Сервер · {result.frames} кадров · {result.fps.toFixed(0)} fps</div>
      <div className="grid grid-cols-3 gap-2 text-center">
        <div>
          <div className="font-mono text-[18px] text-bone">
            {result.velocity.um_per_s != null ? Math.round(result.velocity.um_per_s) : result.velocity.px_per_frame.toFixed(2)}
          </div>
          <div className="text-[10px] text-smoke">{result.velocity.um_per_s != null ? "мкм/с" : "px/кадр"}</div>
        </div>
        <div>
          <div className="font-mono text-[18px] text-bone">{result.events.per_minute.toFixed(0)}</div>
          <div className="text-[10px] text-smoke">разрывов / мин</div>
        </div>
        <div>
          <div className="font-mono text-[18px] text-bone">{result.quality.reliable ? "да" : "нет"}</div>
          <div className="text-[10px] text-smoke">надёжно</div>
        </div>
      </div>
      {result.quality.video && <VideoQuality video={result.quality.video} />}
      <div className="grid grid-cols-2 gap-2">
        <img src={`data:image/png;base64,${result.images.overlay_png_base64}`} alt="Линия капилляра" className="w-full rounded" />
        <img src={`data:image/png;base64,${result.images.kymograph_png_base64}`} alt="Кимограф" className="w-full rounded" />
      </div>
    </div>
  );
}
