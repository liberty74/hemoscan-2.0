/**
 * The bench around the CyberDeck (edge/hemoscan_edge/bench.py): the face on an
 * ESP32 with a screen, the sensor node on an ESP8266, the microscope camera and
 * the smear analysis that runs on the deck itself.
 *
 * Everything here is read from the deck once a second; buttons send commands
 * to it. Pulse is a sensor demonstration, the deck's count is a detector
 * output that no clinician has reviewed.
 */

import { useMutation, useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useState, type ReactNode } from "react";
import { Button, Card, Empty, Loading, Notice, SectionTitle } from "../ui";
import {
  DeckError, type AnalysisSource, type BenchCommand, type BenchDevice, type DeckClient, type FaceMood,
} from "../../lib/deck";

const MOOD_TEXT: Record<FaceMood, string> = {
  idle: "спокойно смотрит",
  thinking: "думает: идёт анализ",
  happy: "радуется: анализ готов",
  surprised: "удивилось",
  pulse: "показывает пульс",
  sad: "грустит: анализ не удался",
};

const ANALYSIS_ERROR: Record<string, string> = {
  camera_not_found: "Камера микроскопа не найдена.",
  no_samples: "На кибердеке нет примеров.",
};

function Dot({ on }: { on: boolean }) {
  return (
    <span
      className="mr-2 inline-block h-2 w-2 shrink-0 rounded-full"
      style={{ backgroundColor: on ? "var(--color-consensus-green)" : "var(--color-iron-peak)" }}
    />
  );
}

function Row({ on, title, detail, right }: { on: boolean; title: string; detail?: ReactNode; right?: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4 border-b border-slate-elevated py-2.5 last:border-0">
      <div className="flex items-start">
        <span className="mt-1.5"><Dot on={on} /></span>
        <div>
          <div className="text-[13px] text-bone">{title}</div>
          {detail && <div className="text-[12px] text-fog">{detail}</div>}
        </div>
      </div>
      {right && <div className="text-right text-[12px] text-fog">{right}</div>}
    </div>
  );
}

function link(device?: BenchDevice): ReactNode {
  if (!device) return "ещё не выходило на связь";
  if (!device.online) return `нет связи ${Math.round(device.seen_s_ago)} с`;
  return <span className="font-mono">{device.ip} · {device.rssi} dBm</span>;
}

export function BenchPanel({ deck, deckKey }: { deck: DeckClient; deckKey: string }) {
  const bench = useQuery({
    queryKey: ["deck-bench", deckKey],
    queryFn: () => deck.bench(),
    refetchInterval: 1000,
    retry: false,
  });
  const analyze = useMutation({ mutationFn: (source: AnalysisSource) => deck.benchAnalyze(source) });
  const command = useMutation({ mutationFn: (cmd: BenchCommand) => deck.benchCommand(cmd) });
  const [image, setImage] = useState<string | null>(null);

  const b = bench.data;
  const finishedAt = b?.analysis.finished_at;
  const hasImage = !!b?.analysis.has_image;
  useEffect(() => {
    if (!hasImage) return;
    let url: string | null = null;
    let alive = true;
    deck.benchImageSrc().then((src) => {
      url = src;
      if (alive) setImage(src);
    }).catch(() => undefined);
    return () => {
      alive = false;
      if (url?.startsWith("blob:")) URL.revokeObjectURL(url);
    };
  }, [deck, finishedAt, hasImage]);

  if (bench.isLoading) return <Card><Loading label="Связь со стендом" /></Card>;
  if (bench.isError || !b) {
    const old = bench.error instanceof DeckError && bench.error.status === 404;
    return (
      <Card>
        <SectionTitle hint="Лицо, датчики и анализ на кибердеке">Стенд</SectionTitle>
        <Empty>{old ? "Этот кибердек без стенда: обновите программу кибердека." : "Стенд недоступен: нет связи с кибердеком."}</Empty>
      </Card>
    );
  }

  const face = b.devices.find((d) => d.kind === "face");
  const sensorNode = b.devices.find((d) => d.kind === "sensors");
  const s = b.sensors;
  const a = b.analysis;
  const running = a.state === "running";
  const analyzeError = analyze.error instanceof DeckError && analyze.error.code === "busy"
    ? "Кибердек уже считает." : analyze.error ? String(analyze.error) : "";

  return (
    <Card>
      <SectionTitle hint="Лицо, датчики и анализ на кибердеке; обновляется каждую секунду">Стенд</SectionTitle>

      <div className="label-caps mb-1">Устройства</div>
      <div className="mb-5">
        <Row on title="Кибердек (Raspberry Pi 5)"
          detail={b.analyzer ? "анализ кадра на месте: детектор 2.1.0" : "анализ кадра на месте недоступен"} />
        <Row on={b.camera.present} title="Камера микроскопа"
          detail={b.camera.present
            ? b.camera.kind === "esp32" ? `ESP32-CAM ${b.camera.where}` : `USB-камера ${b.camera.where}`
            : "не подключена: анализ возьмёт пример с кибердека"} />
        <Row on={!!face?.online} title="Лицо: ESP32 с экраном" right={link(face)}
          detail={face?.online ? MOOD_TEXT[b.face.mood] : "прошивка hardware/bench/face_esp32"} />
        <Row on={!!sensorNode?.online} title="Датчики: ESP8266" right={link(sensorNode)}
          detail={sensorNode?.online
            ? `MPU6050 ${s.has_mpu ? "есть" : "нет"} · MAX30102 ${s.has_pulse ? "есть" : "нет"}`
            : "прошивка hardware/bench/sensors_esp8266"} />
      </div>

      <div className="grid gap-5 xl:grid-cols-2">
        <div>
          <div className="label-caps mb-2">Датчики</div>
          <dl className="grid grid-cols-[110px_1fr] gap-y-1.5 text-[13px]">
            <dt className="text-fog">Тряска</dt>
            <dd className="text-bone">
              {!s.online || !s.has_mpu ? "датчик не подключён"
                : s.shake_s_ago === null ? "не было"
                : `${s.shake_s_ago} с назад`}
            </dd>
            <dt className="text-fog">Ускорение</dt>
            <dd className="font-mono text-bone">{s.online && s.has_mpu ? `${s.g.toFixed(2)} g` : "—"}</dd>
            <dt className="text-fog">Пульс</dt>
            <dd className="text-bone">
              {!s.online || !s.has_pulse ? "датчик не подключён"
                : !s.finger ? "нет пальца"
                : s.bpm ? `${s.bpm} уд/мин` : "считает…"}
            </dd>
          </dl>
          <div className="mt-3 flex flex-wrap gap-2">
            <Button variant="quiet" onClick={() => command.mutate({ target: "sensors", action: "beep" })}
              disabled={!sensorNode?.online}>Пискнуть</Button>
            <Button variant="quiet" onClick={() => command.mutate({ target: "face", action: "surprise" })}
              disabled={!face?.online}>Удивить лицо</Button>
          </div>
          <div className="mt-3">
            <Notice tone="limitation">Пульс с MAX30102 — демонстрация датчика, а не анализ крови.</Notice>
          </div>
        </div>

        <div>
          <div className="label-caps mb-2">Анализ на кибердеке</div>
          <div className="flex flex-wrap gap-2">
            <Button variant="solid" onClick={() => analyze.mutate("camera")} disabled={running || !b.camera.present || !b.analyzer}>
              Снять кадр и посчитать
            </Button>
            <Button variant="quiet" onClick={() => analyze.mutate("sample")} disabled={running || !b.analyzer}>
              Посчитать пример
            </Button>
          </div>
          {analyzeError && <p className="mt-2 text-[12px] text-fog">{analyzeError}</p>}
          <div className="mt-3 text-[13px]">
            {running && <Loading label="Кибердек считает клетки" />}
            {a.state === "error" && (
              <p className="text-fog">{ANALYSIS_ERROR[a.error ?? ""] ?? a.error}</p>
            )}
            {a.state === "done" && (
              <dl className="grid grid-cols-[110px_1fr] gap-y-1.5">
                <dt className="text-fog">Эритроциты</dt>
                <dd className="font-mono text-bone">{a.rbc}</dd>
                <dt className="text-fog">Лейкоциты</dt>
                <dd className="font-mono text-bone">{a.wbc}</dd>
                <dt className="text-fog">Тромбоциты</dt>
                <dd className="font-mono text-bone">{a.plt}</dd>
                <dt className="text-fog">Кадр</dt>
                <dd className="text-bone">
                  {a.source === "camera" ? "с камеры" : "пример"}
                  <span className="ml-1.5 break-all font-mono text-[12px] text-fog">{a.file}</span>
                </dd>
                <dt className="text-fog">Время</dt>
                <dd className="font-mono text-bone">{a.seconds} с</dd>
              </dl>
            )}
            {a.state === "idle" && <p className="text-fog">Анализов ещё не было.</p>}
          </div>
        </div>
      </div>

      {image && a.state !== "running" && (
        <img src={image} alt="Кадр с рамками детектора"
          className={clsx("mt-4 w-full rounded-md border border-slate-elevated")} />
      )}
      <div className="mt-3">
        <Notice tone="limitation">
          Подсчёт делает детектор 2.1.0 прямо на кибердеке, без проверки врачом. На кадрах нашей камеры он пропускает
          часть эритроцитов.
        </Notice>
      </div>
    </Card>
  );
}
