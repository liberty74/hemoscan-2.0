import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { BenchPanel } from "../components/bench/BenchPanel";
import { Page } from "../components/layout/AppShell";
import {
  Button, Card, Empty, Field, Label, Loading, MockTag, Notice, SectionTitle, Table, Td, Th, inputClass,
} from "../components/ui";
import { IS_MOCK_MODE, tokens } from "../lib/api";
import {
  DeckError, FAULT_TEXT, SCAN_STATUS_TEXT, deckClient, loadDeckConfig, saveDeckConfig, smartStopTarget,
  type DeckConfig, type DeckFrame, type RobotState,
} from "../lib/deck";

const ROBOT_STATE: Record<RobotState["state"], string> = {
  idle: "готов",
  homing: "ищет ноль",
  moving: "едет",
  fault: "остановлен",
};

function errorText(e: unknown): string {
  if (e instanceof DeckError) {
    if (e.code === "unreachable") return "Кибердек не отвечает: проверьте адрес, сеть и что он запущен (serve).";
    if (e.code === "deck_key_required") return "Неверный ключ кибердека.";
    if (e.code === "busy") return "Кибердек уже снимает.";
    return e.code;
  }
  return e instanceof Error ? e.message : String(e);
}

export function Scanner() {
  const queryClient = useQueryClient();
  const [cfg, setCfg] = useState<DeckConfig>(loadDeckConfig);
  const [draft, setDraft] = useState<DeckConfig>(cfg);
  const deck = useMemo(() => deckClient(cfg), [cfg]);
  const [fields, setFields] = useState(30);
  const [area, setArea] = useState<[number, number]>([800, 600]);
  // Smart stop: keep scanning until enough WBC for the chosen precision (plan §2.3).
  const [smart, setSmart] = useState(true);
  const [halfWidth, setHalfWidth] = useState(0.1);
  const [rareOnePercent, setRareOnePercent] = useState(false);
  const [selectedScan, setSelectedScan] = useState<string | null>(null);
  const [selectedFrame, setSelectedFrame] = useState<DeckFrame | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [sampleId, setSampleId] = useState("");
  const [pseudonym, setPseudonym] = useState("");
  const [microscopeId, setMicroscopeId] = useState("MIC-01");
  // Plan §2/§6: the whole smear, not one field. Each field becomes an ordinary case.
  const [allFields, setAllFields] = useState(true);

  const status = useQuery({
    queryKey: ["deck", cfg.url, "status"],
    queryFn: () => deck.status(),
    refetchInterval: (q) => (q.state.data?.busy ? 800 : 4000),
    // A device monitor: keep polling while the operator is in another tab,
    // so the map is current when they come back (LAN requests are cheap).
    refetchIntervalInBackground: true,
    retry: false,
  });
  const scans = useQuery({
    queryKey: ["deck", cfg.url, "scans"],
    queryFn: () => deck.scans(),
    refetchInterval: status.data?.busy ? 1500 : 8000,
    refetchIntervalInBackground: true,
    retry: false,
    enabled: status.isSuccess,
  });
  const liveScanId = status.data?.scan?.scan_id ?? null;
  const shownScanId = selectedScan ?? liveScanId ?? scans.data?.[0]?.scan_id ?? null;
  const detail = useQuery({
    queryKey: ["deck", cfg.url, "scan", shownScanId],
    queryFn: () => deck.scan(shownScanId!),
    enabled: !!shownScanId && status.isSuccess,
    refetchInterval: status.data?.busy && shownScanId === liveScanId ? 1000 : false,
    refetchIntervalInBackground: true,
    retry: false,
  });

  // When a scan ends, the list and the map must show the final state at once,
  // not on their next slow poll (the last field and the upload form lagged).
  const busy = status.data?.busy ?? false;
  const wasBusy = useRef(false);
  useEffect(() => {
    if (wasBusy.current && !busy) void queryClient.invalidateQueries({ queryKey: ["deck", cfg.url] });
    wasBusy.current = busy;
  }, [busy, cfg.url, queryClient]);

  // frame preview: the deck needs its key header, so frames come as blobs
  useEffect(() => {
    let url: string | null = null;
    let cancelled = false;
    setPreview(null);
    if (selectedFrame && shownScanId) {
      deck.frameSrc(shownScanId, selectedFrame.file).then((u) => {
        if (cancelled) {
          if (u.startsWith("blob:")) URL.revokeObjectURL(u);
          return;
        }
        url = u;
        setPreview(u);
      }).catch(() => setPreview(null));
    }
    return () => {
      cancelled = true;
      if (url?.startsWith("blob:")) URL.revokeObjectURL(url);
    };
  }, [deck, selectedFrame, shownScanId]);

  const start = useMutation({
    mutationFn: () =>
      deck.startScan({
        fields,
        area_um: area,
        smart_stop: smart ? { target_half_width: halfWidth, detect_prevalence: rareOnePercent ? 0.01 : null, min_fields: 5 } : null,
      }),
    onSuccess: () => {
      setSelectedScan(null);
      setSelectedFrame(null);
      void queryClient.invalidateQueries({ queryKey: ["deck", cfg.url] });
    },
  });
  const stop = useMutation({ mutationFn: () => deck.stop() });
  const upload = useMutation({
    mutationFn: () =>
      deck.upload(shownScanId!, {
        api_base: import.meta.env.VITE_API_BASE_URL || window.location.origin,
        token: tokens.access() ?? "",
        sample_id: sampleId.trim().toUpperCase(),
        patient_pseudonym: pseudonym.trim(),
        microscope_id: microscopeId.trim().toUpperCase(),
        all_fields: allFields,
      }),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["deck", cfg.url] }),
  });

  const connect = () => {
    saveDeckConfig(draft);
    setCfg(draft);
    setSelectedScan(null);
    setSelectedFrame(null);
  };

  const st = status.data;
  const robot = st?.robot && "state" in st.robot ? st.robot : null;
  const scan = st?.scan;
  const frames = detail.data?.frames ?? [];
  const rows = frames.length ? Math.max(...frames.map((f) => f.row)) + 1 : 0;
  const cols = frames.length ? Math.max(...frames.map((f) => f.col)) + 1 : 0;
  const pct = scan && scan.planned ? Math.round((100 * scan.captured) / scan.planned) : 0;
  const shownSummary = scans.data?.find((s) => s.scan_id === shownScanId);
  const canUpload = !!shownScanId && !st?.busy && (shownSummary?.accepted ?? 0) > 0 && !shownSummary?.remote_case_id;

  return (
    <Page
      title="Сканер"
      subtitle="Кибердек и робот: стекло на столике → «Скан» → автофокус и обход мазка змейкой → каждый кадр проверен → лучшие поля уходят на анализ."
      actions={IS_MOCK_MODE ? <MockTag /> : undefined}
    >
      <div className="grid gap-5 lg:grid-cols-[360px_1fr]">
        <div className="space-y-5">
          <Card>
            <SectionTitle hint="Адрес и ключ кибердека в лабораторной сети">Подключение</SectionTitle>
            <div className="space-y-3">
              <Field label="Адрес">
                <input className={inputClass} value={draft.url} onChange={(e) => setDraft({ ...draft, url: e.target.value })}
                  placeholder="http://192.168.1.50:8765" />
              </Field>
              <Field label="Ключ" hint="Тот же, что в команде serve --key">
                <input className={inputClass} type="password" value={draft.key}
                  onChange={(e) => setDraft({ ...draft, key: e.target.value })} />
              </Field>
              <Button variant="quiet" onClick={connect}>Подключить</Button>
            </div>
            <div className="mt-5 border-t border-slate-elevated pt-4 text-[13px]">
              {status.isLoading && <Loading label="Связь с кибердеком" />}
              {status.isError && <p className="text-fog">{errorText(status.error)}</p>}
              {st && (
                <dl className="grid grid-cols-[120px_1fr] gap-y-1.5">
                  <dt className="text-fog">Устройство</dt>
                  <dd className="font-mono text-bone">{st.device_id}</dd>
                  <dt className="text-fog">Робот</dt>
                  <dd className="text-bone">
                    {st.busy ? "занят съёмкой" : robot ? ROBOT_STATE[robot.state] : "нет ответа"}
                    {st.simulated && <span className="block text-[12px] text-fog">симулятор: робот-столик не подключён</span>}
                    {robot?.state === "fault" && robot.fault && (
                      <span className="block text-[12px] text-fog">{FAULT_TEXT[robot.fault] ?? robot.fault}</span>
                    )}
                  </dd>
                  {robot && (
                    <>
                      <dt className="text-fog">Позиция, шаги</dt>
                      <dd className="font-mono text-bone">{robot.pos.join(" · ")}</dd>
                      <dt className="text-fog">Аварийный стоп</dt>
                      <dd className="text-bone">{robot.estop ? "нажат" : "отпущен"}</dd>
                    </>
                  )}
                  <dt className="text-fog">Масштаб</dt>
                  <dd className="font-mono text-bone">{st.calibration.um_per_px} мкм/пикс</dd>
                </dl>
              )}
            </div>
          </Card>

          <Card>
            <SectionTitle hint="Площадь в микрометрах от точки старта">Новый скан</SectionTitle>
            <div className="grid grid-cols-3 gap-3">
              <Field label="Полей">
                <input className={inputClass} type="number" min={1} max={400} value={fields}
                  onChange={(e) => setFields(Math.max(1, Math.min(400, Number(e.target.value) || 1)))} />
              </Field>
              <Field label="Ширина">
                <input className={inputClass} type="number" min={100} value={area[0]}
                  onChange={(e) => setArea([Number(e.target.value) || 100, area[1]])} />
              </Field>
              <Field label="Высота">
                <input className={inputClass} type="number" min={100} value={area[1]}
                  onChange={(e) => setArea([area[0], Number(e.target.value) || 100])} />
              </Field>
            </div>
            <div className="mt-4 space-y-2 text-[12px] text-fog">
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={smart} onChange={(e) => setSmart(e.target.checked)} />
                Остановиться, когда лейкоцитов достаточно
              </label>
              {smart && (
                <div className="space-y-2 pl-6">
                  <label className="flex items-center gap-2">
                    Точность формулы ±
                    <select className={inputClass + " w-auto"} value={halfWidth} onChange={(e) => setHalfWidth(Number(e.target.value))}>
                      <option value={0.15}>15 %</option>
                      <option value={0.1}>10 %</option>
                      <option value={0.07}>7 %</option>
                      <option value={0.05}>5 %</option>
                    </select>
                  </label>
                  <label className="flex items-center gap-2">
                    <input type="checkbox" checked={rareOnePercent} onChange={(e) => setRareOnePercent(e.target.checked)} />
                    Не пропустить популяцию 1 % (например, бласты)
                  </label>
                  <p className="text-smoke">
                    Цель: {smartStopTarget({ target_half_width: halfWidth, detect_prevalence: rareOnePercent ? 0.01 : null })} лейкоцитов,
                    не меньше 5 полей. Поля скана — предел: если лейкоцитов меньше, скан закончится без цели.
                  </p>
                </div>
              )}
            </div>
            <div className="mt-4 flex gap-2">
              <Button variant="solid" disabled={!st || st.busy || start.isPending} onClick={() => start.mutate()}>
                Скан
              </Button>
              <Button variant="ghost" disabled={!st?.busy || stop.isPending} onClick={() => stop.mutate()}>
                Стоп
              </Button>
            </div>
            {start.isError && <p className="mt-2 text-[12px] text-fog">{errorText(start.error)}</p>}
            <div className="mt-4">
              <Notice tone="limitation">
                «Стоп» завершает скан после текущего поля. Для аварийной остановки — красная кнопка на роботе: она
                обесточивает моторы.
              </Notice>
            </div>
          </Card>
        </div>

        <div className="space-y-5">
          <BenchPanel deck={deck} deckKey={cfg.url} />
          <Card>
            <SectionTitle
              hint={shownScanId ?? "Сканов пока нет"}
              right={scan && shownScanId === scan.scan_id ? (
                <span className="text-[12px] text-fog">{SCAN_STATUS_TEXT[scan.status] ?? scan.status}</span>
              ) : undefined}
            >
              Карта полей
            </SectionTitle>
            {scan && shownScanId === scan.scan_id && (
              <div className="mb-4">
                <div className="h-1.5 overflow-hidden rounded-full bg-slate-elevated">
                  <div className="h-full bg-bone transition-all" style={{ width: `${pct}%` }} />
                </div>
                <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-[12px] text-fog">
                  <span>снято {scan.captured} из {scan.planned}</span>
                  <span>принято {scan.accepted}</span>
                  <span>отбраковано {scan.rejected}</span>
                  <span>перефокусировок {scan.refocus_retries}</span>
                  <span>{scan.seconds} с</span>
                  {!!scan.wbc_target && (
                    <span className="text-bone">
                      лейкоцитов {scan.wbc_counted ?? 0} из {scan.wbc_target}
                      {scan.stop_reason === "target_reached" && " · цель достигнута"}
                      {scan.stop_reason === "plan_exhausted" &&
                        ` · цель не достигнута, нужно ещё ${Math.max(0, scan.wbc_target - (scan.wbc_counted ?? 0))} — увеличьте площадь`}
                    </span>
                  )}
                  {scan.error && <span>ошибка: {FAULT_TEXT[scan.error] ?? scan.error}</span>}
                </div>
              </div>
            )}
            {st?.phase === "starting" && <Loading label="Поиск нуля и фокуса" />}
            {frames.length === 0 && st?.phase !== "starting" && <Empty>Полей пока нет</Empty>}
            {frames.length > 0 && (
              <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_320px]">
                <div>
                  <div
                    className="grid gap-1"
                    style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`, maxWidth: cols * 56 }}
                  >
                    {Array.from({ length: rows * cols }, (_, i) => {
                      const r = Math.floor(i / cols);
                      const c = i % cols;
                      const f = frames.find((x) => x.row === r && x.col === c);
                      return (
                        <button
                          key={i}
                          type="button"
                          disabled={!f}
                          onClick={() => f && setSelectedFrame(f)}
                          title={f ? `r${r} c${c} · z ${f.z} · резкость ${f.sharpness}` : "не снято"}
                          className={clsx(
                            "aspect-[4/3] rounded-sm",
                            !f && "bg-slate-elevated/30",
                            f?.accepted && "bg-bone/80 hover:bg-bone",
                            f && !f.accepted && "border border-dashed border-fog hover:border-bone",
                            selectedFrame?.frame_id === f?.frame_id && f && "ring-2 ring-voltage-blue",
                          )}
                        />
                      );
                    })}
                  </div>
                  <div className="mt-3 flex gap-4 text-[11px] text-smoke">
                    <span className="flex items-center gap-1.5"><i className="inline-block h-2.5 w-3.5 rounded-sm bg-bone/80" />принято</span>
                    <span className="flex items-center gap-1.5"><i className="inline-block h-2.5 w-3.5 rounded-sm border border-dashed border-fog" />отбраковано</span>
                    <span className="flex items-center gap-1.5"><i className="inline-block h-2.5 w-3.5 rounded-sm bg-slate-elevated/30" />не снято</span>
                  </div>
                </div>
                <div>
                  <Label>Поле</Label>
                  {selectedFrame ? (
                    <div className="mt-2 space-y-2 text-[12px] text-fog">
                      {preview ? (
                        <img src={preview} alt={`Поле r${selectedFrame.row} c${selectedFrame.col}`}
                          className="w-full rounded-md border border-slate-elevated" />
                      ) : (
                        <Loading label="Кадр" />
                      )}
                      <div className="font-mono text-bone">
                        r{selectedFrame.row} c{selectedFrame.col} · x {selectedFrame.x} · y {selectedFrame.y} · z {selectedFrame.z}
                      </div>
                      <div>резкость {selectedFrame.sharpness}{selectedFrame.accepted ? " · принято" : " · отбраковано"}</div>
                      {selectedFrame.reasons.length > 0 && <div>причины: {selectedFrame.reasons.join(", ")}</div>}
                    </div>
                  ) : (
                    <p className="mt-2 text-[12px] text-smoke">Нажмите на поле на карте.</p>
                  )}
                </div>
              </div>
            )}
          </Card>

          {canUpload && (
            <Card>
              <SectionTitle
                hint={
                  allFields
                    ? "Все принятые поля уходят одним сканом: каждое поле — отдельный кейс, статус скана считается по всем полям"
                    : "Уйдёт только самое резкое принятое поле; остальные останутся на кибердеке"
                }
              >
                Отправить на анализ
              </SectionTitle>
              <label className="mb-3 flex items-center gap-2 text-[12px] text-fog">
                <input type="checkbox" checked={allFields} onChange={(e) => setAllFields(e.target.checked)} />
                Все принятые поля одним сканом
              </label>
              <div className="grid gap-3 sm:grid-cols-3">
                <Field label="Образец" hint="Например LAB-2026-0001">
                  <input className={inputClass} value={sampleId} onChange={(e) => setSampleId(e.target.value)} />
                </Field>
                <Field label="Псевдоним пациента" hint="Без ФИО">
                  <input className={inputClass} value={pseudonym} onChange={(e) => setPseudonym(e.target.value)} />
                </Field>
                <Field label="Микроскоп">
                  <input className={inputClass} value={microscopeId} onChange={(e) => setMicroscopeId(e.target.value)} />
                </Field>
              </div>
              <div className="mt-4 flex items-center gap-3">
                <Button variant="solid" disabled={!sampleId || upload.isPending} onClick={() => upload.mutate()}>
                  Отправить
                </Button>
                {upload.isError && <span className="text-[12px] text-fog">{errorText(upload.error)}</span>}
                {upload.data?.scan_id && (
                  <Link to={`/app/scans/${upload.data.scan_id}`} className="text-[13px] text-voltage-blue hover:underline">
                    Открыть скан {upload.data.scan_id}
                  </Link>
                )}
                {upload.data?.case_id && (
                  <Link to={`/app/cases/${upload.data.case_id}`} className="text-[13px] text-voltage-blue hover:underline">
                    Открыть кейс {upload.data.case_id}
                  </Link>
                )}
              </div>
            </Card>
          )}

          <Card>
            <SectionTitle>Последние сканы</SectionTitle>
            {(scans.data?.length ?? 0) === 0 ? (
              <Empty>Сканов на кибердеке нет</Empty>
            ) : (
              <Table>
                <thead>
                  <tr>
                    <Th>Скан</Th>
                    <Th>Статус</Th>
                    <Th>Полей</Th>
                    <Th>Принято</Th>
                    <Th>Кейс</Th>
                  </tr>
                </thead>
                <tbody>
                  {scans.data!.map((s) => (
                    <tr
                      key={s.scan_id}
                      onClick={() => {
                        setSelectedScan(s.scan_id);
                        setSelectedFrame(null);
                      }}
                      className={clsx("cursor-pointer hover:bg-slate-elevated/40", s.scan_id === shownScanId && "bg-slate-elevated/40")}
                    >
                      <Td className="font-mono text-bone">{s.scan_id}</Td>
                      <Td className="text-fog">{SCAN_STATUS_TEXT[s.status] ?? s.status}</Td>
                      <Td>{s.frames}</Td>
                      <Td>{s.accepted}</Td>
                      <Td>
                        {s.remote_case_id ? (
                          <Link
                            to={s.remote_case_id.startsWith("SCAN-") ? `/app/scans/${s.remote_case_id}` : `/app/cases/${s.remote_case_id}`}
                            className="text-voltage-blue hover:underline"
                          >
                            {s.remote_case_id}
                          </Link>
                        ) : (
                          <span className="text-smoke">—</span>
                        )}
                      </Td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            )}
          </Card>
        </div>
      </div>
    </Page>
  );
}
