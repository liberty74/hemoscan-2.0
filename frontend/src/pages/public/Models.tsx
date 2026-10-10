import { Fragment } from "react";
import { Link } from "react-router-dom";
import cardsJson from "../../lib/modelCards.json";
import { PublicPage, Section, Stat, TILE } from "./PublicPage";

/**
 * Model cards: one passport per registered model, generated from the registry
 * by scripts/build_model_cards.py. A metric never appears without the audit
 * finding that qualifies it, and every card says what the model is not.
 */

interface Metrics {
  kind: "detector" | "classifier" | "outlier" | "smoke";
  split?: string;
  precision?: number;
  recall?: number;
  map50?: number;
  map50_95?: number;
  accuracy?: number | null;
  balanced_accuracy?: number | null;
  macro_f1?: number | null;
  confusion_matrix?: number[][];
  n_test?: number;
  threshold?: number | null;
  calibration_count?: number;
}

interface ModelCard {
  number: number;
  model_id: string;
  stack: "PyTorch" | "Keras";
  architecture: string;
  version: string;
  classes: string[];
  dataset: string | null;
  checkpoint_sha256: string;
  checkpoint_mb: number | null;
  metrics: Metrics;
  limitations: string[];
  audit: { id: string; text: string }[];
  /** Independent tests: patients or a laboratory the model never saw. */
  external?: string[];
  calibration?: { ece: number; coverage: number; singleton_rate: number; n: number };
}

interface Role {
  key: string;
  label: string;
  question: string;
  not_this: string;
  members: ModelCard[];
}

interface AuxiliaryCard {
  key: string;
  label: string;
  question: string;
  not_this: string;
  model_id: string;
  version: string;
  architecture: string;
  source: string;
  license: string;
  weights_sha256: string;
  weights_mb: number | null;
  bank: string;
  enabled: boolean;
  parts: { name: string; on: boolean }[];
  owner_decision: string | null;
  gate: { item: string; what: string; rule: string; result: string }[];
  limitations: string[];
}

const CARDS = cardsJson as unknown as {
  roles: Role[];
  auxiliary?: AuxiliaryCard[];
  models_total: number;
  registry_version: string;
  note: string;
};

const pct = (v?: number | null) => (v == null ? "—" : `${(v * 100).toFixed(1).replace(".", ",")} %`);
const num = (v?: number | null, d = 3) => (v == null ? "—" : v.toFixed(d).replace(".", ","));

function MetricTiles({ m }: { m: Metrics }) {
  const tiles: [string, string][] =
    m.kind === "detector"
      ? [["Precision", pct(m.precision)], ["Recall", pct(m.recall)], ["mAP50", pct(m.map50)], ["mAP50–95", pct(m.map50_95)]]
      : m.kind === "classifier"
        ? [
            ["Macro-F1", pct(m.macro_f1)],
            ["Точность", pct(m.accuracy)],
            ...(m.balanced_accuracy != null ? ([["Сбаланс. точность", pct(m.balanced_accuracy)]] as [string, string][]) : []),
            ["Тест", `${m.n_test} изобр.`],
          ]
        : m.kind === "outlier"
          ? [["Порог MSE", num(m.threshold, 5)], ["Эталонов", String(m.calibration_count ?? "—")]]
          : [["Проверка", "smoke-тест экспорта"]];
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
      {tiles.map(([k, v]) => (
        <div
          key={k}
          className={`rounded-lg border border-white/[0.06] bg-white/[0.03] px-3 py-2.5 ${tiles.length === 1 ? "col-span-full" : ""}`}
        >
          <div className="text-[10.5px] uppercase tracking-[0.08em] text-smoke">{k}</div>
          <div className="mt-1 font-mono text-[15px] tabular-nums text-bone">{v}</div>
        </div>
      ))}
    </div>
  );
}

function Confusion({ cm, classes }: { cm: number[][]; classes: string[] }) {
  const max = Math.max(1, ...cm.flat());
  return (
    <div className="mt-4">
      <div className="text-[11px] text-smoke">Матрица ошибок (строки — истинный класс, столбцы — ответ модели)</div>
      <div className="mt-2 inline-grid gap-[3px]" style={{ gridTemplateColumns: `auto repeat(${cm.length}, minmax(34px, 1fr))` }}>
        <span />
        {classes.map((c) => (
          <span key={c} className="truncate px-1 text-center text-[10px] text-smoke" title={c}>
            {c.slice(0, 5)}
          </span>
        ))}
        {cm.map((row, i) => (
          <Fragment key={i}>
            <span className="truncate pr-2 text-right text-[10px] text-smoke" title={classes[i]}>
              {classes[i]?.slice(0, 7)}
            </span>
            {row.map((v, j) => (
              <span
                key={`${i}-${j}`}
                className="rounded-[4px] px-1 py-1 text-center font-mono text-[10.5px] tabular-nums"
                style={{
                  background: i === j ? `rgba(245,241,236,${0.08 + 0.5 * (v / max)})` : v ? `rgba(229,72,93,${0.15 + 0.6 * (v / max)})` : "rgba(255,255,255,0.03)",
                  color: i === j && v / max > 0.5 ? "#141414" : undefined,
                }}
              >
                {v}
              </span>
            ))}
          </Fragment>
        ))}
      </div>
    </div>
  );
}

function ModelPassport({ card }: { card: ModelCard }) {
  return (
    <article className={`${TILE} flex flex-col p-5 sm:p-6`}>
      <header className="flex flex-wrap items-baseline justify-between gap-2">
        <div className="flex items-baseline gap-3">
          <span className="font-mono text-[13px] text-smoke">№{card.number}</span>
          <span className="text-[16px] text-bone">{card.stack}</span>
        </div>
        <span className="rounded-full border border-white/[0.1] px-2.5 py-0.5 text-[11.5px] text-fog">{card.architecture}</span>
      </header>
      <p className="mt-1.5 text-[12px] text-smoke">
        Данные: {card.dataset ?? "—"} · оценка: {card.metrics.split ?? "—"}
      </p>

      <div className="mt-4">
        <MetricTiles m={card.metrics} />
      </div>
      {card.metrics.confusion_matrix && card.classes.length === card.metrics.confusion_matrix.length && (
        <Confusion cm={card.metrics.confusion_matrix} classes={card.classes} />
      )}

      {card.calibration && (
        <div className="mt-4 rounded-lg border border-white/[0.06] px-3.5 py-3 text-[12.5px] text-fog">
          <span className="text-bone">Калибровка (Trust Layer):</span> ECE {num(card.calibration.ece)} · покрытие 95 %-множеств{" "}
          {pct(card.calibration.coverage)} · однозначных ответов {pct(card.calibration.singleton_rate)}.{" "}
          <Link to="/validation#trust" className="text-bone underline decoration-white/30 underline-offset-2 hover:decoration-white">
            Подробнее
          </Link>
        </div>
      )}

      {(card.external?.length ?? 0) > 0 && (
        <div className="mt-4 rounded-lg border border-white/[0.06] px-3.5 py-3 text-[12.5px] leading-relaxed text-fog">
          <span className="text-bone">Независимая проверка:</span>
          {card.external!.map((line) => (
            <p key={line} className="mt-1">{line}</p>
          ))}
        </div>
      )}

      {card.audit.length > 0 && (
        <ul className="mt-4 space-y-2">
          {card.audit.map((a) => (
            <li key={a.text} className="rounded-lg border border-consensus-yellow/30 bg-consensus-yellow/[0.06] px-3.5 py-2.5 text-[12.5px] leading-relaxed text-fog">
              <span className="mr-1.5 font-mono text-[11px] text-consensus-yellow">{a.id !== "—" ? `аудит ${a.id}` : "аудит"}</span>
              {a.text}
            </li>
          ))}
        </ul>
      )}

      {card.limitations.length > 0 && (
        <ul className="mt-3 space-y-1 text-[12px] leading-relaxed text-smoke">
          {card.limitations.map((l) => (
            <li key={l}>— {l}</li>
          ))}
        </ul>
      )}

      <footer className="mt-auto pt-4 font-mono text-[10.5px] text-smoke">
        {card.model_id} · v{card.version} · sha256 {card.checkpoint_sha256.slice(0, 12)}…
        {card.checkpoint_mb != null && ` · ${card.checkpoint_mb.toString().replace(".", ",")} МБ`}
      </footer>
    </article>
  );
}

/** HemoAtlas: a reference comparison beside the 14 voting models, never a vote itself. */
function AuxiliaryPassport({ card }: { card: AuxiliaryCard }) {
  return (
    <article className={`${TILE} flex flex-col p-5 sm:p-6`}>
      <header className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-[16px] text-bone">{card.label}</span>
        <span className="rounded-full border border-white/[0.1] px-2.5 py-0.5 text-[11.5px] text-fog">{card.architecture}</span>
      </header>
      <p className="mt-1.5 text-[12px] text-smoke">
        {card.source} · лицензия {card.license} · банк: {card.bank}
      </p>
      <ul className="mt-4 space-y-1.5 text-[12.5px] text-fog">
        {card.parts.map((part) => (
          <li key={part.name}>
            <span className={part.on ? "text-bone" : "text-smoke"}>{part.on ? "включено" : "выключено"}</span> — {part.name}
          </li>
        ))}
      </ul>
      {card.owner_decision && (
        <p className="mt-3 rounded-lg border border-consensus-yellow/30 bg-consensus-yellow/[0.06] px-3.5 py-2.5 text-[12.5px] leading-relaxed text-fog">
          <span className="mr-1.5 font-mono text-[11px] text-consensus-yellow">решение владельца</span>
          {card.owner_decision}
        </p>
      )}
      <table className="mt-4 w-full text-left text-[12px]">
        <thead>
          <tr className="text-smoke">
            <th className="py-1 pr-2 font-normal">Пункт</th>
            <th className="py-1 pr-2 font-normal">Что проверялось</th>
            <th className="py-1 pr-2 font-normal">Порог</th>
            <th className="py-1 font-normal">Результат</th>
          </tr>
        </thead>
        <tbody>
          {card.gate.map((row) => (
            <tr key={`${row.item}-${row.what}`} className="border-t border-white/[0.06] text-fog">
              <td className="py-1 pr-2 font-mono text-smoke">{row.item}</td>
              <td className="py-1 pr-2">{row.what}</td>
              <td className="py-1 pr-2 font-mono">{row.rule}</td>
              <td className="py-1 font-mono text-bone">{row.result}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <ul className="mt-3 space-y-1 text-[12px] leading-relaxed text-smoke">
        {card.limitations.map((l) => (
          <li key={l}>— {l}</li>
        ))}
      </ul>
      <footer className="mt-auto pt-4 font-mono text-[10.5px] text-smoke">
        {card.model_id} · v{card.version} · sha256 {card.weights_sha256.slice(0, 12)}…
        {card.weights_mb != null && ` · ${card.weights_mb.toString().replace(".", ",")} МБ`}
      </footer>
    </article>
  );
}

export function Models() {
  return (
    <PublicPage
      eyebrow="Модели"
      title={<>Паспорт у каждой из {CARDS.models_total} моделей.</>}
      lede={
        <>
          Что модель делает, на чём обучена, как проверена и где её цифрам нельзя доверять. Паспорта собраны из
          реестра моделей с хэшами чекпойнтов, поэтому здесь описаны ровно те веса, что работают в продукте.{" "}
          {CARDS.note}
        </>
      }
    >
      <div className="mb-7 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat value={String(CARDS.models_total)} label="моделей в реестре, у каждой SHA-256 чекпойнта" />
        <Stat value="2" label="независимых стека: PyTorch №0–6 и Keras №8–14" />
        <Stat value={String(CARDS.roles.length)} label="задач: у каждой по модели в каждом стеке" />
        <Stat value="0" label="моделей с установленной клинической валидацией — честно" />
      </div>

      {CARDS.roles.map((role) => (
        <Section key={role.key} id={role.key} title={role.label} hint={`${role.question} ${role.not_this}`}>
          <div className="grid gap-4 lg:grid-cols-2">
            {role.members.map((m) => (
              <ModelPassport key={m.number} card={m} />
            ))}
          </div>
        </Section>
      ))}

      {(CARDS.auxiliary ?? []).map((card) => (
        <Section key={card.key} id={card.key} title={card.label} hint={`${card.question} ${card.not_this}`}>
          <AuxiliaryPassport card={card} />
        </Section>
      ))}
    </PublicPage>
  );
}
