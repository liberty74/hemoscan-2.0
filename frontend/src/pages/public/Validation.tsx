import { useEffect } from "react";
import { useLocation } from "react-router-dom";
import { TrustPlayground } from "../../components/trust/TrustPlayground";
import { ReliabilityDiagram } from "../../components/trust/TrustViews";
import { DEFAULT_ALPHA, levelPercent, TRUST } from "../../lib/trust";
import { Card, PublicPage, Section, StepCard, TableFrame, TILE } from "./PublicPage";

/**
 * The validation page.
 *
 * Every figure is copied from `configs/model_registry.json`, including the
 * weak ones. That is deliberate. A laboratory deciding on a pilot will read a
 * page that hides the Keras leukaemia F1 or the 38-crop platelet calibration
 * as marketing, and will be right to. Showing them is what makes the strong
 * numbers worth believing — and `clinical_validation: not_established` is
 * true of all fourteen models, so it is stated first and without hedging.
 */

/** HemoScan 2.0 checks. Reproducible: scripts/validate_live.py, npm test, pytest. */
const V2_CHECKS = [
  {
    value: "2,3 %",
    title: "LIVE: медианная ошибка скорости",
    body: "80 синтетических видео капилляра (5 скоростей × 4 уровня шума × дрожание камеры × 2 сида). Все 80 — в пределах 10 %; светлые разрывы посчитаны с точностью ±1 в 100 % прогонов.",
    limit: "Синтетика: реальные пальцы, оптика и клинический смысл этой проверкой не покрыты.",
  },
  {
    value: "112 / 112",
    title: "Quality Gate: браузер = сервер",
    body: "Вердикт, балл, зона мазка и каждая метрика совпадают у браузерной и серверной реализаций на процедурно сгенерированных кадрах.",
    limit: "Пороги откалиброваны на домене BCCD; новой камере нужна своя калибровочная серия.",
  },
  {
    value: "33 / 33",
    title: "Precision Engine: эталонные значения",
    body: "Интервалы Клоппера–Пирсона, Уилсона и Гарвуда совпадают с табличными значениями в Python и TypeScript.",
    limit: "Интервал описывает только выборочную погрешность, не ошибки классификатора.",
  },
];

const METRICS = [
  {
    role: "Серповидные RBC",
    pt: "macro-F1 0.998",
    keras: "macro-F1 0.985",
    note: "Sens 1.00 / Spec 0.999 (PyTorch), тестовая выборка 1289 кропов",
  },
  {
    role: "Овалоциты",
    pt: "macro-F1 1.000",
    keras: "macro-F1 1.000",
    note: "Выборка 332 кропа — мала; результат требует проверки на внешних данных",
  },
  {
    role: "Анемический паттерн",
    pt: "macro-F1 0.845",
    keras: "macro-F1 0.678",
    note: "Sens 0.73 (PyTorch) / 0.56 (Keras) — стеки существенно расходятся",
  },
  {
    role: "ALL-like сигнал",
    pt: "macro-F1 0.883",
    keras: "macro-F1 0.726",
    note: "Sens 0.95 / Spec 0.81 (PyTorch); Keras заметно слабее",
  },
  {
    role: "Лейкоцитарная формула",
    pt: "macro-F1 0.976",
    keras: "macro-F1 0.920",
    note: "5 классов; базофилы у Keras precision 0.62 при малой поддержке",
  },
  {
    role: "Аномалия тромбоцитов",
    pt: "порог p99",
    keras: "порог p99",
    note: "Ground truth аномалий отсутствует; sens/spec посчитать невозможно",
  },
];

const GAPS = [
  {
    title: "Клиническая валидация не установлена",
    body: "Ни для одной из четырнадцати моделей. В реестре у каждой стоит clinical_validation: not_established. Приведённые метрики — это офлайн-качество на технических выборках, а не доказательство клинической пользы, безопасности или применимости к конкретной популяции.",
  },
  {
    title: "Детекторы без независимых метрик",
    body: "У YOLO-детектора №0 нет метрик на независимом тесте, а Keras-детектор №8 прошёл только smoke-тест экспорта: численная эквивалентность источнику не подтверждена. Это значит, что согласие детекторов пока нельзя трактовать как взаимную проверку.",
  },
  {
    title: "Автоэнкодер тромбоцитов откалиброван на 38 кропах",
    body: "Порог p99 оценён на той же малой валидационной выборке, которая отбирала чекпойнт. При 38 объектах p99 статистически неустойчив. До развёртывания нужна отдельная когорта калибровки с группировкой по источнику.",
  },
  {
    title: "Twin Brain — не два независимых эксперта",
    body: "Часть пар моделей обучалась на связанных или общих датасетах, а Keras-детектор экспортирован из PyTorch-детектора. Совпадение стеков даёт cross-framework техническое подтверждение и не является независимым клиническим подтверждением.",
  },
  {
    title: "Нет валидации по подгруппам и оборудованию",
    body: "Не подтверждена применимость к произвольному микроскопу, окраске, увеличению, а также к детским, редким или специфическим популяциям. Каждый такой контур требует отдельной проверки.",
  },
];

const PLAN = [
  "Разбиение данных по пациенту и источнику, с дедупликацией и защитой от утечки между train/val/test.",
  "Отдельные метрики для каждого стека — усреднённая по стекам цифра скрывает именно то расхождение, ради которого стеков два.",
  "Paired disagreement metrics: где и почему стеки расходятся на одних и тех же кропах.",
  "Калибровка порогов на отдельной когорте, не участвовавшей в отборе чекпойнта.",
  "Разбор ошибок: полные списки false positive и false negative, особенно для ALL-like сигнала.",
  "Валидация по подгруппам: микроскоп, окраска, увеличение, популяция.",
  "Проспективное сравнение с ручной микроскопией на пилотной площадке.",
];

export function Validation() {
  const { hash } = useLocation();
  useEffect(() => {
    if (hash) document.getElementById(hash.slice(1))?.scrollIntoView({ block: "start" });
  }, [hash]);
  return (
    <PublicPage
      eyebrow="Валидация"
      title={<>Числа целиком, включая неудобные.</>}
      lede={
        <>
          Ниже — офлайн-метрики всех моделей из реестра, слабые вместе с
          сильными, и полный список того, что ещё не проверено. Клиническая
          валидация не установлена ни для одной из четырнадцати моделей.
        </>
      }
    >
      <Section title="Статус: Research MVP">
        <Card>
          <p className="text-[15px] leading-relaxed text-bone">
            HemoScan находится на стадии исследовательского MVP. Система не
            является медицинским изделием, не прошла клиническую валидацию и не
            может использоваться как единственное основание медицинского
            решения.
          </p>
          <p className="mt-4 text-[14px] leading-relaxed text-fog">
            Приведённые метрики получены на технических тестовых выборках и
            описывают поведение моделей на данных, сопоставимых с обучающими.
            Они не переносятся автоматически на другой микроскоп, другую окраску
            или другую популяцию пациентов.
          </p>
        </Card>
      </Section>

      <Section
        title="Офлайн-метрики по ролям"
        hint="Метрики считаются отдельно для каждого стека. Усреднение по стекам скрыло бы ровно то расхождение, ради обнаружения которого стеков два."
      >
        <TableFrame>
          <table className="w-full min-w-[760px] border-collapse text-left">
            <thead>
              <tr className="border-b border-white/[0.12]">
                {["Роль", "PyTorch", "Keras", "Замечание"].map((head) => (
                  <th
                    key={head}
                    className="py-3 pr-6 text-[11px] font-medium uppercase tracking-[0.12em] text-smoke"
                  >
                    {head}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {METRICS.map((row) => (
                <tr key={row.role} className="border-b border-white/[0.06] align-top">
                  <td className="py-4 pr-6 text-[13px] text-bone">{row.role}</td>
                  <td className="py-4 pr-6 font-mono text-[12px] text-fog">{row.pt}</td>
                  <td className="py-4 pr-6 font-mono text-[12px] text-fog">{row.keras}</td>
                  <td className="py-4 pr-6 text-[12px] leading-relaxed text-smoke">
                    {row.note}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableFrame>
        <p className="mt-6 max-w-[74ch] text-[13px] leading-relaxed text-smoke">
          Обратите внимание на строки с расхождением стеков. Именно они —
          причина, по которой итоговый статус при несогласии становится Yellow и
          уходит в ручную проверку, а не усредняется в «умеренную уверенность».
        </p>
      </Section>

      <Section
        title="HemoScan 2.0: как проверены новые модули"
        hint="Новые модули проверены на данных с известным правильным ответом. Это доказывает метод, а не клиническую пользу — ниже сказано, чего такая проверка не покрывает."
      >
        <div className="grid gap-4 md:grid-cols-3">
          {V2_CHECKS.map((item) => (
            <Card key={item.title}>
              <div className="font-mono text-[26px] tabular-nums text-bone">{item.value}</div>
              <h3 className="mt-2 text-[14px] text-bone">{item.title}</h3>
              <p className="mt-2 text-[13px] leading-relaxed text-fog">{item.body}</p>
              <p className="mt-3 text-[12px] leading-relaxed text-smoke">{item.limit}</p>
            </Card>
          ))}
        </div>
      </Section>

      <Section
        id="trust"
        title="Слой доверия: насколько можно верить вероятностям"
        hint="Две проверки на отложенных тестовых предсказаниях Keras-стека — тех самых чекпойнтов, что работают в продукте (сверено по SHA-256). Калибровка: если модель говорит 0,9, права ли она в 90 % случаев. Конформные множества: для каждой клетки — набор классов, который содержит правильный с вероятностью не ниже заявленной, отдельно для каждого класса."
      >
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {Object.entries(TRUST.models).map(([role, model]) => {
            const level = model.conformal[DEFAULT_ALPHA];
            const worst = Object.entries(level.class_coverage).sort((a, b) => a[1] - b[1])[0];
            const pct = (v: number) => `${(v * 100).toFixed(1).replace(".", ",")} %`;
            return (
              <Card key={role}>
                <div className="flex items-baseline justify-between gap-3">
                  <h3 className="text-[15px] text-bone">{model.label}</h3>
                  <span className="font-mono text-[11px] text-smoke">#{model.model_number}</span>
                </div>
                <p className="mt-1 text-[12px] text-smoke">
                  {model.unit} · {model.n_total} тестовых изображений
                </p>
                <div className="mt-4">
                  <ReliabilityDiagram model={model} />
                </div>
                <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3 text-[12px]">
                  <div>
                    <dt className="text-smoke">Точность</dt>
                    <dd className="font-mono text-bone">{pct(model.accuracy)}</dd>
                  </div>
                  <div>
                    <dt className="text-smoke">ECE</dt>
                    <dd className="font-mono text-bone">{model.reliability.ece.toFixed(3).replace(".", ",")}</dd>
                  </div>
                  <div>
                    <dt className="text-smoke">Покрытие {levelPercent(DEFAULT_ALPHA)}</dt>
                    <dd className="font-mono text-bone">{pct(level.repeated_split_coverage_mean)}</dd>
                  </div>
                  <div>
                    <dt className="text-smoke">Однозначных ответов</dt>
                    <dd className="font-mono text-bone">{pct(level.singleton_rate)}</dd>
                  </div>
                  {worst && (
                    <div className="col-span-2">
                      <dt className="text-smoke">Худший класс по покрытию</dt>
                      <dd className="font-mono text-bone">
                        {worst[0]} · {pct(worst[1])}
                      </dd>
                    </div>
                  )}
                </dl>
                {model.temperature.value !== null && model.temperature.ece_after !== null && (
                  <p className="mt-3 text-[12px] leading-relaxed text-smoke">
                    Температурное шкалирование (T = {String(model.temperature.value).replace(".", ",")}){" "}
                    {model.temperature.ece_after < model.reliability.ece
                      ? `снижает ECE до ${model.temperature.ece_after.toFixed(3).replace(".", ",")}`
                      : `не улучшает ECE (${model.temperature.ece_after.toFixed(3).replace(".", ",")})`}
                    . Измерено, в продукте не применяется.
                  </p>
                )}
                {level.pooled_classes.length > 0 && (
                  <p className="mt-3 text-[12px] leading-relaxed text-smoke">
                    Для класса {level.pooled_classes.join(", ")} мало калибровочных клеток: использован общий порог,
                    гарантия по этому классу не заявляется.
                  </p>
                )}
              </Card>
            );
          })}
        </div>

        <div className="mt-6">
          <TrustPlayground />
        </div>

        <div className="mt-8 grid gap-6 md:grid-cols-2">
          <div>
            <h3 className="text-[14px] text-bone">Как читать</h3>
            <ul className="mt-3 space-y-2 text-[13px] leading-relaxed text-fog">
              <li>
                На диаграмме столбец — доля верных ответов в корзине уверенности, белая черта — средняя уверенность.
                У откалиброванной модели они совпадают и лежат на диагонали.
              </li>
              <li>
                Множество из одного класса — модель уверена на уровне {levelPercent(DEFAULT_ALPHA)}. Два и больше —
                модель не может выбрать, и клетке нужна оценка врача. В карточке кейса это видно у каждой клетки.
              </li>
              <li>
                Покрытие — среднее по {TRUST.models[Object.keys(TRUST.models)[0]].conformal[DEFAULT_ALPHA].repeated_splits}{" "}
                случайным разбиениям на калибровку и проверку: гарантия формулируется именно как среднее.
              </li>
            </ul>
          </div>
          <div>
            <h3 className="text-[14px] text-bone">Ограничения</h3>
            <ul className="mt-3 space-y-2 text-[13px] leading-relaxed text-smoke">
              {TRUST.limitations.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </div>
        </div>
      </Section>

      <Section
        title="Чего мы пока не знаем"
        hint="Этот раздел важнее предыдущего. Метрику легко показать; ограничение легко умолчать."
      >
        <div className="grid gap-4 md:grid-cols-2">
          {GAPS.map((gap) => (
            <Card key={gap.title}>
              <h3 className="text-[14px] text-bone">{gap.title}</h3>
              <p className="mt-3 text-[13px] leading-relaxed text-fog">{gap.body}</p>
            </Card>
          ))}
        </div>
      </Section>

      <Section
        title="План валидации"
        hint="Порядок работ, зафиксированный в docs/ml/validation_plan.md. До прохождения этих шагов любые клинические утверждения преждевременны."
      >
        <ol className="grid gap-3">
          {PLAN.map((item, index) => (
            <li key={item}>
              <StepCard index={index + 1}>{item}</StepCard>
            </li>
          ))}
        </ol>
      </Section>

      <Section
        title="Управление изменениями моделей"
        hint="Исправление врача никогда не переобучает production-модель. Между кликом и релизом стоит управляемый процесс."
      >
        <div className="flex flex-wrap items-center gap-x-3 gap-y-3 text-[12px]">
          {[
            "Исправление врача",
            "очередь Active Learning",
            "проверка старшим экспертом",
            "версия Golden Dataset",
            "офлайн-обучение кандидата",
            "независимый тест",
            "shadow mode",
            "одобрение релиза",
          ].map((node, index, all) => (
            <span key={node} className="flex items-center gap-2.5">
              <span className={`${TILE} px-3.5 py-2 text-bone`}>{node}</span>
              {index < all.length - 1 && <span className="text-smoke">→</span>}
            </span>
          ))}
        </div>
        <p className="mt-6 max-w-[74ch] text-[13px] leading-relaxed text-fog">
          Ни один из этих переходов не меняет живой реестр моделей
          автоматически. Даже одобренный релиз — это только зафиксированное
          разрешение на отдельную контролируемую процедуру развёртывания.
          Подход опирается на принципы IMDRF Good Machine Learning Practice.
        </p>
      </Section>
    </PublicPage>
  );
}

export default Validation;
