import {
  Card,
  PublicPage,
  Section,
  Stat,
  StepCard,
  TableFrame,
  TILE,
} from "./PublicPage";

/**
 * The platform page.
 *
 * Every model number, framework and role here is read from
 * `configs/model_registry.json` and `docs/product/intended_use.md` §5 — not
 * written for effect. A marketing page that drifts from the registry is how a
 * laboratory ends up believing a capability the system does not have.
 */

/** Seven analytical roles, each realised twice. Mirrors intended_use.md §5. */
const ROLES = [
  {
    role: "Детекция клеток",
    pt: "№0 · YOLOv8",
    keras: "№8 · YOLO SavedModel",
    output: "bbox, класс, confidence, кроп",
  },
  {
    role: "Серповидная форма RBC",
    pt: "№1 · MobileNetV3-Small",
    keras: "№9 · MobileNetV3-Large",
    output: "P(sickle), модельный кандидат",
  },
  {
    role: "Овальная форма RBC",
    pt: "№2 · MobileNetV3-Small",
    keras: "№10 · MobileNetV3-Large",
    output: "P(oval), модельный кандидат",
  },
  {
    role: "Анемический image-pattern",
    pt: "№3 · MobileNetV3-Small",
    keras: "№11 · MobileNetV3-Small",
    output: "P(Anemic), доля патчей",
  },
  {
    role: "Бласт-подобная клетка WBC (ALL-like сигнал)",
    pt: "№4 · MobileNetV3-Small",
    keras: "№12 · MobileNetV3-Large",
    output: "P(ALL-like), review / red gate",
  },
  {
    role: "Лейкоцитарная формула",
    pt: "№5 · MobileNetV3-Small",
    keras: "№13 · MobileNetV3-Large",
    output: "5 субпопуляций, знаменатель",
  },
  {
    role: "Аномалия тромбоцитов",
    pt: "№6 · Autoencoder",
    keras: "№14 · Autoencoder",
    output: "reconstruction MSE, порог",
  },
];

const PIPELINE = [
  {
    step: "Приём",
    body: "Снимок приходит из формы загрузки, из watch-folder микроскопа или через API. Идентификаторы проверяются до того, как занят GPU: неверный номер образца отклоняется за две секунды, а не после двадцати секунд инференса.",
  },
  {
    step: "PyTorch Brain · cuda:0",
    body: "Модели №0–№6 отрабатывают на GPU и формируют собственный Brain Report: вероятности, координаты, пороги, оценку достаточности материала и предложенный цвет.",
  },
  {
    step: "Keras Brain · CPU",
    body: "После освобождения GPU тот же вход проходят модели №8–№14. Последовательное выполнение позволяет держать оба стека на одной машине с 4 ГБ VRAM без конкуренции за память.",
  },
  {
    step: "Consensus Engine",
    body: "Детерминированный модуль сопоставляет клетки по IoU, сравнивает классы и пороги и формирует единственный итоговый Green / Yellow / Red. Ни одна LLM в этом не участвует.",
  },
  {
    step: "Case Bundle",
    body: "Результат запечатывается в неизменяемую ревизию с SHA-256: снимок, кропы, каждый score, каждый порог, версии моделей и причины статуса. Именно этот документ читают все следующие слои.",
  },
  {
    step: "Виртуальный консилиум",
    body: "Шесть агентов-специалистов объясняют запечатанные доказательства. У них нет инструментов и нет доступа к бандлу: каждый видит только заранее посчитанный срез таблицы фактов.",
  },
  {
    step: "Врач",
    body: "Command Center показывает цепочку от вывода до пикселя. Решение принимает человек; Red-кейс нельзя закрыть без явного решения и указания причины.",
  },
];

const STACK = [
  { group: "ML", items: "PyTorch · TensorFlow/Keras · Ultralytics YOLO · OpenCV" },
  { group: "Backend", items: "Python · FastAPI · SQLAlchemy · Alembic · Pydantic" },
  { group: "Данные", items: "PostgreSQL · Redis · MinIO (S3-совместимое)" },
  { group: "Frontend", items: "React · TypeScript · Vite · Tailwind · Recharts" },
  { group: "LLM", items: "Ollama · OpenAI · Google · Anthropic — сменой одной строки" },
  { group: "Инфраструктура", items: "Docker Compose · отдельный GPU-worker · watch-folder" },
];

export function Platform() {
  return (
    <PublicPage
      eyebrow="Платформа"
      title={<>Четырнадцать моделей. Один детерминированный вердикт.</>}
      lede={
        <>
          Семь аналитических ролей, реализованных дважды — в двух независимых
          runtime-стеках. Каждый мазок проходит оба. Итоговый цвет формирует не
          нейросеть, а детерминированный движок, правила которого можно
          прочитать и воспроизвести.
        </>
      }
    >
      <Section title="Что происходит с одним мазком">
        <ol className="grid gap-3">
          {PIPELINE.map((item, index) => (
            <li key={item.step}>
              <StepCard index={index + 1} title={item.step}>
                {item.body}
              </StepCard>
            </li>
          ))}
        </ol>
      </Section>

      <Section
        title="Семь ролей, два стека"
        hint="Оба стека обязательны для каждого кейса. Ни один из них не является главным, резервным или теневым. Их совпадение — техническое подтверждение между фреймворками, а не независимое клиническое подтверждение: часть пар обучалась на связанных данных, а Keras-детектор №8 экспортирован из PyTorch-детектора №0."
      >
        <TableFrame>
          <table className="w-full min-w-[720px] border-collapse text-left">
            <thead>
              <tr className="border-b border-white/[0.12]">
                {["Аналитическая роль", "PyTorch Brain", "Keras Brain", "Что видит врач"].map(
                  (head) => (
                    <th
                      key={head}
                      className="py-3 pr-6 text-[11px] font-medium uppercase tracking-[0.12em] text-smoke"
                    >
                      {head}
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {ROLES.map((row) => (
                <tr key={row.role} className="border-b border-white/[0.06]">
                  <td className="py-4 pr-6 text-[13px] text-bone">{row.role}</td>
                  <td className="py-4 pr-6 font-mono text-[12px] text-fog">{row.pt}</td>
                  <td className="py-4 pr-6 font-mono text-[12px] text-fog">{row.keras}</td>
                  <td className="py-4 pr-6 text-[12px] text-smoke">{row.output}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableFrame>
      </Section>

      <Section
        title="Правила консенсуса"
        hint="Это не эвристики и не настройка. Правила зафиксированы в коде и покрыты тестами, которые не дадут их ослабить незаметно."
      >
        <div className="grid gap-4 md:grid-cols-2">
          <Card>
            <div className="text-[13px] leading-relaxed text-bone">
              Любой валидный <span className="font-mono">Red</span> остаётся{" "}
              <span className="font-mono">Red</span>.
            </div>
            <p className="mt-3 text-[13px] leading-relaxed text-fog">
              Второй стек, LLM-агент, оркестратор или текст пользователя не могут
              наложить veto на критический сигнал. Права «изменить статус» не
              существует ни у одной роли, включая администратора.
            </p>
          </Card>
          <Card>
            <div className="text-[13px] leading-relaxed text-bone">
              <span className="font-mono">Green</span> — только при полном согласии.
            </div>
            <p className="mt-3 text-[13px] leading-relaxed text-fog">
              Оба стека завершились, материала достаточно, оба результата Green и
              нет существенного технического расхождения. Иначе — минимум Yellow.
            </p>
          </Card>
          <Card>
            <div className="text-[13px] leading-relaxed text-bone">
              Расхождение и отказ — это Yellow, а не тишина.
            </div>
            <p className="mt-3 text-[13px] leading-relaxed text-fog">
              Если стеки не согласны или один упал, кейс уходит в ручную проверку
              с пометкой. Валидный Red при отказе второго стека сохраняется как
              <span className="font-mono"> Red / degraded consensus</span>.
            </p>
          </Card>
          <Card>
            <div className="text-[13px] leading-relaxed text-bone">
              Вероятности не усредняются.
            </div>
            <p className="mt-3 text-[13px] leading-relaxed text-fog">
              MSE двух автоэнкодеров не сравниваются как значения одной шкалы, а
              P(ALL-like) двух стеков не складываются в «среднюю уверенность».
              Разные модели — разные шкалы.
            </p>
          </Card>
        </div>
      </Section>

      <Section
        title="Цепочка доказательств"
        hint="Врач всегда может пройти путь от текста до пикселя. Если ссылка на доказательство оборвана, вывод не показывается как надёжный."
      >
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-3 font-mono text-[12px] text-fog">
          {[
            "Итоговый статус",
            "причина",
            "правило консенсуса",
            "модельный score",
            "порог и версия модели",
            "кроп клетки",
            "bbox на мазке",
          ].map((node, index, all) => (
            <span key={node} className="flex items-center gap-2.5">
              <span className={`${TILE} px-3.5 py-2 text-bone`}>{node}</span>
              {index < all.length - 1 && <span className="text-smoke">→</span>}
            </span>
          ))}
        </div>
      </Section>

      <Section title="Технологический стек">
        <div className="grid gap-3 md:grid-cols-2">
          {STACK.map((row) => (
            <div key={row.group} className={`${TILE} p-5`}>
              <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-smoke">
                {row.group}
              </div>
              <div className="mt-2 text-[14px] leading-relaxed text-bone">{row.items}</div>
            </div>
          ))}
        </div>
      </Section>

      <Section title="Масштаб системы">
        <div className="grid gap-8 sm:grid-cols-2 lg:grid-cols-4">
          <Stat value="14" label="обученных моделей в двух зеркальных стеках" />
          <Stat value="7" label="аналитических ролей, каждая реализована дважды" />
          <Stat value="6" label="агентов виртуального консилиума без права менять статус" />
          <Stat value="333" label="автоматических теста в CI-наборе бэкенда" />
        </div>
      </Section>
    </PublicPage>
  );
}

export default Platform;
