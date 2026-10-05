import { Card, ClaimRow, ItemCard, PublicPage, Section, TILE } from "./PublicPage";

/**
 * The intended-use page.
 *
 * A public rendering of `docs/product/intended_use.md`, which is the source of
 * truth for the architecture, the interface, the tests and any future
 * regulatory work. If a feature contradicts this page, the feature does not
 * ship until the document is formally revised — so this page has to say
 * exactly what the document says, and no more.
 */

const STAGES = [
  {
    stage: "Research MVP",
    now: true,
    purpose: "Исследование, демонстрация, техническая и модельная валидация",
    allowed:
      "Анализ обезличенных или разрешённых изображений, генерация доказательного отчёта, сбор экспертной обратной связи",
    forbidden:
      "Диагностика, лечение, автономная сортировка пациентов, использование как единственного основания решения",
  },
  {
    stage: "Pilot CDS",
    now: false,
    purpose: "Ограниченный пилот с лабораторией и врачебным review",
    allowed:
      "Подсветка подозрительных клеток, подготовка рабочего списка и отчёта, измерение влияния на процесс",
    forbidden:
      "Автоматическое закрытие кейса, самостоятельная эскалация пациенту, замена ручной микроскопии",
  },
  {
    stage: "Clinical product",
    now: false,
    purpose: "Продукт с подтверждённым intended use и регуляторной стратегией",
    allowed:
      "Только функции, прошедшие документированную клиническую и техническую валидацию",
    forbidden: "Любые заявления за пределами валидированного intended use",
  },
];

const CAN = [
  "Найти на снимке объекты классов RBC, WBC и Platelets.",
  "Сформировать кропы клеток и связать их с исходным снимком через bbox и глобальный ID.",
  "Показать модельные вероятности и выход каждого применимого классификатора.",
  "Сформировать модельную лейкоцитарную формулу для классифицированных WBC.",
  "Показать anemic, sickle, oval, ALL-like и platelet outlier как модельные сигналы.",
  "Применить заранее заданные пороги и детерминированные правила консенсуса, сформировав статус Green, Yellow или Red.",
  "Сохранить цепочку доказательств: снимок → bbox → кроп → score → порог → Brain Report → правило консенсуса.",
  "Сформировать детальный отчёт для независимой ручной проверки специалистом.",
  "Зафиксировать технические ограничения: мало клеток, плохой кроп, низкая уверенность, расхождение стеков.",
];

const CANNOT = [
  "Устанавливать, подтверждать или исключать диагноз.",
  "Писать «у пациента лейкоз», «у пациента анемия» и аналогичные утверждения.",
  "Назначать лечение, препараты, дозировку или клиническую тактику.",
  "Заменять общий анализ крови, ручную микроскопию, проточную цитометрию или повторный мазок.",
  "Использоваться как единственное основание медицинского решения.",
  "Автоматически сообщать пациенту критический результат.",
  "Автоматически закрывать кейс без участия специалиста.",
  "Трактовать platelet outlier как риск кровотечения, инсульта, инфаркта или агрегации тромбоцитов.",
  "Создавать клинический факт, которого нет во входных данных или утверждённом источнике.",
];

const CLAIMS = [
  { wrong: "Обнаружен лейкоз", right: "Выявлен ALL-like модельный сигнал; требуется ручная морфологическая проверка" },
  { wrong: "Диагностирована анемия", right: "Выявлен анемический image-pattern; требуется сопоставление с ОАК и ручной оценкой" },
  { wrong: "Тромбоциты опасно склеены", right: "Autoencoder отметил outlier по reconstruction MSE; клиническая интерпретация не формируется" },
  { wrong: "В норме", right: "Модели не сформировали тревожный сигнал в пределах текущих порогов и качества входных данных" },
  { wrong: "Гарантированно не бласт", right: "ALL-like порог не достигнут для этой клетки" },
];

export function IntendedUse() {
  return (
    <PublicPage
      eyebrow="Intended Use"
      title={<>Что HemoScan делает и чего не делает.</>}
      lede={
        <>
          Исследовательская система поддержки морфологического анализа
          цифрового изображения периферического мазка крови для лабораторного
          специалиста. Она выделяет клетки, показывает воспроизводимые модельные
          сигналы и их доказательства, формирует отчёт для ручной проверки — и
          не заменяет решение врача.
        </>
      }
    >
      <Section title="Кому предназначена">
        <div className="grid gap-4 md:grid-cols-2">
          <Card>
            <h3 className="text-[14px] text-bone">Целевой пользователь</h3>
            <ul className="mt-3 space-y-2 text-[13px] leading-relaxed text-fog">
              {[
                "Врач-лаборант",
                "Гематолог",
                "Лаборант под надзором врача",
                "Заведующий лабораторией",
                "ML/QA-специалист, работающий с обезличенными данными",
              ].map((item) => (
                <li key={item}>— {item}</li>
              ))}
            </ul>
          </Card>
          <Card>
            <h3 className="text-[14px] text-bone">Не предназначена</h3>
            <p className="mt-3 text-[13px] leading-relaxed text-fog">
              Пациенту, родственнику пациента, для самостоятельной домашней
              интерпретации или любого потребительского использования.
            </p>
            <p className="mt-4 text-[13px] leading-relaxed text-smoke">
              Система работает с цифровым цветным изображением периферического
              мазка. Валидность не заявляется для костного мозга, гистологии,
              проточной цитометрии, мазков иных биоматериалов, а также для
              произвольного микроскопа, окраски или увеличения без отдельной
              проверки.
            </p>
          </Card>
        </div>
      </Section>

      <Section title="Стадии продукта">
        <div className="space-y-4">
          {STAGES.map((stage) => (
            <div
              key={stage.stage}
              className={`${TILE} p-6`}
              style={
                // The current stage is lifted rather than outlined: on a moving
                // background a brighter surface reads faster than a border.
                stage.now
                  ? { background: "rgb(255 255 255 / 0.07)", borderColor: "rgb(255 255 255 / 0.12)" }
                  : undefined
              }
            >
              <div className="flex flex-wrap items-center gap-3">
                <h3 className="text-[15px] text-bone">{stage.stage}</h3>
                {stage.now && (
                  <span className="rounded border border-white/20 bg-white/[0.06] px-2 py-0.5 text-[10px] uppercase tracking-[0.12em] text-bone">
                    текущая стадия
                  </span>
                )}
              </div>
              <p className="mt-2 text-[13px] text-fog">{stage.purpose}</p>
              <div className="mt-5 grid gap-5 md:grid-cols-2">
                <div>
                  <div className="text-[11px] uppercase tracking-[0.12em] text-smoke">
                    Допустимо
                  </div>
                  <p className="mt-1.5 text-[13px] leading-relaxed text-fog">
                    {stage.allowed}
                  </p>
                </div>
                <div>
                  <div className="text-[11px] uppercase tracking-[0.12em] text-smoke">
                    Недопустимо
                  </div>
                  <p className="mt-1.5 text-[13px] leading-relaxed text-smoke">
                    {stage.forbidden}
                  </p>
                </div>
              </div>
            </div>
          ))}
        </div>
      </Section>

      <Section title="Разрешённый результат">
        <ul className="grid gap-3">
          {CAN.map((item) => (
            <li key={item}>
              <ItemCard>{item}</ItemCard>
            </li>
          ))}
        </ul>
      </Section>

      <Section title="Запрещённый результат">
        <ul className="grid gap-3">
          {CANNOT.map((item) => (
            <li key={item}>
              <ItemCard>{item}</ItemCard>
            </li>
          ))}
        </ul>
      </Section>

      <Section
        title="Как система формулирует выводы"
        hint="Левая колонка — формулировки, которые интерфейс не выдаёт никогда. Правая — то, что он говорит вместо них. Запрет проверяется кодом, а не редакторской дисциплиной."
      >
        <div className="grid gap-3">
          {CLAIMS.map((claim) => (
            <ClaimRow key={claim.wrong} wrong={claim.wrong} right={claim.right} />
          ))}
        </div>
      </Section>

      <Section title="Пересмотр документа">
        <Card>
          <p className="text-[14px] leading-relaxed text-fog">
            Этот документ обязателен для всех новых функций. Если функция ему
            противоречит, она не выпускается без формального пересмотра
            intended use. Обязательный пересмотр — до первого внешнего пилота, а
            также при изменении модели, порогов, заявлений интерфейса или
            целевого рынка.
          </p>
          <p className="mt-4 text-[13px] leading-relaxed text-smoke">
            Документ не является юридическим заключением и не заменяет
            консультацию с клиническим, privacy и регуляторным экспертом
            целевого рынка.
          </p>
        </Card>
      </Section>
    </PublicPage>
  );
}

export default IntendedUse;
