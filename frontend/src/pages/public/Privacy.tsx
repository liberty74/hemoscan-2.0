import { Card, PublicPage, Section, TableFrame, TILE } from "./PublicPage";

/**
 * The privacy page.
 *
 * Describes what the system stores and what it structurally cannot store.
 * Deliberately avoids naming a specific legal regime: HemoScan is a Research
 * MVP and the applicable rules depend on the jurisdiction and the deployment,
 * so claiming compliance with a named framework would be a promise nobody has
 * verified. What can be stated honestly is the data model — and it is narrow.
 */

const STORED = [
  { what: "Изображение мазка", why: "Исходное доказательство, к которому привязаны все выводы" },
  { what: "Кропы клеток и патчи", why: "Цепочка доказательств до уровня отдельной клетки" },
  { what: "Псевдоним пациента", why: "Связывает исследования одного пациента между собой" },
  { what: "Номер образца, микроскоп, окраска, увеличение", why: "Контекст исследования и контроль качества оборудования" },
  { what: "Показатели ОАК, если внесены", why: "Контекст для врача; на статус консенсуса не влияют" },
  { what: "Модельные значения, пороги, версии моделей", why: "Воспроизводимость и аудит результата" },
  { what: "Решения врача и причины", why: "Клинический след и материал для Active Learning" },
  { what: "Журнал действий пользователей", why: "Аудит доступа к клиническим данным" },
];

const NEVER = [
  "Имя, фамилия, отчество",
  "Дата рождения",
  "Номер медицинской карты",
  "Адрес, телефон, email пациента",
  "Полис, СНИЛС, документы",
  "Любой прямой идентификатор личности",
];

const RIGHTS = [
  {
    title: "Псевдонимизация — на стороне лаборатории",
    body: "Сопоставление псевдонима с реальным пациентом остаётся во внутренней системе лаборатории и в HemoScan не попадает. Мы физически не можем восстановить личность по данным системы, потому что связующей таблицы у нас нет.",
  },
  {
    title: "Данные не покидают контур без решения",
    body: "Установка разворачивается на инфраструктуре лаборатории. LLM-слой можно запустить полностью локально — тогда наружу не уходит ничего. При использовании внешнего провайдера в модель передаются только агрегированные счётчики и коды причин: ни снимка, ни кропа, ни псевдонима, ни номера образца.",
  },
  {
    title: "Удаление материала",
    body: "Политика хранения позволяет очистить кейс: снимок, кропы и бандл удаляются, а цвет консенсуса и журнал остаются. Факт, что анализ проводился, лаборатория терять не должна — но материал пациента после очистки не хранится.",
  },
  {
    title: "Шифрование и доступ",
    body: "Объектное хранилище шифруется на стороне сервера. Пароли хранятся только в виде хэша Argon2id, коды восстановления — тоже. Доступ к клиническим экранам требует второго фактора для ролей, принимающих решения.",
  },
];

export function Privacy() {
  return (
    <PublicPage
      eyebrow="Приватность"
      title={<>Пациент существует как псевдоним. И только.</>}
      lede={
        <>
          В схеме данных HemoScan нет полей для имени, даты рождения или номера
          карты. Это не настройка приватности, которую можно включить — это
          отсутствие места, куда такие данные можно было бы записать.
        </>
      }
    >
      <Section title="Что система не хранит никогда">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {NEVER.map((item) => (
            <div key={item} className={`${TILE} px-5 py-4 text-[13.5px] text-bone`}>
              {item}
            </div>
          ))}
        </div>
        <p className="mt-6 max-w-[74ch] text-[13px] leading-relaxed text-fog">
          Псевдоним проверяется на входе регулярным выражением: попытка ввести
          фамилию вместо кода отклоняется и формой загрузки, и импортом CSV
          одинаково. Это одна и та же проверка — импорт не является обходным
          путём в базу.
        </p>
      </Section>

      <Section title="Что система хранит и зачем">
        <TableFrame>
          <table className="w-full min-w-[640px] border-collapse text-left">
            <thead>
              <tr className="border-b border-white/[0.12]">
                {["Данные", "Назначение"].map((head) => (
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
              {STORED.map((row) => (
                <tr key={row.what} className="border-b border-white/[0.06] align-top">
                  <td className="py-4 pr-6 text-[13px] text-bone">{row.what}</td>
                  <td className="py-4 pr-6 text-[13px] leading-relaxed text-fog">{row.why}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableFrame>
      </Section>

      <Section title="Принципы обработки">
        <div className="grid gap-4 md:grid-cols-2">
          {RIGHTS.map((item) => (
            <Card key={item.title}>
              <h3 className="text-[14px] text-bone">{item.title}</h3>
              <p className="mt-3 text-[13px] leading-relaxed text-fog">{item.body}</p>
            </Card>
          ))}
        </div>
      </Section>

      <Section title="Ответственность и границы">
        <Card>
          <p className="text-[14px] leading-relaxed text-fog">
            HemoScan — исследовательский MVP, разворачиваемый на инфраструктуре
            лаборатории. Оператором персональных данных остаётся лаборатория:
            она определяет правовые основания обработки, сроки хранения, порядок
            доступа и информирование пациентов в своей юрисдикции.
          </p>
          <p className="mt-4 text-[13px] leading-relaxed text-smoke">
            Эта страница описывает модель данных и технические меры, а не
            соответствие конкретному правовому режиму. Перед пилотом с реальными
            данными пациентов необходима оценка privacy-эксперта целевого рынка;
            для разработки и демонстраций используются обезличенные данные.
          </p>
        </Card>
      </Section>
    </PublicPage>
  );
}

export default Privacy;
