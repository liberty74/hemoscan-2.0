import { Mail, Phone, Send } from "lucide-react";
import { Card, PublicPage, Section, TILE } from "./PublicPage";

/**
 * The contacts page.
 *
 * Deliberately no contact form: a form on a Research MVP would either need a
 * backend endpoint that stores messages nobody has a retention policy for, or
 * would silently do nothing. Direct channels are honest and work today.
 */

const CHANNELS = [
  {
    icon: Send,
    label: "Telegram",
    value: "@hkgnzeri",
    href: "https://t.me/hkgnzeri",
    hint: "Самый быстрый способ",
  },
  {
    icon: Phone,
    label: "Телефон",
    value: "+7 708 252 9410",
    href: "tel:+77082529410",
    hint: "Звонок или WhatsApp",
  },
  {
    icon: Mail,
    label: "Email",
    value: "armankuzairov1@gmail.com",
    href: "mailto:armankuzairov1@gmail.com",
    hint: "Для документов и длинных вопросов",
  },
];

const PILOT = [
  {
    title: "Что нужно от лаборатории",
    body: "Поток цифровых изображений мазка, врач-гематолог, готовый участвовать, возможность работать на обезличенных данных и один ответственный клинический champion.",
  },
  {
    title: "Что мы измеряем",
    body: "Время от загрузки до отчёта, время ручной проверки, долю случаев, где система помогла заметить сигнал, долю ложных срабатываний, согласие врача с системой и время закрытия Red-кейса.",
  },
  {
    title: "Чего пилот не делает",
    body: "Не заменяет ручную микроскопию, не закрывает кейсы автоматически и не является клиническим исследованием. Все решения остаются за специалистами лаборатории.",
  },
];

export function Contacts() {
  return (
    <PublicPage
      eyebrow="Контакты"
      title={<>Поговорим о пилоте.</>}
      lede={
        <>
          HemoScan готов к ограниченному пилоту с лабораторией на обезличенных
          данных. Напишите — расскажу, что система умеет сегодня и, что важнее,
          где проходят её границы.
        </>
      }
    >
      <Section title="Связаться напрямую">
        <div className="grid gap-4 md:grid-cols-3">
          {CHANNELS.map((channel) => {
            const Icon = channel.icon;
            return (
              <a
                key={channel.label}
                href={channel.href}
                target={channel.href.startsWith("http") ? "_blank" : undefined}
                rel={channel.href.startsWith("http") ? "noreferrer" : undefined}
                className={`${TILE} group p-6 transition-colors hover:border-white/20 hover:bg-white/[0.06]`}
              >
                <Icon size={18} strokeWidth={1.5} className="text-fog" />
                <div className="mt-4 text-[11px] uppercase tracking-[0.14em] text-smoke">
                  {channel.label}
                </div>
                <div className="mt-1.5 break-all text-[15px] text-bone group-hover:underline">
                  {channel.value}
                </div>
                <div className="mt-2 text-[12px] text-fog">{channel.hint}</div>
              </a>
            );
          })}
        </div>
      </Section>

      <Section
        title="Пилот"
        hint="Следующий шаг продукта — один сильный пилотный партнёр, а не сто клиентов."
      >
        <div className="grid gap-4 md:grid-cols-3">
          {PILOT.map((item) => (
            <Card key={item.title}>
              <h3 className="text-[14px] text-bone">{item.title}</h3>
              <p className="mt-3 text-[13px] leading-relaxed text-fog">{item.body}</p>
            </Card>
          ))}
        </div>
      </Section>

      <Section title="Прежде чем писать">
        <Card>
          <p className="text-[14px] leading-relaxed text-fog">
            Стоит заранее прочитать{" "}
            <a href="/intended-use" className="text-bone underline underline-offset-4">
              Intended Use
            </a>{" "}
            и{" "}
            <a href="/validation" className="text-bone underline underline-offset-4">
              Валидацию
            </a>
            . Там честно написано, что клиническая валидация не установлена ни
            для одной из четырнадцати моделей и какие ограничения это накладывает
            на пилот. Разговор будет предметнее.
          </p>
        </Card>
      </Section>
    </PublicPage>
  );
}

export default Contacts;
