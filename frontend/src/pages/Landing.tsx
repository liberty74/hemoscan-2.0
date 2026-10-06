import { ArrowRight, ChevronDown, Gauge, ScanEye, ShieldCheck, Waves } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { startDemoTour, TOUR_AVAILABLE } from "../components/layout/DemoTour";
import { LangSwitch } from "../components/layout/LangSwitch";
import { Wordmark } from "../components/layout/Wordmark";
import { PUBLIC_NAV, PublicFooter } from "./public/PublicPage";

/**
 * Marketing surface, in the reference's register: near-black canvas, serif
 * display at weight 400, one hairline-bordered ghost CTA, generous vertical
 * rhythm, and a single piece of hero motion instead of decorative gradients.
 */

const CAPABILITIES = [
  { label: "Детекция клеток", detail: "RBC · WBC · Тромбоциты" },
  { label: "Форма эритроцита", detail: "Серповидность · Овалоцитоз" },
  { label: "Анемический паттерн", detail: "Image-level сигнал" },
  { label: "ALL-like сигнал", detail: "Бластный риск-гейт" },
  { label: "Лейкоцитарная формула", detail: "5 субпопуляций" },
  { label: "Аномалия тромбоцитов", detail: "Autoencoder MSE" },
];

/**
 * HemoScan 2.0 additions. Every figure here is reproducible from the repo:
 * the LIVE numbers from scripts/validate_live.py on synthetic ground truth,
 * the Quality Gate and Precision Engine from their cross-checked test vectors.
 */
const V2_FEATURES = [
  {
    icon: Waves,
    kicker: "LIVE · исследовательский модуль",
    title: "Кровь без иглы",
    text: "Видео капилляра у ногтя превращается в скорость кровотока и счёт светлых разрывов в потоке эритроцитов.",
    proof: "Медианная ошибка скорости 2,3 % на 80 синтетических видео с известной истиной",
    to: "/live",
  },
  {
    icon: Gauge,
    kicker: "Precision Engine",
    title: "ИИ знает свою погрешность",
    text: "Каждая доля — с 95 % интервалом. Система говорит, сколько клеток не хватает, и не выдумывает ответ по одному полю.",
    proof: "Интервалы Уилсона и Клоппера–Пирсона, одинаковые в браузере и на сервере",
    to: null,
  },
  {
    icon: ScanEye,
    kicker: "Quality Gate",
    title: "Плохой снимок не пройдёт",
    text: "Размытый, засвеченный, шумный или пустой кадр отсекается до анализа — с понятным советом, что исправить.",
    proof: "6 опубликованных метрик качества, 112 перекрёстных проверок браузер ↔ сервер",
    to: null,
  },
  {
    icon: ShieldCheck,
    kicker: "Trust Layer",
    title: "ИИ говорит, когда не уверен",
    text: "У каждой клетки — конформное множество классов. Один класс — уверенный ответ. Два — модель честно не различает, и клетку смотрит врач.",
    proof: "Уровень 95 %, откалиброван по классам на 8 776 отложенных изображениях; 168 проверок браузер ↔ сервер",
    to: "/validation#trust",
  },
];

const FAQ = [
  {
    q: "Ставит ли HemoScan диагноз?",
    a: "Нет. Система формирует воспроизводимые модельные сигналы и рабочий статус Green / Yellow / Red. Это приоритет рабочего процесса, а не диагноз. Финальная интерпретация и клиническое решение остаются за квалифицированным врачом.",
  },
  {
    q: "Что такое Twin Brain и зачем два стека?",
    a: "Каждый мазок обрабатывают два независимых runtime-стека: PyTorch (модели №0–6) на GPU и Keras (модели №8–14) на CPU. Их результаты сопоставляет детерминированный Consensus Engine. Совпадение — это техническое подтверждение между фреймворками, а не независимое клиническое подтверждение.",
  },
  {
    q: "Может ли ИИ отменить критическую тревогу?",
    a: "Нет. Любой валидный Red сохраняется: второй стек, LLM-агент или пользовательский текст не могут наложить veto. Green возможен только при полном, достаточном и согласованном результате обоих стеков.",
  },
  {
    q: "Что видит врач, кроме итогового статуса?",
    a: "Полную цепочку доказательств: причина статуса → правило консенсуса → конкретный модельный score с порогом и версией модели → кроп клетки → её bbox на исходном мазке. Если ссылка на доказательство оборвана, вывод не показывается как надёжный.",
  },
  {
    q: "Как защищены данные пациентов?",
    a: "Пациент существует только как псевдоним — без имени, даты рождения и номера карты. Обязательная двухфакторная аутентификация для ролей, принимающих клинические решения. Полный неизменяемый журнал аудита, шифрование объектного хранилища и политика хранения с удалением материала.",
  },
  {
    q: "Учится ли модель на исправлениях врача?",
    a: "Не автоматически. Исправление попадает в очередь Active Learning, требует валидации старшим специалистом, версионирования датасета, независимого тестирования и контролируемого релиза. Один клик врача никогда не переобучает production-модель.",
  },
];

export function Landing() {
  const [open, setOpen] = useState<number | null>(0);
  const { hash } = useLocation();

  // Deep links such as /#hemoscan-2 land on their section once it exists.
  useEffect(() => {
    if (!hash) return;
    const target = document.getElementById(hash.slice(1));
    target?.scrollIntoView({ block: "start" });
  }, [hash]);

  return (
    <div className="min-h-screen bg-carbon-canvas">
      <header className="relative z-20 mx-auto flex h-16 max-w-[1200px] items-center justify-between px-4 sm:px-8">
        <Wordmark />
        <nav className="hidden items-center gap-8 md:flex">
          {PUBLIC_NAV.map((item) => (
            <Link
              key={item.to}
              to={item.to}
              className="text-[13px] text-fog transition-colors hover:text-bone"
            >
              {item.label}
            </Link>
          ))}
        </nav>
        <div className="flex items-center gap-2">
          <LangSwitch />
          {/* The desktop nav is hidden on phones; LIVE must stay one tap away
              for anyone who arrives from a QR code on a slide. */}
          <Link
            to="/live"
            className="rounded-md px-3 py-1.5 text-[13px] text-fog transition-colors hover:text-bone md:hidden"
          >
            LIVE
          </Link>
          <Link
            to="/login"
            className="rounded-md border border-bone/70 px-4 py-1.5 text-[13px] font-medium text-bone transition-colors hover:bg-slate-elevated"
          >
            Войти
          </Link>
        </div>
      </header>

      {/* ---------------------------------------------------------- hero */}
      <section className="relative flex min-h-[calc(100vh-4rem)] flex-col items-center justify-center overflow-hidden px-6">
        <video
          className="pointer-events-none absolute inset-0 h-full w-full object-cover opacity-[0.82] fade-to-canvas"
          src="/video/cell-constellation.mp4"
          autoPlay
          loop
          muted
          playsInline
          // Poster keeps the frame composed while the 10 MB clip streams in.
          poster="/demo/cells-neon.jpg"
        />
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-carbon-canvas/70 via-transparent to-carbon-canvas" />

        {/*
          A scrim behind the headline only, rather than dimming the whole clip.
          The video is deliberately bright; darkening all of it to protect the
          text would throw away exactly what makes it worth showing. This keeps
          the artwork at full strength everywhere except the ~840px the words
          occupy, where contrast has to win.
        */}
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(58% 46% at 50% 46%, rgb(24 24 24 / 0.86) 0%, rgb(24 24 24 / 0.62) 45%, transparent 78%)",
          }}
        />

        <div className="relative z-10 max-w-[840px] text-center animate-rise">
          <p className="mb-6 text-[11px] font-medium uppercase tracking-[0.22em] text-fog">
            Research decision support · Мазок периферической крови
          </p>
          <h1 className="font-display text-[clamp(38px,6.4vw,72px)] leading-[1.08] text-bone">
            Видит клетку.
            <br />
            Показывает доказательство.
          </h1>
          <p className="mx-auto mt-7 max-w-[54ch] text-[16px] leading-relaxed text-fog">
            Четырнадцать моделей в двух независимых стеках. Детерминированный
            Consensus Engine, который не позволяет ни одному из них отменить
            критический сигнал другого.
          </p>
          <div className="mt-9 flex flex-wrap items-center justify-center gap-3">
            <Link
              to="/login"
              className="rounded-md bg-bone px-5 py-2.5 text-[13px] font-medium text-carbon-canvas transition-colors hover:bg-pure-white"
            >
              Открыть Command Center
            </Link>
            <Link
              to="/live"
              className="rounded-md border border-bone/70 px-5 py-2.5 text-[13px] font-medium text-bone transition-colors hover:bg-slate-elevated"
            >
              LIVE-демо: кровь без иглы
            </Link>
          </div>
          {TOUR_AVAILABLE && (
            <Link
              to="/app"
              onClick={() => startDemoTour()}
              className="mt-5 inline-flex items-center gap-1.5 text-[13px] text-fog transition-colors hover:text-bone"
            >
              Или пройдите демо-тур за 60 секунд
              <ArrowRight size={14} strokeWidth={1.5} />
            </Link>
          )}
        </div>

        <div className="absolute bottom-8 left-1/2 z-10 -translate-x-1/2 text-fog/60">
          <ChevronDown size={20} strokeWidth={1.5} className="animate-pulse" />
        </div>
      </section>

      {/* --------------------------------------------------- HemoScan 2.0 */}
      <section id="hemoscan-2" className="mx-auto max-w-[1200px] scroll-mt-6 px-8 pt-[100px]">
        <div className="mb-10 flex flex-wrap items-end justify-between gap-6">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-[0.22em] text-fog">HemoScan 2.0</p>
            <h2 className="mt-3 font-display text-[clamp(28px,3.4vw,44px)] leading-[1.12] text-bone">
              ИИ, который знает,
              <br />
              когда ему можно верить
            </h2>
          </div>
          <Link
            to="/live"
            className="inline-flex items-center gap-2 rounded-md border border-bone/70 px-5 py-2.5 text-[13px] font-medium text-bone transition-colors hover:bg-slate-elevated"
          >
            Открыть LIVE-демо
            <ArrowRight size={14} strokeWidth={1.5} />
          </Link>
        </div>
        <div className="grid gap-4 md:grid-cols-2">
          {V2_FEATURES.map((feature) => {
            const body = (
              <>
                <feature.icon size={22} strokeWidth={1.25} className="text-bone" />
                <div className="mt-5 text-[11px] font-medium uppercase tracking-[0.12em] text-smoke">
                  {feature.kicker}
                </div>
                <h3 className="mt-2 font-display text-[24px] leading-tight text-bone">{feature.title}</h3>
                <p className="mt-3 text-[14px] leading-relaxed text-fog">{feature.text}</p>
                <p className="mt-5 border-t border-slate-elevated pt-4 font-mono text-[11px] leading-relaxed text-smoke">
                  {feature.proof}
                </p>
              </>
            );
            const className =
              "block rounded-2xl border border-slate-elevated bg-graphite-card p-7 transition-colors";
            return feature.to ? (
              <Link key={feature.title} to={feature.to} className={`${className} hover:border-pewter`}>
                {body}
              </Link>
            ) : (
              <div key={feature.title} className={className}>
                {body}
              </div>
            );
          })}
        </div>
      </section>

      {/* ------------------------------------------------ twin brain split */}
      <section className="mx-auto max-w-[1200px] px-8 py-[100px]">
        <div className="grid gap-14 md:grid-cols-[42%_1fr] md:items-start">
          <div>
            <h2 className="font-display text-[clamp(28px,3.4vw,44px)] leading-[1.15] text-bone">
              Два мозга.
              <br />
              Один консенсус.
            </h2>
            <p className="mt-6 max-w-[46ch] text-[15px] leading-relaxed text-fog">
              PyTorch-стек работает на GPU, Keras-стек — на CPU, последовательно
              и независимо. Результаты сопоставляет детерминированный движок, а
              не усреднение вероятностей.
            </p>
            <p className="mt-4 max-w-[46ch] text-[13px] leading-relaxed text-smoke">
              Согласие стеков описывается только как cross-framework technical
              corroboration. Это не независимое клиническое подтверждение:
              Keras-детектор №8 является экспортом PyTorch-детектора №0, а
              парные эксперты обучены на связанных датасетах.
            </p>
          </div>

          <div className="rounded-2xl border border-slate-elevated bg-graphite-card p-8">
            <div className="grid grid-cols-2 gap-px overflow-hidden rounded-lg bg-slate-elevated">
              {[
                { name: "PyTorch Brain", models: "№0 – №6", device: "cuda:0" },
                { name: "Keras Brain", models: "№8 – №14", device: "cpu" },
              ].map((brain) => (
                <div key={brain.name} className="bg-obsidian p-5">
                  <div className="label-caps">{brain.name}</div>
                  <div className="mt-2 font-mono text-[20px] text-bone">{brain.models}</div>
                  <div className="mt-1 font-mono text-[11px] text-smoke">{brain.device}</div>
                </div>
              ))}
            </div>

            <div className="mt-px flex flex-col items-center bg-obsidian px-5 py-6">
              <div className="label-caps">Deterministic Consensus Engine</div>
              <div className="mt-4 flex items-center gap-2.5">
                {(["Green", "Yellow", "Red"] as const).map((s) => (
                  <span
                    key={s}
                    className="rounded-md border px-3 py-1 text-[11px] font-medium uppercase tracking-[0.05em]"
                    style={{
                      color: `var(--color-consensus-${s.toLowerCase()})`,
                      borderColor: `var(--color-consensus-${s.toLowerCase()})`,
                      backgroundColor: `var(--color-consensus-${s.toLowerCase()}-dim)`,
                    }}
                  >
                    {s}
                  </span>
                ))}
              </div>
              <p className="mt-5 max-w-[40ch] text-center text-[12px] leading-relaxed text-smoke">
                Любой валидный Red сохраняется без права veto. Green — только
                при полном согласии обоих стеков.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* -------------------------------------------- light contrast band */}
      <section className="bg-carbon-canvas px-8 py-[60px]">
        <div className="mx-auto max-w-[1200px]">
          <div className="grid gap-12 md:grid-cols-[1fr_38%] md:items-center">
            <div className="rounded-2xl bg-[#e7e5e4] p-8">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                {CAPABILITIES.map((cap) => (
                  <div
                    key={cap.label}
                    className="rounded-lg border border-[#d6d3d1] bg-white px-4 py-5 text-center"
                  >
                    <div className="text-[13px] font-medium text-[#181818]">{cap.label}</div>
                    <div className="mt-1.5 text-[11px] text-[#57534e]">{cap.detail}</div>
                  </div>
                ))}
              </div>
            </div>
            <div className="md:pl-4">
              <h2 className="font-display text-[clamp(26px,3vw,38px)] leading-[1.15] text-bone">
                Семь компетенций,
                <br />
                четырнадцать моделей
              </h2>
              <p className="mt-5 max-w-[42ch] text-[14px] leading-relaxed text-fog">
                Каждая аналитическая роль реализована дважды — в двух разных
                фреймворках. Все четырнадцать участвуют в каждом кейсе;
                отсутствующая модель не исчезает из отчёта, её состояние
                фиксируется явно.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* --------------------------------------------------- evidence band */}
      <section className="mx-auto max-w-[1200px] px-8 py-[100px]">
        <div className="grid gap-14 md:grid-cols-[38%_1fr] md:items-center">
          <div>
            <h2 className="font-display text-[clamp(26px,3vw,38px)] leading-[1.15] text-bone">
              Цепочка доказательств
            </h2>
            <p className="mt-5 max-w-[42ch] text-[14px] leading-relaxed text-fog">
              От фразы в сводке до конкретного пикселя. Если ссылка обрывается,
              вывод не показывается как надёжно подтверждённый.
            </p>
          </div>

          <ol className="space-y-px overflow-hidden rounded-lg border border-slate-elevated">
            {[
              "Фраза в сводке",
              "Правило Consensus Engine",
              "Два Brain Report",
              "Агрегированная метрика",
              "Конкретная клетка и её score",
              "Кроп и bbox на исходном мазке",
              "Версия модели, порог, ручная проверка",
            ].map((step, i) => (
              <li
                key={step}
                className="flex items-center gap-4 bg-graphite-card px-5 py-3.5 text-[13px] text-bone"
              >
                <span className="font-mono text-[11px] text-smoke">
                  {String(i + 1).padStart(2, "0")}
                </span>
                {step}
              </li>
            ))}
          </ol>
        </div>
      </section>

      {/* ---------------------------------------------------------- FAQ */}
      <section className="mx-auto max-w-[860px] px-8 py-[100px]">
        <div className="mb-12 text-center">
          <h2 className="font-display text-[clamp(28px,3.4vw,42px)] leading-tight text-bone">
            Частые вопросы
          </h2>
          <p className="mt-2 font-display text-[clamp(18px,2.2vw,26px)] italic text-fog">
            и честные ответы
          </p>
        </div>

        <div className="divide-y divide-slate-elevated border-y border-slate-elevated">
          {FAQ.map((item, i) => (
            <div key={item.q}>
              <button
                onClick={() => setOpen(open === i ? null : i)}
                className="flex w-full items-center gap-5 py-5 text-left"
              >
                <span className="font-mono text-[11px] text-smoke">
                  {String(i + 1).padStart(2, "0")}.
                </span>
                <span className="flex-1 text-[14px] text-bone">{item.q}</span>
                <ChevronDown
                  size={16}
                  strokeWidth={1.5}
                  className={`shrink-0 text-fog transition-transform ${open === i ? "rotate-180" : ""}`}
                />
              </button>
              {open === i && (
                <p className="animate-fade pb-6 pl-[42px] pr-8 text-[13px] leading-relaxed text-fog">
                  {item.a}
                </p>
              )}
            </div>
          ))}
        </div>
      </section>

      <PublicFooter />
    </div>
  );
}
