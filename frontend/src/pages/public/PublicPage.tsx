import { ArrowLeft } from "lucide-react";
import type { ReactNode } from "react";
import { Link, useLocation } from "react-router-dom";
import { ScrollVideo } from "../../components/layout/ScrollVideo";
import { Wordmark } from "../../components/layout/Wordmark";
import { RESEARCH_ONLY_NOTICE } from "../../lib/consensus";

/**
 * Shared shell for the public pages.
 *
 * Same register as the landing: near-black canvas, serif display at weight
 * 400, hairline rules, generous vertical rhythm. The hero clip returns here
 * but shorter and further dimmed — on the landing it is the subject, and on a
 * page of running text it is a header, so it must not compete with the words.
 *
 * The research-only notice is in the footer of every page rather than the
 * landing alone. These pages are the ones a laboratory would actually read
 * before a pilot, and the claim boundary has to travel with them.
 */

export const PUBLIC_NAV = [
  { to: "/live", label: "LIVE-демо" },
  { to: "/platform", label: "Платформа" },
  { to: "/security", label: "Безопасность" },
  { to: "/validation", label: "Валидация" },
  { to: "/models", label: "Модели" },
];

export const FOOTER_NAV = [
  { to: "/intended-use", label: "Intended Use" },
  { to: "/validation", label: "Валидация" },
  { to: "/privacy", label: "Приватность" },
  { to: "/contacts", label: "Контакты" },
];

export function PublicHeader() {
  const { pathname } = useLocation();
  return (
    <header className="relative z-20 mx-auto flex h-16 max-w-[1200px] items-center justify-between px-4 sm:px-8">
      <Link to="/" aria-label="На главную">
        <Wordmark />
      </Link>
      <nav className="hidden items-center gap-8 md:flex">
        {PUBLIC_NAV.map((item) => (
          <Link
            key={item.to}
            to={item.to}
            className={
              "text-[13px] transition-colors " +
              (pathname === item.to ? "text-bone" : "text-fog hover:text-bone")
            }
          >
            {item.label}
          </Link>
        ))}
      </nav>
      <div className="flex items-center gap-2">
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
  );
}

export function PublicFooter() {
  return (
    <footer className="border-t border-white/[0.07] bg-obsidian/85 px-8 py-12 backdrop-blur-2xl">
      <div className="mx-auto max-w-[1200px]">
        <div className="flex flex-wrap items-center justify-between gap-6">
          <Link to="/" aria-label="На главную">
            <Wordmark />
          </Link>
          <div className="flex flex-wrap gap-7 text-[13px] text-fog">
            {FOOTER_NAV.map((item) => (
              <Link key={item.to} to={item.to} className="hover:text-bone">
                {item.label}
              </Link>
            ))}
          </div>
        </div>
        <p className="mt-8 max-w-[80ch] border-t border-white/[0.07] pt-6 text-[11px] leading-relaxed text-smoke">
          {RESEARCH_ONLY_NOTICE}
        </p>
        <p className="mt-3 text-[11px] text-smoke">
          © 2026 HemoScan LabOS · Research MVP. Не является медицинским
          изделием. Не предназначено для самостоятельной диагностики,
          назначения лечения или экстренной сортировки пациентов.
        </p>
      </div>
    </footer>
  );
}

export function PublicPage({
  eyebrow,
  title,
  lede,
  children,
}: {
  eyebrow: string;
  title: ReactNode;
  lede: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="relative min-h-screen bg-carbon-canvas">
      {/*
        The clip is fixed behind the whole document and scrubbed by the scroll
        position, so descending the page is a descent into the smear.

        Legibility is bought by the panels, not by dimming the artwork. Every
        block of text sits on its own frosted surface, which means the scrim
        over the video only has to be light enough to keep the gaps between
        panels calm — the clip stays visible where it is not being read over.
      */}
      <div className="pointer-events-none fixed inset-0 z-0">
        <ScrollVideo
          src="/video/blood-smear-zoom.mp4"
          poster="/demo/blood-smear-zoom.jpg"
          opacity={0.62}
        />
        <div className="absolute inset-0 bg-carbon-canvas/35" />
        {/* Vertical falloff keeps the header and footer on solid ground. */}
        <div className="absolute inset-0 bg-gradient-to-b from-carbon-canvas via-transparent to-carbon-canvas/90" />
      </div>

      <div className="relative z-10">
        <PublicHeader />

        <section className="relative flex min-h-[52vh] items-center px-6 py-20">
          <div className="mx-auto w-full max-w-[1200px] animate-rise">
            <Link
              to="/"
              className="mb-7 inline-flex items-center gap-2 text-[12px] text-fog transition-colors hover:text-bone"
            >
              <ArrowLeft size={13} strokeWidth={1.5} />
              HemoScan
            </Link>
            {/*
              The title gets a panel of its own. Over the brightest part of the
              clip a serif at 58px is still hard to read on bare video, and the
              alternative — dimming the whole frame — is what made the artwork
              invisible in the first place.
            */}
            <div className="max-w-[900px] rounded-2xl border border-white/[0.07] bg-obsidian/72 p-9 shadow-[0_24px_70px_-30px_rgba(0,0,0,0.9)] backdrop-blur-2xl sm:p-11">
              <p className="mb-5 text-[11px] font-medium uppercase tracking-[0.22em] text-fog">
                {eyebrow}
              </p>
              <h1 className="max-w-[20ch] font-display text-[clamp(30px,4.6vw,54px)] leading-[1.1] text-bone">
                {title}
              </h1>
              <div className="mt-6 max-w-[62ch] text-[15px] leading-relaxed text-fog">
                {lede}
              </div>
            </div>
          </div>
        </section>

        <main className="mx-auto max-w-[1200px] px-8 pb-[110px]">{children}</main>

        <PublicFooter />
      </div>
    </div>
  );
}

/* ------------------------------------------------------------- building blocks */

/**
 * The frosted surface every block of text sits on.
 *
 * This is what pays for the video being visible. Rather than dimming the clip
 * until nothing shows through, each panel carries its own contrast: a
 * translucent near-black fill, a blur that turns whatever is behind it into a
 * wash, and a hairline top edge to lift it off the frame. The artwork stays
 * readable in the gutters between panels, and the words never compete with it.
 */
export const PANEL =
  "rounded-2xl border border-white/[0.07] bg-obsidian/72 backdrop-blur-2xl " +
  "shadow-[0_24px_70px_-34px_rgba(0,0,0,0.9)]";

/**
 * A tile *inside* a panel: lighter, so the nesting reads as depth.
 *
 * Deliberately no `backdrop-blur`. What is behind a tile is the panel, which
 * has already blurred the video — a second blur pass would re-blur an image
 * that is no longer sharp, at full cost. With eight panels and dozens of tiles
 * per page, all of it recompositing while the clip is being scrubbed, that is
 * the difference between a smooth scroll and a stuttering one.
 */
export const TILE = "rounded-xl border border-white/[0.06] bg-white/[0.035]";

export function Section({
  title,
  hint,
  children,
  id,
}: {
  title: string;
  hint?: string;
  children: ReactNode;
  /** Anchor for deep links such as /validation#trust. */
  id?: string;
}) {
  return (
    <section id={id} className={`${PANEL} mt-7 scroll-mt-6 p-7 first:mt-0 sm:p-10`}>
      <h2 className="font-display text-[clamp(22px,2.6vw,31px)] leading-[1.2] text-bone">
        {title}
      </h2>
      {hint && (
        <p className="mt-4 max-w-[68ch] text-[14px] leading-relaxed text-fog">{hint}</p>
      )}
      <div className="mt-8">{children}</div>
    </section>
  );
}

/**
 * A statement the product refuses to make, next to the one it does.
 *
 * Used on several pages because it is the single most load-bearing idea here:
 * the difference between a model signal and a diagnosis is the whole claim
 * boundary, and showing both columns is more convincing than asserting it.
 */
export function ClaimRow({ wrong, right }: { wrong: string; right: string }) {
  return (
    <div className={`${TILE} grid gap-3 p-5 md:grid-cols-2 md:gap-8`}>
      <p className="text-[13px] leading-relaxed text-smoke line-through decoration-consensus-red/70">
        {wrong}
      </p>
      <p className="text-[13px] leading-relaxed text-bone">{right}</p>
    </div>
  );
}

export function Card({ children }: { children: ReactNode }) {
  return <div className={`${TILE} p-6`}>{children}</div>;
}

/**
 * One numbered step. Used for the pipeline and the validation plan, which are
 * both sequences a reader follows rather than tables they scan.
 */
export function StepCard({
  index,
  title,
  children,
}: {
  index: number;
  title?: string;
  children: ReactNode;
}) {
  return (
    <div className={`${TILE} flex gap-5 p-5 sm:gap-6 sm:p-6`}>
      <span className="mt-0.5 font-mono text-[12px] tabular-nums text-smoke">
        {String(index).padStart(2, "0")}
      </span>
      <div className="min-w-0">
        {title && <div className="text-[14px] text-bone">{title}</div>}
        <div
          className={
            "max-w-[74ch] text-[13.5px] leading-relaxed text-fog" +
            (title ? " mt-2" : "")
          }
        >
          {children}
        </div>
      </div>
    </div>
  );
}

/** A plain statement on its own surface — for lists of allowed/forbidden items. */
export function ItemCard({ children }: { children: ReactNode }) {
  return (
    <div className={`${TILE} px-5 py-4 text-[13.5px] leading-relaxed text-fog`}>
      {children}
    </div>
  );
}

/**
 * Wraps a wide table so it keeps a readable surface and can scroll on its own.
 * The page body must never scroll sideways because of one table.
 */
export function TableFrame({ children }: { children: ReactNode }) {
  return (
    <div className={`${TILE} overflow-x-auto p-1.5`}>
      <div className="p-4">{children}</div>
    </div>
  );
}

export function Stat({ value, label }: { value: string; label: string }) {
  return (
    <div className={`${TILE} p-6`}>
      <div className="font-display text-[30px] leading-none text-bone">{value}</div>
      <div className="mt-3 text-[12px] leading-relaxed text-fog">{label}</div>
    </div>
  );
}
