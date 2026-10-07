import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import {
  Activity,
  Compass,
  Waves,
  ClipboardCheck,
  Database,
  FileSpreadsheet,
  FlaskConical,
  GraduationCap,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  MessageSquareText,
  Microscope,
  Radar,
  Search,
  Users2,
  ShieldAlert,
  UploadCloud,
  X,
} from "lucide-react";
import { Suspense, useEffect, useState } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { api, IS_MOCK_MODE } from "../../lib/api";
import { Loading } from "../ui";
import { useSession } from "../../store/session";
import { CommandPalette } from "./CommandPalette";
import { DemoTour, startDemoTour, TOUR_AVAILABLE } from "./DemoTour";
import { LangSwitch } from "./LangSwitch";
import { Wordmark } from "./Wordmark";

interface NavItem {
  to: string;
  label: string;
  icon: typeof LayoutDashboard;
  /** Every permission the screen needs to load its data, not just to be seen. */
  permissions: string[];
  badgeKey?: "alerts" | "tasks" | "feedback";
}

/**
 * A screen appears only when the role can load everything it renders.
 *
 * Listing every permission the screen depends on — rather than one token gate
 * — is what stops an administrator from being offered Panic Room and then
 * shown an empty page: it needs `alert:read` to list the alerts and
 * `bundle:read` to show the evidence they are about, and administration
 * deliberately carries no clinical rights.
 */
const NAV: NavItem[] = [
  { to: "/app", label: "Обзор", icon: LayoutDashboard, permissions: ["case:read"] },
  { to: "/app/new", label: "Новый анализ", icon: UploadCloud, permissions: ["case:create"] },
  // The CyberDeck scans a smear and hands the result to "new case", so it
  // needs the same right as uploading one by hand.
  { to: "/app/scanner", label: "Сканер", icon: Microscope, permissions: ["case:create"] },
  { to: "/app/cases", label: "Кейсы", icon: FlaskConical, permissions: ["case:read"] },
  { to: "/app/panic", label: "Panic Room", icon: ShieldAlert, permissions: ["alert:read", "bundle:read"], badgeKey: "alerts" },
  { to: "/app/tasks", label: "Задачи", icon: ClipboardCheck, permissions: ["task:read"], badgeKey: "tasks" },
  { to: "/app/timeline", label: "Time Machine", icon: History, permissions: ["case:read", "bundle:read"] },
  { to: "/app/imports", label: "Импорт данных", icon: FileSpreadsheet, permissions: ["data:import"] },
  { to: "/app/radar", label: "Lab Radar", icon: Radar, permissions: ["lab_radar:read"] },
  { to: "/app/learning", label: "Active Learning", icon: Database, permissions: ["feedback:read"], badgeKey: "feedback" },
  // Asking is the whole screen, and asking needs `council:run`. Offering it
  // to a role that can only read leaves them on a page whose one control is
  // disabled — the same empty-screen problem as Panic Room without a bundle.
  { to: "/app/ask", label: "Ask Your Smear", icon: MessageSquareText, permissions: ["bundle:read", "council:run"] },
  // Training on open, labelled cells: no patient data, so every role may use it.
  { to: "/app/academy", label: "Академия", icon: GraduationCap, permissions: [] },
  { to: "/app/users", label: "Пользователи", icon: Users2, permissions: ["user:manage"] },
  // Research module; it reads no patient data, so it needs no clinical right.
  { to: "/app/live", label: "LIVE · кровоток", icon: Waves, permissions: [] },
];

export function AppShell() {
  const { user, can, signOut } = useSession();
  const navigate = useNavigate();

  // Each badge is fetched only by roles allowed to see it. Firing them for
  // everyone meant a burst of 403s on every page load for any role without
  // the right, repeated every 30 seconds by the refetch interval.
  const { data: alerts } = useQuery({
    queryKey: ["alerts", "open"],
    queryFn: () => api.listAlerts("open"),
    refetchInterval: 30_000,
    enabled: can("alert:read"),
  });
  const { data: tasks } = useQuery({
    queryKey: ["tasks", "open"],
    queryFn: () => api.listTasks({ status: "open" }),
    refetchInterval: 30_000,
    enabled: can("task:read"),
  });
  const { data: feedback } = useQuery({
    queryKey: ["feedback", "pending"],
    queryFn: () => api.listFeedback("pending_validation"),
    enabled: can("feedback:read"),
  });
  const { data: health } = useQuery({
    queryKey: ["health"],
    queryFn: () => api.health(),
    refetchInterval: 60_000,
  });

  const counts = {
    alerts: alerts?.open_critical ?? 0,
    tasks: tasks?.total ?? 0,
    feedback: feedback?.pending_validation ?? 0,
  };

  const visible = NAV.filter((item) => item.permissions.every(can));

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const location = useLocation();

  // A phone or tablet gets the navigation as a drawer; it closes on every
  // navigation so the chosen screen is what the user sees next.
  useEffect(() => setDrawerOpen(false), [location.pathname]);
  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && setDrawerOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [drawerOpen]);

  const sidebar = (
    <>
      <div className="flex h-16 items-center justify-between px-5">
        <Wordmark />
        <button
          onClick={() => setDrawerOpen(false)}
          className="rounded-md p-1.5 text-fog hover:text-bone lg:hidden"
          aria-label="Закрыть меню"
        >
          <X size={18} strokeWidth={1.5} />
        </button>
      </div>

      <div className="px-3 pb-1">
        <button
          onClick={() => {
            setDrawerOpen(false);
            setPaletteOpen(true);
          }}
          className="flex w-full items-center gap-2.5 rounded-md border border-slate-elevated px-3 py-1.5 text-[12px] text-smoke transition-colors hover:border-pewter hover:text-fog"
        >
          <Search size={13} strokeWidth={1.5} />
          <span className="flex-1 text-left">Быстрый переход</span>
          <kbd className="font-mono text-[10px]">Ctrl K</kbd>
        </button>
      </div>

      <nav className="flex-1 space-y-0.5 overflow-y-auto px-3 py-2">
        {visible.map(({ to, label, icon: Icon, badgeKey }) => {
          const count = badgeKey ? counts[badgeKey] : 0;
          return (
            <NavLink
              key={to}
              to={to}
              end={to === "/app"}
              className={({ isActive }) =>
                clsx(
                  "group flex items-center gap-2.5 rounded-md px-3 py-2 text-[13px] transition-colors",
                  isActive
                    ? "bg-slate-elevated text-bone"
                    : "text-fog hover:bg-graphite-card hover:text-bone",
                )
              }
            >
              <Icon size={15} strokeWidth={1.5} />
              <span className="flex-1">{label}</span>
              {count > 0 && <CountBadge count={count} critical={badgeKey === "alerts"} />}
            </NavLink>
          );
        })}
      </nav>

      <div className="border-t border-slate-elevated px-5 py-4">
        <div className="mb-3 space-y-1.5">
          <div className="flex items-center gap-2 text-[11px] text-smoke">
            <Activity size={12} strokeWidth={1.5} />
            <span>Инференс-воркер</span>
            <span
              className="ml-auto h-1.5 w-1.5 rounded-full"
              style={{
                backgroundColor: health?.status === "ok" ? "var(--color-fog)" : "var(--color-smoke)",
              }}
            />
          </div>
          <div className="flex justify-between font-mono text-[10px] text-smoke">
            <span>очередь</span>
            <span>{health?.queue_depth ?? "—"}</span>
          </div>
          {IS_MOCK_MODE && (
            <div className="pt-1 font-mono text-[10px] uppercase tracking-[0.08em] text-smoke">
              demo mode
            </div>
          )}
        </div>

        {TOUR_AVAILABLE && (
          <button
            onClick={() => {
              setDrawerOpen(false);
              startDemoTour();
            }}
            className="mb-3 flex w-full items-center gap-2 rounded-md border border-slate-elevated px-3 py-1.5 text-[12px] text-fog transition-colors hover:border-pewter hover:text-bone"
          >
            <Compass size={13} strokeWidth={1.5} />
            Демо-тур за 60 секунд
          </button>
        )}

        <div className="truncate text-[13px] text-bone">{user?.full_name}</div>
        <div className="mb-2.5 truncate font-mono text-[10px] text-smoke">
          {user?.role} · MFA {user?.mfa_enabled ? "активна" : "не привязана"}
        </div>
        <button
          onClick={() => {
            signOut();
            navigate("/");
          }}
          className="flex items-center gap-1.5 text-[12px] text-fog hover:text-bone"
        >
          <LogOut size={13} strokeWidth={1.5} />
          Выйти
        </button>
        <button
          onClick={async () => {
            if (!window.confirm("Завершить сеансы HemoScan на всех устройствах?")) return;
            try {
              await api.logoutAll();
            } finally {
              signOut();
              navigate("/");
            }
          }}
          className="mt-1.5 block text-[11px] text-smoke hover:text-fog"
        >
          Выйти на всех устройствах
        </button>
        <LangSwitch className="mt-3" />
      </div>
    </>
  );

  return (
    <div className="min-h-screen bg-carbon-canvas">
      {/* Desktop: the fixed rail the product was designed around. */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-[236px] flex-col border-r border-slate-elevated bg-obsidian lg:flex">
        {sidebar}
      </aside>

      {/* Phone and tablet: a top bar and a drawer carrying the same rail. */}
      <header className="sticky top-0 z-30 flex h-14 items-center gap-3 border-b border-slate-elevated bg-obsidian/95 px-4 backdrop-blur lg:hidden">
        <button
          onClick={() => setDrawerOpen(true)}
          className="-ml-1 rounded-md p-1.5 text-fog hover:text-bone"
          aria-label="Открыть меню"
          aria-expanded={drawerOpen}
        >
          <Menu size={20} strokeWidth={1.5} />
        </button>
        <Wordmark />
        {counts.alerts > 0 && can("alert:read") && (
          <NavLink to="/app/panic" className="ml-auto" aria-label="Критические тревоги">
            <CountBadge count={counts.alerts} critical />
          </NavLink>
        )}
      </header>
      <div
        className={clsx(
          "fixed inset-0 z-40 bg-black/60 transition-opacity lg:hidden",
          drawerOpen ? "opacity-100" : "pointer-events-none opacity-0",
        )}
        onClick={() => setDrawerOpen(false)}
        aria-hidden
      />
      <aside
        className={clsx(
          "fixed inset-y-0 left-0 z-50 flex w-[272px] max-w-[85vw] flex-col border-r border-slate-elevated bg-obsidian transition-transform duration-200 lg:hidden",
          drawerOpen ? "translate-x-0" : "-translate-x-full",
        )}
        aria-hidden={!drawerOpen}
      >
        {sidebar}
      </aside>

      <main className="min-w-0 lg:ml-[236px]">
        {/* Secondary screens load on demand; the rail and top bar stay put. */}
        <Suspense
          fallback={
            <div className="flex min-h-[60vh] items-center justify-center">
              <Loading label="Загрузка экрана" />
            </div>
          }
        >
          <Outlet />
        </Suspense>
      </main>

      <CommandPalette
        screens={visible.map(({ to, label, icon }) => ({ to, label, icon }))}
        canReadCases={can("case:read")}
        open={paletteOpen}
        onOpenChange={setPaletteOpen}
      />
      <DemoTour can={can} />
    </div>
  );
}

function CountBadge({ count, critical }: { count: number; critical?: boolean }) {
  return (
    <span
      className={clsx(
        "inline-block min-w-[18px] rounded-full px-1.5 text-center font-mono text-[10px] leading-[18px]",
        // The alert counter is the one place a sidebar number may carry
        // consensus colour: it counts critical cases.
        !critical && "bg-iron-peak text-fog",
      )}
      style={
        critical
          ? { backgroundColor: "var(--color-consensus-red-dim)", color: "var(--color-consensus-red)" }
          : undefined
      }
    >
      {count}
    </span>
  );
}

export function Page({
  title,
  subtitle,
  actions,
  children,
}: {
  title: string;
  subtitle?: string;
  actions?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <div className="mx-auto max-w-[1360px] px-4 py-6 sm:px-8 sm:py-8">
      <header className="mb-6 flex flex-col items-start gap-4 sm:mb-7 sm:flex-row sm:items-end sm:justify-between sm:gap-6">
        <div className="min-w-0">
          <h1 className="break-words font-display text-[26px] leading-[1.15] text-bone sm:text-[34px]">{title}</h1>
          {subtitle && <p className="mt-2 max-w-[68ch] text-[13px] text-fog">{subtitle}</p>}
        </div>
        {actions && <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div>}
      </header>
      {children}
    </div>
  );
}
