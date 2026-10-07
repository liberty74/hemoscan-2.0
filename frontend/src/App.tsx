import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Suspense, lazy } from "react";
import { Navigate, Route, BrowserRouter as Router, Routes } from "react-router-dom";
import { AppShell } from "./components/layout/AppShell";
import { ErrorBoundary } from "./components/layout/ErrorBoundary";
import { Loading } from "./components/ui";
import { CaseView } from "./pages/CaseView";
import { Cases } from "./pages/Cases";
import { Dashboard } from "./pages/Dashboard";
import { Landing } from "./pages/Landing";
import { Login } from "./pages/Login";
import { SessionProvider, useSession } from "./store/session";

// Dashboard, the queue and the case view are what a technician opens dozens of
// times a shift, so they ship in the main bundle. Everything else in the
// Command Center is fetched the first time it is opened.
const NewAnalysis = lazy(() => import("./pages/NewAnalysis").then((m) => ({ default: m.NewAnalysis })));
const Scanner = lazy(() => import("./pages/Scanner").then((m) => ({ default: m.Scanner })));
const ScanView = lazy(() => import("./pages/ScanView").then((m) => ({ default: m.ScanView })));
const PanicRoom = lazy(() => import("./pages/PanicRoom").then((m) => ({ default: m.PanicRoom })));
const Tasks = lazy(() => import("./pages/Tasks").then((m) => ({ default: m.Tasks })));
const Imports = lazy(() => import("./pages/Imports").then((m) => ({ default: m.Imports })));
const ActiveLearning = lazy(() =>
  import("./pages/ActiveLearning").then((m) => ({ default: m.ActiveLearning })),
);
const Users = lazy(() => import("./pages/Users").then((m) => ({ default: m.Users })));
const Academy = lazy(() => import("./pages/Academy").then((m) => ({ default: m.Academy })));
const AskYourSmear = lazy(() =>
  import("./pages/AskYourSmear").then((m) => ({ default: m.AskYourSmear })),
);

// The charting library is heavy and only two screens need it. Splitting it out
// keeps it off the critical path for the queue and case screens, which are
// what a technician opens dozens of times a shift.
const TimeMachine = lazy(() =>
  import("./pages/TimeMachine").then((m) => ({ default: m.TimeMachine })),
);
const LabRadar = lazy(() =>
  import("./pages/LabRadar").then((m) => ({ default: m.LabRadar })),
);

// HemoScan LIVE carries its own real-time engine; nobody working a case
// should download it until they open the module.
const LiveLab = lazy(() => import("./pages/LiveLab").then((m) => ({ default: m.LiveLab })));
const LivePublic = lazy(() =>
  import("./pages/public/LivePublic").then((m) => ({ default: m.LivePublic })),
);

// The public pages are long-form reading nobody needs while working a case.
const Platform = lazy(() =>
  import("./pages/public/Platform").then((m) => ({ default: m.Platform })),
);
const Security = lazy(() =>
  import("./pages/public/Security").then((m) => ({ default: m.Security })),
);
const Validation = lazy(() =>
  import("./pages/public/Validation").then((m) => ({ default: m.Validation })),
);
const Models = lazy(() => import("./pages/public/Models").then((m) => ({ default: m.Models })));
const IntendedUse = lazy(() =>
  import("./pages/public/IntendedUse").then((m) => ({ default: m.IntendedUse })),
);
const Privacy = lazy(() =>
  import("./pages/public/Privacy").then((m) => ({ default: m.Privacy })),
);
const Contacts = lazy(() =>
  import("./pages/public/Contacts").then((m) => ({ default: m.Contacts })),
);

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: 1, refetchOnWindowFocus: false, staleTime: 20_000 },
  },
});

function LiveInApp() {
  return (
    <div className="mx-auto max-w-[1360px] px-4 py-6 sm:px-8 sm:py-8">
      <header className="mb-6">
        <h1 className="font-display text-[26px] leading-[1.15] text-bone sm:text-[34px]">HemoScan LIVE</h1>
        <p className="mt-2 max-w-[70ch] text-[13px] text-fog">
          Исследовательский модуль: кровоток в капилляре по видео — скорость, кимограф и светлые
          разрывы в потоке. Не является клиническим измерением.
        </p>
      </header>
      <LiveLab embedded />
    </div>
  );
}

function RequireAuth({ children }: { children: React.ReactNode }) {
  const { user, loading } = useSession();
  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <Loading label="Проверка сессии" />
      </div>
    );
  }
  return user ? <>{children}</> : <Navigate to="/login" replace />;
}

export default function App() {
  return (
    <ErrorBoundary>
      <QueryClientProvider client={queryClient}>
        <Router>
          <SessionProvider>
            <Routes>
              <Route path="/" element={<Landing />} />
              <Route path="/login" element={<Login />} />

              {/* Public pages. Lazy: a technician opening the Command Center
                  should not download the marketing surface to get there. */}
              <Route
                path="/live"
                element={
                  <Suspense fallback={<Loading label="Загрузка LIVE" />}>
                    <LivePublic />
                  </Suspense>
                }
              />
              <Route
                path="/platform"
                element={
                  <Suspense fallback={<Loading label="Загрузка" />}>
                    <Platform />
                  </Suspense>
                }
              />
              <Route
                path="/security"
                element={
                  <Suspense fallback={<Loading label="Загрузка" />}>
                    <Security />
                  </Suspense>
                }
              />
              <Route
                path="/validation"
                element={
                  <Suspense fallback={<Loading label="Загрузка" />}>
                    <Validation />
                  </Suspense>
                }
              />
              <Route
                path="/models"
                element={
                  <Suspense fallback={<Loading label="Загрузка" />}>
                    <Models />
                  </Suspense>
                }
              />
              <Route
                path="/intended-use"
                element={
                  <Suspense fallback={<Loading label="Загрузка" />}>
                    <IntendedUse />
                  </Suspense>
                }
              />
              <Route
                path="/privacy"
                element={
                  <Suspense fallback={<Loading label="Загрузка" />}>
                    <Privacy />
                  </Suspense>
                }
              />
              <Route
                path="/contacts"
                element={
                  <Suspense fallback={<Loading label="Загрузка" />}>
                    <Contacts />
                  </Suspense>
                }
              />

              <Route
                path="/app"
                element={
                  <RequireAuth>
                    <AppShell />
                  </RequireAuth>
                }
              >
                <Route index element={<Dashboard />} />
                <Route path="new" element={<NewAnalysis />} />
                <Route path="scanner" element={<Scanner />} />
                <Route path="scans/:scanId" element={<ScanView />} />
                <Route path="cases" element={<Cases />} />
                <Route path="cases/:caseId" element={<CaseView />} />
                <Route path="panic" element={<PanicRoom />} />
                <Route path="tasks" element={<Tasks />} />
                <Route
                  path="timeline"
                  element={
                    <Suspense fallback={<Loading label="Загрузка графиков" />}>
                      <TimeMachine />
                    </Suspense>
                  }
                />
                <Route
                  path="radar"
                  element={
                    <Suspense fallback={<Loading label="Загрузка графиков" />}>
                      <LabRadar />
                    </Suspense>
                  }
                />
                <Route path="imports" element={<Imports />} />
                <Route path="learning" element={<ActiveLearning />} />
                <Route path="users" element={<Users />} />
                <Route path="ask" element={<AskYourSmear />} />
                <Route path="academy" element={<Academy />} />
                <Route
                  path="live"
                  element={
                    <Suspense fallback={<Loading label="Загрузка LIVE" />}>
                      <LiveInApp />
                    </Suspense>
                  }
                />
              </Route>

              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </SessionProvider>
        </Router>
      </QueryClientProvider>
    </ErrorBoundary>
  );
}
