import { Component, type ErrorInfo, type ReactNode } from "react";

interface State {
  error: Error | null;
}

/**
 * Catch a render crash and say what broke.
 *
 * Without this, a single bad field read unmounts the whole tree and the user
 * gets an unbroken black rectangle — no message, no route, nothing to report.
 * That is exactly how a bundle-shape mismatch reached a user as "the case
 * doesn't open". A crash is still a bug, but it must never be silent.
 */
export class ErrorBoundary extends Component<{ children: ReactNode }, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    // Kept so the stack survives in the console even after the UI recovers.
    console.error("Сбой рендера:", error, info.componentStack);
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;

    return (
      <div className="flex min-h-screen items-center justify-center bg-obsidian px-6">
        <div className="w-full max-w-[560px]">
          <span className="label-caps">Сбой интерфейса</span>
          <h1 className="mt-2 font-display text-[26px] leading-tight text-bone">
            Экран не удалось отрисовать
          </h1>
          <p className="mt-3 text-[13px] leading-relaxed text-fog">
            Данные кейса не пострадали — Case Bundle неизменяем и хранится
            отдельно. Сбой произошёл только при отображении.
          </p>

          <pre
            className="mt-5 max-h-[240px] overflow-auto rounded-lg border p-4 font-mono text-[11px] leading-relaxed whitespace-pre-wrap"
            style={{
              borderColor: "var(--color-consensus-red)",
              color: "var(--color-consensus-red)",
            }}
          >
            {error.message}
          </pre>

          <div className="mt-5 flex gap-3">
            <button
              onClick={() => this.setState({ error: null })}
              className="rounded-md border border-iron-peak px-4 py-2 text-[13px] text-bone hover:border-bone"
            >
              Попробовать снова
            </button>
            <button
              onClick={() => {
                window.location.href = "/app";
              }}
              className="rounded-md border border-slate-elevated px-4 py-2 text-[13px] text-fog hover:text-bone"
            >
              К списку кейсов
            </button>
          </div>
        </div>
      </div>
    );
  }
}
