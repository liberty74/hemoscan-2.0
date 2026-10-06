import { Check, Copy, KeyRound, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { LangSwitch } from "../components/layout/LangSwitch";
import { Wordmark } from "../components/layout/Wordmark";
import { Button, Notice, inputClass } from "../components/ui";
import { MfaQr } from "../components/ui/MfaQr";
import {
  api,
  ApiError,
  IS_MOCK_MODE,
  DEV_HELPERS,
  DEV_PASSWORD,
  JURY_DEMO_ROLE_SHORTCUTS,
  demo,
} from "../lib/api";
import { MFA_REQUIRED_ROLES, ROLE_DESCRIPTION } from "../lib/mock";
import { secondsRemaining, totpAt, currentCounter } from "../lib/totp";
import { useSession } from "../store/session";
import type { MfaEnrollResponse, UserRole } from "../lib/types";

const ROLES: UserRole[] = [
  "lab_tech",
  "hematologist",
  "lab_director",
  "ml_engineer",
  "admin",
  "auditor",
];

const ROLE_NAME: Record<UserRole, string> = {
  lab_tech: "Лаборант",
  hematologist: "Врач-гематолог",
  lab_director: "Заведующий",
  ml_engineer: "ML-инженер",
  admin: "Администратор",
  auditor: "Аудитор",
};

/**
 * Role shortcuts are available in local development, mock mode, or when the
 * supervised jury-demo build flag is explicitly enabled on the static host.
 */
const SHOW_HELPERS = IS_MOCK_MODE || DEV_HELPERS || JURY_DEMO_ROLE_SHORTCUTS;

/**
 * Local helper: shows the code the enrolled secret produces right now.
 *
 * It exists so the flow can be walked through without a phone, while the
 * verification itself stays real — the code is computed from the same secret
 * the authenticator app received, and the server still checks it.
 *
 * During enrolment this reveals nothing: the secret is already on screen, in
 * the QR and in plain text beside it.
 */
function DemoCodeHint({ secret }: { secret: string }) {
  const [code, setCode] = useState("------");
  const [left, setLeft] = useState(secondsRemaining());

  useEffect(() => {
    let cancelled = false;
    const tick = async () => {
      const next = await totpAt(secret, currentCounter());
      if (!cancelled) {
        setCode(next);
        setLeft(secondsRemaining());
      }
    };
    void tick();
    const timer = setInterval(() => void tick(), 1000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [secret]);

  return (
    <div className="mt-3 flex items-center gap-3 rounded-md border border-iron-peak bg-obsidian px-3 py-2.5">
      <div className="flex-1">
        <span className="label-caps">Демо · текущий код</span>
        <div className="font-mono text-[19px] tracking-[0.3em] text-bone">{code}</div>
      </div>
      <div className="text-right">
        <div className="font-mono text-[13px] text-fog">{left}s</div>
        <div className="text-[10px] text-smoke">до смены</div>
      </div>
    </div>
  );
}

type Step = "credentials" | "enroll" | "code" | "recovery";

/**
 * The login flow mirrors the backend exactly: for a clinical or admin role a
 * correct password yields `tokens: null` and a short-lived challenge token.
 * There is no path through this screen that produces a session from a
 * password alone.
 */
export function Login() {
  const navigate = useNavigate();
  const { refresh } = useSession();

  const [step, setStep] = useState<Step>("credentials");
  const [role, setRole] = useState<UserRole>(demo.role());
  const [email, setEmail] = useState(`${demo.role()}@hemoscan.local`);
  // Against the real backend a made-up placeholder is just a guaranteed
  // "wrong password" on first try, so locally we prefill the one the seeding
  // script actually sets. A real deployment gets an empty field.
  const [password, setPassword] = useState(SHOW_HELPERS ? DEV_PASSWORD : "");
  const [code, setCode] = useState("");
  const [recoveryCode, setRecoveryCode] = useState("");
  const [mfaToken, setMfaToken] = useState<string | null>(null);
  const [enrollment, setEnrollment] = useState<MfaEnrollResponse | null>(null);
  const [codesSaved, setCodesSaved] = useState(false);
  const [copied, setCopied] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [detail, setDetail] = useState<string | null>(null);

  const fail = (e: unknown) =>
    setError(e instanceof ApiError ? e.message : "Не удалось выполнить запрос.");

  const finish = async () => {
    await refresh();
    navigate("/app");
  };

  const submitCredentials = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const result = await api.login(email, password);
      setDetail(result.detail);
      setMfaToken(result.mfa_token);

      if (result.mfa === "complete" && result.tokens) return finish();
      if (result.mfa === "code_required") return setStep("code");

      const enrolled = await api.mfaEnroll(result.mfa_token);
      if (JURY_DEMO_ROLE_SHORTCUTS) demo.setMfaSecret(enrolled.secret);
      setEnrollment(enrolled);
      setStep("enroll");
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };

  /** Ask the server to forget this account's authenticator and issue a new QR. */
  const resetBinding = async () => {
    setBusy(true);
    setError(null);
    try {
      const enrolled = await api.mfaResetSelf(mfaToken);
      // The account is no longer enrolled, so the challenge changed purpose;
      // activating with the old one would be refused.
      if (enrolled.mfa_token) setMfaToken(enrolled.mfa_token);
      demo.clearMfa();
      if (JURY_DEMO_ROLE_SHORTCUTS) demo.setMfaSecret(enrolled.secret);
      setEnrollment(enrolled);
      setCode("");
      setRecoveryCode("");
      setCodesSaved(false);
      setDetail(enrolled.detail);
      setStep("enroll");
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };

  const activate = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api.mfaActivate(mfaToken, code);
      await finish();
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };

  const verify = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api.mfaVerify(mfaToken!, step === "code" ? code : undefined, step === "recovery" ? recoveryCode : undefined);
      await finish();
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex min-h-screen">
      {/* Left: the same hero motion, so the product reads as one piece. */}
      <div className="relative hidden w-1/2 overflow-hidden border-r border-slate-elevated bg-obsidian lg:block">
        <video
          className="absolute inset-0 h-full w-full object-cover opacity-[0.72]"
          src="/video/cell-constellation.mp4"
          autoPlay
          loop
          muted
          playsInline
          poster="/demo/cells-neon.jpg"
        />
        {/* Scrim weighted to the bottom, where the copy sits, so the clip stays
            bright across the upper two-thirds of the panel. */}
        <div className="absolute inset-0 bg-gradient-to-r from-transparent to-obsidian/70" />
        <div className="absolute inset-x-0 bottom-0 h-1/2 bg-gradient-to-t from-obsidian via-obsidian/75 to-transparent" />
        <div className="absolute bottom-12 left-12 right-12">
          <p className="font-display text-[30px] leading-[1.2] text-bone">
            Ни один пароль
            <br />
            не закрывает Red-кейс.
          </p>
          <p className="mt-4 max-w-[42ch] text-[13px] leading-relaxed text-fog">
            Роли, способные подтвердить или отклонить критический модельный
            сигнал, обязаны пройти второй фактор. Проверка выполняется при
            каждом запросе, а не только при входе.
          </p>
        </div>
      </div>

      {/* Right: the flow */}
      <div className="flex w-full items-center justify-center px-8 lg:w-1/2">
        <div className="w-full max-w-[420px] animate-rise">
          <div className="mb-10 flex items-center justify-between">
            <Wordmark size="lg" />
            <LangSwitch />
          </div>

          {step === "credentials" && (
            <>
              <h1 className="font-display text-[30px] leading-tight text-bone">Вход</h1>
              <p className="mt-2 text-[13px] text-fog">
                Только для подготовленных профессиональных пользователей.
              </p>

              <form onSubmit={submitCredentials} className="mt-8 space-y-4">
                <div>
                  <span className="label-caps">Email</span>
                  <input
                    className={`${inputClass} mt-1.5`}
                    type="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    autoComplete="username"
                    required
                  />
                </div>
                <div>
                  <span className="label-caps">Пароль</span>
                  <input
                    className={`${inputClass} mt-1.5`}
                    type="password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    autoComplete="current-password"
                    required
                  />
                </div>

                {error && <p className="text-[12px] text-fog">{error}</p>}

                <Button type="submit" variant="ghost" disabled={busy} className="w-full">
                  {busy ? "Проверка…" : "Продолжить"}
                </Button>
              </form>

              {SHOW_HELPERS && (
                <div className="mt-8 rounded-lg border border-slate-elevated bg-graphite-card p-4">
                  <span className="label-caps">
                    {IS_MOCK_MODE ? "Демо · войти под ролью" : "Локально · войти под ролью"}
                  </span>
                  <div className="mt-2.5 grid grid-cols-2 gap-1.5">
                    {ROLES.map((option) => (
                      <button
                        key={option}
                        type="button"
                        onClick={() => {
                          setRole(option);
                          demo.setRole(option);
                          setEmail(`${option}@hemoscan.local`);
                          setPassword(DEV_PASSWORD);
                          setError(null);
                          // A different role may have a different MFA
                          // requirement, so any prior enrolment is cleared.
                          demo.clearMfa();
                        }}
                        className={`rounded-md border px-2.5 py-2 text-left text-[12px] transition-colors ${
                          role === option
                            ? "border-bone/70 bg-slate-elevated text-bone"
                            : "border-slate-elevated text-fog hover:text-bone"
                        }`}
                      >
                        {ROLE_NAME[option]}
                        {MFA_REQUIRED_ROLES.includes(option) && (
                          <span className="ml-1 font-mono text-[9px] text-smoke">MFA</span>
                        )}
                      </button>
                    ))}
                  </div>
                  <p className="mt-3 text-[11px] leading-relaxed text-fog">
                    {ROLE_DESCRIPTION[role]}
                  </p>
                  <p className="mt-2.5 border-t border-slate-elevated pt-2.5 text-[11px] leading-relaxed text-smoke">
                    {IS_MOCK_MODE ? (
                      <>
                        Пароль в демо — любой от 4 символов. Роли с пометкой MFA
                        потребуют второй фактор, остальные войдут сразу: так же,
                        как решает настоящий бэкенд.
                      </>
                    ) : (
                      <>
                        Пароль подставляется автоматически. Аккаунты создаёт{" "}
                        <code className="text-fog">scripts/dev_accounts.py</code>. Роли
                        с пометкой MFA потребуют второй фактор — код можно взять
                        прямо с экрана привязки, телефон не нужен.
                      </>
                    )}
                  </p>
                </div>
              )}
            </>
          )}

          {step === "enroll" && enrollment && (
            <>
              <div className="mb-4 flex items-center gap-2 text-fog">
                <ShieldCheck size={16} strokeWidth={1.5} />
                <span className="label-caps">Обязательная привязка MFA</span>
              </div>
              <h1 className="font-display text-[26px] leading-tight text-bone">
                Привяжите аутентификатор
              </h1>
              {detail && <p className="mt-2 text-[13px] text-fog">{detail}</p>}

              <div className="mt-6 flex flex-col items-center rounded-lg border border-slate-elevated bg-graphite-card p-5">
                <MfaQr uri={enrollment.provisioning_uri} />
                <div className="mt-4 w-full">
                  <span className="label-caps">Или введите секрет вручную</span>
                  <div className="mt-2 flex items-center gap-2">
                    <code className="flex-1 break-all rounded-md bg-obsidian px-3 py-2 text-[11px] text-bone">
                      {enrollment.secret}
                    </code>
                    <button
                      onClick={() => {
                        void navigator.clipboard.writeText(enrollment.secret);
                        setCopied(true);
                        setTimeout(() => setCopied(false), 1600);
                      }}
                      className="shrink-0 rounded-md border border-iron-peak p-2 text-fog hover:text-bone"
                      title="Скопировать"
                    >
                      {copied ? <Check size={14} /> : <Copy size={14} />}
                    </button>
                  </div>
                </div>
              </div>

              <div className="mt-4">
                <Notice tone="limitation">
                  <strong className="text-bone">Сохраните коды восстановления сейчас.</strong>{" "}
                  Они показываются один раз и хранятся только в виде хешей — восстановить
                  их будет невозможно.
                </Notice>
                <div className="mt-3 grid grid-cols-2 gap-1.5 rounded-lg border border-slate-elevated bg-obsidian p-3">
                  {enrollment.recovery_codes.map((c) => (
                    <code key={c} className="text-[11px] text-fog">
                      {c}
                    </code>
                  ))}
                </div>
                <label className="mt-3 flex cursor-pointer items-start gap-2.5 text-[12px] text-fog">
                  <input
                    type="checkbox"
                    checked={codesSaved}
                    onChange={(e) => setCodesSaved(e.target.checked)}
                    className="mt-0.5 accent-[#2b7fff]"
                  />
                  Я сохранил коды восстановления в надёжном месте
                </label>
              </div>

              <form onSubmit={activate} className="mt-6 space-y-3">
                <div>
                  <span className="label-caps">Код из приложения</span>
                  <input
                    className={`${inputClass} mt-1.5 text-center font-mono text-[20px] tracking-[0.4em]`}
                    value={code}
                    onChange={(e) => setCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
                    placeholder="000000"
                    inputMode="numeric"
                    required
                  />
                </div>
                {SHOW_HELPERS && <DemoCodeHint secret={enrollment.secret} />}
                {error && <p className="text-[12px] text-fog">{error}</p>}
                <Button
                  type="submit"
                  variant="ghost"
                  disabled={busy || !codesSaved || code.length !== 6}
                  className="w-full"
                >
                  {busy ? "Подтверждение…" : "Активировать и войти"}
                </Button>
                {!codesSaved && (
                  <p className="text-center text-[11px] text-smoke">
                    Подтвердите сохранение кодов, чтобы продолжить
                  </p>
                )}
              </form>
            </>
          )}

          {(step === "code" || step === "recovery") && (
            <>
              <div className="mb-4 flex items-center gap-2 text-fog">
                <KeyRound size={16} strokeWidth={1.5} />
                <span className="label-caps">Второй фактор</span>
              </div>
              <h1 className="font-display text-[26px] leading-tight text-bone">
                {step === "code" ? "Введите код" : "Код восстановления"}
              </h1>

              <form onSubmit={verify} className="mt-7 space-y-4">
                {step === "code" ? (
                  <input
                    className={`${inputClass} text-center font-mono text-[22px] tracking-[0.4em]`}
                    value={code}
                    onChange={(e) => setCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
                    placeholder="000000"
                    inputMode="numeric"
                    autoFocus
                    required
                  />
                ) : (
                  <input
                    className={`${inputClass} text-center font-mono tracking-[0.1em]`}
                    value={recoveryCode}
                    onChange={(e) => setRecoveryCode(e.target.value.toUpperCase())}
                    placeholder="XXXXX-XXXXX-XXXXX-XXXXX"
                    autoFocus
                    required
                  />
                )}

                {/* The secret is retained only for mock mode or the explicitly
                    enabled jury build. Normal real deployments never expose a
                    generated second-factor code in the browser. */}
                {(IS_MOCK_MODE || JURY_DEMO_ROLE_SHORTCUTS) &&
                  step === "code" &&
                  demo.mfaSecret() && (
                  <DemoCodeHint secret={demo.mfaSecret()!} />
                )}
                {error && <p className="text-[12px] text-fog">{error}</p>}

                <Button type="submit" variant="ghost" disabled={busy} className="w-full">
                  {busy ? "Проверка…" : "Войти"}
                </Button>

                <button
                  type="button"
                  onClick={() => {
                    setError(null);
                    setStep(step === "code" ? "recovery" : "code");
                  }}
                  className="w-full text-center text-[12px] text-voltage-blue hover:underline"
                >
                  {step === "code"
                    ? "Использовать код восстановления"
                    : "Ввести код из приложения"}
                </button>

                {/* Without this, an enrolled browser can never reach the QR
                    screen again — login jumps straight to the code prompt and
                    the enrolment step looks like it disappeared. */}
                {IS_MOCK_MODE && (
                  <button
                    type="button"
                    onClick={() => {
                      demo.clearMfa();
                      setError(null);
                      setCode("");
                      setRecoveryCode("");
                      setEnrollment(null);
                      setCodesSaved(false);
                      setStep("credentials");
                    }}
                    className="w-full text-center text-[11px] text-smoke hover:text-fog"
                  >
                    Демо · сбросить привязку и показать QR заново
                  </button>
                )}

                {/* The enrolment lives on the server, so this genuinely asks
                    the server to drop it. The endpoint answers 403 unless the
                    backend was started with HEMOSCAN_ALLOW_MFA_SELF_RESET, so
                    the button cannot become a way past MFA in a deployment. */}
                {(DEV_HELPERS || JURY_DEMO_ROLE_SHORTCUTS) && !IS_MOCK_MODE && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void resetBinding()}
                    className="w-full text-center text-[11px] text-smoke hover:text-fog disabled:opacity-50"
                  >
                    Потеряли аутентификатор? Сбросить привязку и показать QR заново
                  </button>
                )}
              </form>

              {step === "recovery" && (
                <p className="mt-5 text-[11px] leading-relaxed text-smoke">
                  Каждый код восстановления одноразовый. После использования он
                  удаляется, а событие фиксируется в журнале аудита.
                </p>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
