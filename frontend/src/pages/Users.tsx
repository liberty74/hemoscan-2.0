import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { KeyRound, ShieldCheck, UserPlus } from "lucide-react";
import { useState } from "react";
import { Page } from "../components/layout/AppShell";
import {
  Button,
  Card,
  Chip,
  Empty,
  Field,
  Loading,
  Notice,
  SectionTitle,
  Table,
  Td,
  Th,
  inputClass,
} from "../components/ui";
import { api, ApiError } from "../lib/api";
import { MFA_REQUIRED_ROLES, ROLE_DESCRIPTION } from "../lib/mock";
import { useSession } from "../store/session";
import type { UserRole } from "../lib/types";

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
  lab_director: "Заведующий лабораторией",
  ml_engineer: "ML-инженер",
  admin: "Администратор",
  auditor: "Аудитор",
};

const MIN_PASSWORD = 12;

/**
 * Account administration — the frontend for POST /api/auth/users.
 *
 * New accounts are always created inside the administrator's own organization;
 * there is no tenant selector, because the backend derives it from the caller
 * and would ignore one.
 */
export function Users() {
  const queryClient = useQueryClient();
  const { user, can } = useSession();

  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState<UserRole>("lab_tech");
  const [created, setCreated] = useState<string | null>(null);

  const users = useQuery({ queryKey: ["users"], queryFn: () => api.listUsers() });

  const create = useMutation({
    mutationFn: () => api.createUser({ email, full_name: fullName, password, role }),
    onSuccess: (result) => {
      setCreated(result.email);
      setEmail("");
      setFullName("");
      setPassword("");
      void queryClient.invalidateQueries({ queryKey: ["users"] });
    },
  });

  const reset = useMutation({
    mutationFn: (userId: string) => api.resetMfa(userId),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["users"] }),
  });

  if (!can("user:manage")) {
    return (
      <Page title="Пользователи">
        <Notice tone="limitation">
          Ваша роль не управляет учётными записями. Это право есть только у
          администратора.
        </Notice>
      </Page>
    );
  }

  const passwordOk = password.length >= MIN_PASSWORD;
  const ready = email.includes("@") && fullName.trim() && passwordOk;

  return (
    <Page
      title="Пользователи"
      subtitle="Учётные записи вашей организации. Первый администратор создаётся локальной командой, а не через интерфейс."
    >
      <div className="grid gap-6 lg:grid-cols-[1fr_400px]">
        <div>
          {users.isLoading ? (
            <Loading />
          ) : !users.data?.length ? (
            <Empty>Пользователей нет</Empty>
          ) : (
            <div className="rounded-lg border border-slate-elevated bg-graphite-card px-5 pt-4">
              <Table>
                <thead>
                  <tr>
                    <Th>Пользователь</Th>
                    <Th>Роль</Th>
                    <Th>MFA</Th>
                    <Th>Статус</Th>
                    <Th className="text-right">Действия</Th>
                  </tr>
                </thead>
                <tbody>
                  {users.data.map((member) => (
                    <tr key={member.id} className="transition-colors hover:bg-slate-elevated">
                      <Td>
                        <div className="text-[13px] text-bone">{member.full_name}</div>
                        <div className="font-mono text-[11px] text-smoke">{member.email}</div>
                      </Td>
                      <Td>
                        <div className="text-[12px] text-fog">{ROLE_NAME[member.role]}</div>
                        <div className="font-mono text-[10px] text-smoke">
                          {member.permissions.length} прав
                        </div>
                      </Td>
                      <Td>
                        {member.mfa_required ? (
                          member.mfa_enabled ? (
                            <span className="flex items-center gap-1.5 text-[12px] text-fog">
                              <ShieldCheck size={13} strokeWidth={1.5} />
                              привязана
                            </span>
                          ) : (
                            <span className="text-[12px] text-bone">не привязана</span>
                          )
                        ) : (
                          <span className="text-[12px] text-smoke">не требуется</span>
                        )}
                      </Td>
                      <Td>
                        <Chip>{member.is_active ? "активен" : "отключён"}</Chip>
                      </Td>
                      <Td className="text-right">
                        {member.mfa_enabled && member.id !== user?.id && (
                          <Button
                            variant="quiet"
                            disabled={reset.isPending}
                            onClick={() => {
                              if (
                                confirm(
                                  `Сбросить MFA для ${member.email}?\n\nВсе активные сессии этого пользователя перестанут работать немедленно, и он будет обязан привязать аутентификатор заново. Событие попадёт в журнал аудита.`,
                                )
                              ) {
                                reset.mutate(member.id);
                              }
                            }}
                          >
                            <KeyRound size={12} strokeWidth={1.5} />
                            Сбросить MFA
                          </Button>
                        )}
                      </Td>
                    </tr>
                  ))}
                </tbody>
              </Table>
              <p className="py-4 text-[11px] leading-relaxed text-smoke">
                Сброс MFA — самое полезное действие для злоумышленника,
                захватившего учётную запись администратора, поэтому оно
                записывается в аудит вместе с email и ролью цели, а токены
                пользователя перестают действовать сразу же.
              </p>
            </div>
          )}
        </div>

        {/* ----------------------------------------------------- create form */}
        <div className="space-y-4">
          <Card>
            <SectionTitle hint="Учётная запись создаётся в вашей организации.">
              Новая учётная запись
            </SectionTitle>

            <div className="space-y-4">
              <Field label="Email">
                <input
                  className={inputClass}
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="doctor@lab.local"
                />
              </Field>

              <Field label="Имя">
                <input
                  className={inputClass}
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Айгерим Сериковна"
                />
              </Field>

              <Field
                label="Пароль"
                hint={
                  passwordOk || !password
                    ? `Минимум ${MIN_PASSWORD} символов. Хранится только в виде хеша Argon2id.`
                    : `Слишком короткий: ${password.length} из ${MIN_PASSWORD}.`
                }
              >
                <input
                  className={inputClass}
                  type="text"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="длинная-парольная-фраза"
                />
              </Field>

              <div>
                <span className="label-caps">Роль</span>
                <div className="mt-2 space-y-1">
                  {ROLES.map((option) => (
                    <label
                      key={option}
                      className={`flex cursor-pointer items-start gap-2.5 rounded-md border px-3 py-2 text-[13px] transition-colors ${
                        role === option
                          ? "border-bone/60 bg-slate-elevated text-bone"
                          : "border-slate-elevated text-fog hover:text-bone"
                      }`}
                    >
                      <input
                        type="radio"
                        name="role"
                        className="mt-1 accent-[#2b7fff]"
                        checked={role === option}
                        onChange={() => setRole(option)}
                      />
                      <span>
                        {ROLE_NAME[option]}
                        {MFA_REQUIRED_ROLES.includes(option) && (
                          <span className="ml-1.5 font-mono text-[9px] uppercase tracking-[0.08em] text-smoke">
                            MFA обязателен
                          </span>
                        )}
                      </span>
                    </label>
                  ))}
                </div>
                <p className="mt-2.5 text-[11px] leading-relaxed text-smoke">
                  {ROLE_DESCRIPTION[role]}
                </p>
              </div>

              {create.isError && (
                <Notice tone="limitation">
                  {create.error instanceof ApiError
                    ? create.error.message
                    : "Не удалось создать пользователя."}
                </Notice>
              )}
              {created && <Notice>Учётная запись {created} создана.</Notice>}

              <Button
                variant="ghost"
                className="w-full"
                disabled={!ready || create.isPending}
                onClick={() => create.mutate()}
              >
                <UserPlus size={13} strokeWidth={1.5} />
                {create.isPending ? "Создание…" : "Создать"}
              </Button>
            </div>
          </Card>

          <Notice>
            При первом входе роль с пометкой «MFA обязателен» не получит рабочий
            токен, пока не привяжет аутентификатор: сервер вернёт
            <code className="mx-1 text-fog">tokens: null</code> и короткоживущий
            challenge-токен.
          </Notice>

          <Card>
            <SectionTitle>Первый администратор</SectionTitle>
            <p className="text-[12px] leading-relaxed text-fog">
              Создаётся локальной командой на сервере, а не через этот экран —
              иначе в API пришлось бы держать открытый маршрут создания
              пользователей.
            </p>
            <pre className="mt-3 overflow-x-auto rounded-md bg-obsidian p-3 font-mono text-[11px] leading-relaxed text-fog">
{`python scripts\\bootstrap_backend.py \`
  --email admin@lab.local`}
            </pre>
          </Card>
        </div>
      </div>
    </Page>
  );
}
