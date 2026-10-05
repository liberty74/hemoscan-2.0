import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Page } from "../components/layout/AppShell";
import { Button, Chip, Empty, Loading, Notice, StatusBadge, Table, Td, Th } from "../components/ui";
import { api } from "../lib/api";
import { untilDue } from "../lib/format";
import { useSession } from "../store/session";
import type { TaskPriority, TaskStatus, TaskType } from "../lib/types";

const TYPE_LABEL: Record<TaskType, string> = {
  critical_review: "Критическая проверка",
  manual_review: "Ручная проверка",
  repeat_smear: "Повторный мазок",
  quality_check: "Контроль качества",
};

const STATUS_LABEL: Record<TaskStatus, string> = {
  open: "открыта",
  in_progress: "в работе",
  done: "выполнена",
  cancelled: "отменена",
};

const PRIORITY_LABEL: Record<TaskPriority, string> = {
  urgent: "срочно",
  normal: "обычный",
  low: "низкий",
};

export function Tasks() {
  const queryClient = useQueryClient();
  const { user, can } = useSession();

  const tasks = useQuery({ queryKey: ["tasks"], queryFn: () => api.listTasks() });
  const cases = useQuery({ queryKey: ["cases"], queryFn: () => api.listCases() });

  const claim = useMutation({
    mutationFn: (taskId: string) => api.claimTask(taskId),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["tasks"] }),
  });

  if (tasks.isLoading) {
    return (
      <Page title="Задачи">
        <Loading />
      </Page>
    );
  }

  const items = tasks.data?.items ?? [];

  return (
    <Page
      title="Задачи"
      subtitle="Работа, которую лаборатория должна кейсу. Задачи создаёт воркер из запечатанного результата консенсуса."
    >
      <div className="mb-5">
        <Notice>
          Задача, привязанная к тревоге, не закрывается кнопкой — она снимается
          подачей врачебного решения по кейсу. Иначе Red-кейс потерял бы своё
          обязательство без клинической записи.
        </Notice>
      </div>

      {items.length === 0 ? (
        <Empty>Открытых задач нет</Empty>
      ) : (
        <div className="rounded-lg border border-slate-elevated bg-graphite-card px-5 pt-4">
          <Table>
            <thead>
              <tr>
                <Th>Приоритет</Th>
                <Th>Задача</Th>
                <Th>Кейс</Th>
                <Th>Тип</Th>
                <Th>Статус</Th>
                <Th>Исполнитель</Th>
                <Th>Срок</Th>
                <Th />
              </tr>
            </thead>
            <tbody>
              {items.map((task) => {
                const relatedCase = cases.data?.items.find((c) => c.id === task.case_pk);
                const due = untilDue(task.due_at);
                const mine = task.assigned_to_user_id === user?.id;
                return (
                  <tr key={task.id} className="transition-colors hover:bg-slate-elevated">
                    <Td>
                      <span
                        className="font-mono text-[11px] uppercase tracking-[0.05em]"
                        style={
                          task.priority === "urgent"
                            ? { color: "var(--color-consensus-red)" }
                            : { color: "var(--color-fog)" }
                        }
                      >
                        {PRIORITY_LABEL[task.priority]}
                      </span>
                    </Td>
                    <Td className="max-w-[280px]">
                      <div className="truncate text-[13px] text-bone">{task.title}</div>
                      {task.detail && (
                        <div className="mt-0.5 truncate text-[11px] text-smoke">{task.detail}</div>
                      )}
                    </Td>
                    <Td>
                      {relatedCase ? (
                        <Link
                          to={`/app/cases/${relatedCase.case_id}`}
                          className="flex items-center gap-2"
                        >
                          <StatusBadge status={relatedCase.consensus_status} size="sm" />
                          <span className="font-mono text-[11px] text-fog hover:text-bone">
                            {relatedCase.case_id}
                          </span>
                        </Link>
                      ) : (
                        <span className="font-mono text-[11px] text-smoke">—</span>
                      )}
                    </Td>
                    <Td className="text-[12px] text-fog">{TYPE_LABEL[task.task_type]}</Td>
                    <Td>
                      <Chip>{STATUS_LABEL[task.status]}</Chip>
                    </Td>
                    <Td className="text-[12px] text-fog">
                      {task.assigned_to_user_id ? (mine ? "вы" : "назначена") : "общая очередь"}
                    </Td>
                    <Td>
                      <span
                        className="font-mono text-[11px]"
                        style={{
                          color: due.overdue ? "var(--color-consensus-red)" : "var(--color-smoke)",
                        }}
                      >
                        {due.text}
                      </span>
                    </Td>
                    <Td className="text-right">
                      {can("task:claim") && task.status === "open" && (
                        <Button
                          variant="quiet"
                          disabled={claim.isPending}
                          onClick={() => claim.mutate(task.id)}
                        >
                          Взять
                        </Button>
                      )}
                      {task.status === "in_progress" && relatedCase && (
                        <Link
                          to={`/app/cases/${relatedCase.case_id}`}
                          className="text-[12px] text-voltage-blue hover:underline"
                        >
                          Разобрать →
                        </Link>
                      )}
                    </Td>
                  </tr>
                );
              })}
            </tbody>
          </Table>
          <div className="py-4 text-[11px] text-smoke">
            Автоматически созданные задачи не назначены никому: система не знает,
            кто на смене, а видимая общая очередь лучше угаданного исполнителя.
          </div>
        </div>
      )}
    </Page>
  );
}
