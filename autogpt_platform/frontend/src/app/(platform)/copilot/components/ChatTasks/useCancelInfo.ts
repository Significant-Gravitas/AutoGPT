import { useGetTask } from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { okData } from "@/app/api/helpers";
import type { ExpertIdentityMap } from "../../useExpertMap";
import type {
  ExpertTaskCancelReason,
  ExpertTaskMove,
} from "../ExpertTaskCard/helpers";

interface CancelInfo {
  reason: ExpertTaskCancelReason;
  movedTo: ExpertTaskMove | null;
}

const CANCELLED: CancelInfo = { reason: "cancelled", movedTo: null };

/** Why a task closed without finishing: tracking stopped, given to someone
 *  else (and who has it now), or cancelled. The list does not say, so a
 *  cancelled card reads its log once. */
export function useCancelInfo(
  view: TaskView,
  enabled: boolean,
  roster: ExpertIdentityMap,
): CancelInfo {
  const { data } = useGetTask(view.id, {
    query: { enabled, select: okData, staleTime: Infinity },
  });
  const events = data?.events ?? [];
  const reason = events.find((event) => event.kind === "cancelled")?.data
    ?.reason;
  if (reason === "untracked") return { reason: "untracked", movedTo: null };
  const moved = events.find((event) => event.kind === "reassigned")?.data;
  if (reason !== "reassigned" || !moved) return CANCELLED;
  const sessionId = text(moved.to_session_id);
  const expertId = text(moved.to_expert_id);
  const taskId = text(moved.to_task_id);
  if (!sessionId) return CANCELLED;
  const name = (expertId && roster.get(expertId)?.name) || "a teammate";
  const anchor = taskId ? `#task-${taskId}` : "";
  return {
    reason: "reassigned",
    movedTo: {
      name,
      chatHref: `/copilot?sessionId=${encodeURIComponent(sessionId)}${anchor}`,
    },
  };
}

function text(value: unknown) {
  return typeof value === "string" && value ? value : null;
}
