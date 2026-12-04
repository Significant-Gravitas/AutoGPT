import { useGetTask } from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { TaskEventView } from "@/app/api/__generated__/models/taskEventView";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { okData } from "@/app/api/helpers";
import type { ExpertIdentityMap } from "../../useExpertMap";
import type {
  ExpertTaskCancelReason,
  ExpertTaskMove,
} from "../ExpertTaskCard/helpers";

interface Args {
  view: TaskView;
  enabled: boolean;
  roster: ExpertIdentityMap;
  /** What to say until the log is read: this card stopped tracking it. */
  stoppedHere?: boolean;
}

/** Why a task closed without finishing: tracking stopped, given to someone
 *  else (and who has it now), or cancelled. The list does not say, so a
 *  cancelled card reads its log; `known` once it has. Whatever this card
 *  did, the log has the last word: another tab may have closed it first. */
export function useCancelInfo({ view, enabled, roster, stoppedHere }: Args) {
  const { data } = useGetTask(view.id, {
    query: { enabled, select: okData, staleTime: Infinity },
  });
  if (!data) {
    const reason: ExpertTaskCancelReason = stoppedHere
      ? "untracked"
      : "cancelled";
    return { reason, movedTo: null, known: false };
  }
  return { ...readCancel(data.events ?? [], roster), known: true };
}

function readCancel(
  events: TaskEventView[],
  roster: ExpertIdentityMap,
): { reason: ExpertTaskCancelReason; movedTo: ExpertTaskMove | null } {
  const reason = events.find((event) => event.kind === "cancelled")?.data
    ?.reason;
  if (reason === "untracked") return { reason: "untracked", movedTo: null };
  const moved = events.find((event) => event.kind === "reassigned")?.data;
  const sessionId = moved ? text(moved.to_session_id) : null;
  if (reason !== "reassigned" || !sessionId)
    return { reason: "cancelled", movedTo: null };
  const expertId = text(moved?.to_expert_id);
  const taskId = text(moved?.to_task_id);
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
