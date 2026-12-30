import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { ExpertIdentityMap } from "../../useExpertMap";
import type {
  ExpertTaskCancelReason,
  ExpertTaskMove,
} from "../ExpertTaskCard/helpers";
import { taskChatHref } from "./helpers";

interface CancelInfo {
  reason: ExpertTaskCancelReason;
  movedTo: ExpertTaskMove | null;
}

/** Why a task closed without finishing, as the task list says: tracking
 *  stopped, given to someone else (and who has it now), or cancelled. A
 *  card that stopped tracking says so until the list is read again. */
export function cancelInfo(
  view: TaskView,
  roster: ExpertIdentityMap,
  stoppedHere = false,
): CancelInfo {
  if (view.cancel_reason === "untracked") {
    return { reason: "untracked", movedTo: null };
  }
  const moved = view.cancel_reason === "reassigned" ? view.moved_to : null;
  if (moved) {
    const name =
      (moved.expert_id && roster.get(moved.expert_id)?.name) ||
      moved.expert_name ||
      "a teammate";
    const chatHref = taskChatHref({
      id: moved.task_id,
      session_id: moved.session_id,
      organization_id: moved.organization_id,
      team_id: moved.team_id,
    });
    return { reason: "reassigned", movedTo: { name, chatHref } };
  }
  if (!view.cancel_reason && stoppedHere) {
    return { reason: "untracked", movedTo: null };
  }
  return { reason: "cancelled", movedTo: null };
}
