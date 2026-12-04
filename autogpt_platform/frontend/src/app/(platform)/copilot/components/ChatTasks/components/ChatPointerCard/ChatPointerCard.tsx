"use client";

import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { TaskPointerCard } from "../../../ExpertTaskCard/components/TaskPointerCard/TaskPointerCard";
import { useChatTasks } from "../../ChatTasksContext";
import {
  cardStatus,
  currentLine,
  personOf,
  taskCardId,
  taskChatHref,
  teammatesFor,
} from "../../helpers";
import { useCancelInfo } from "../../useCancelInfo";
import { useTaskActions } from "../../useTaskActions";

interface Props {
  view: TaskView;
}

const OTTO = { id: "otto", name: "Otto", role: "Head of AI", avatarUrl: null };

/** In the chat that handed the work over: who has it, where it stands, and
 *  the way to their chat, where the task's own card is. */
export function ChatPointerCard({ view }: Props) {
  const tasks = useChatTasks();
  const actions = useTaskActions();
  const roster = tasks?.roster ?? new Map();
  const expert = personOf(view.expert, roster) ?? OTTO;
  // The other chat's turns are not streamed here: the server's word stands.
  const status = cardStatus(view, false);
  const cancel = useCancelInfo(view, status === "cancelled", roster);

  function handleReassign(expertId: string) {
    const name = tasks?.team.find((member) => member.id === expertId)?.name;
    actions.reassignTask(view, expertId, name ?? "them");
  }

  return (
    <TaskPointerCard
      id={taskCardId(view.id)}
      title={view.title}
      expert={expert}
      status={status}
      currentLine={currentLine(view, status, null)}
      stuckReason={view.waiting_on || view.standing || null}
      cancelReason={cancel.reason}
      chatHref={taskChatHref(view)}
      teammates={teammatesFor(tasks?.team ?? [], view.expert?.id)}
      onReassign={handleReassign}
      onStopTracking={() => actions.stopTracking(view)}
    />
  );
}
