"use client";

import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useState } from "react";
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

/** In the chat that handed the work over: who has it, where it stands, and
 *  the way to their chat, where the task's own card is. */
export function ChatPointerCard({ view }: Props) {
  const tasks = useChatTasks();
  const actions = useTaskActions();
  const [stoppedHere, setStoppedHere] = useState(false);
  const roster = tasks?.roster ?? new Map();
  // The other chat's turns are not streamed here: the server's word stands.
  const status = cardStatus(view, false);
  const enabled = status === "cancelled";
  const cancel = useCancelInfo({ view, enabled, roster, stoppedHere });

  function handleReassign(expertId: string) {
    const name = tasks?.team.find((member) => member.id === expertId)?.name;
    void actions.reassignTask(view, expertId, name ?? "them");
  }

  async function handleStopTracking() {
    if (await actions.stopTracking(view)) setStoppedHere(true);
  }

  return (
    <TaskPointerCard
      id={taskCardId(view.id)}
      title={view.title}
      expert={personOf(view.expert, roster)}
      status={status}
      currentLine={currentLine(view, status, null)}
      stuckReason={view.waiting_on || view.standing || null}
      cancelReason={cancel.reason}
      chatHref={taskChatHref(view)}
      teammates={teammatesFor(tasks?.team ?? [], view)}
      onReassign={handleReassign}
      onStopTracking={() => void handleStopTracking()}
    />
  );
}
