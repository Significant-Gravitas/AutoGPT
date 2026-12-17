"use client";

import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useState } from "react";
import { TaskPointerCard } from "../../../ExpertTaskCard/components/TaskPointerCard/TaskPointerCard";
import { personName } from "../../../ExpertTaskCard/helpers";
import { useChatTasks } from "../../ChatTasksContext";
import {
  cardStatus,
  currentLine,
  nextStepOf,
  personOf,
  resultOf,
  taskCardId,
  taskChatHref,
  teammatesFor,
} from "../../helpers";
import { isUnseenResult } from "../../asks";
import { cancelInfo } from "../../cancelInfo";
import { stuckReasonOf } from "../../cardFacts";
import { useSeenWhenShown } from "../../useSeenWhenShown";
import { useTaskActions } from "../../useTaskActions";
import { useTaskResultActions } from "../../useTaskResultActions";

interface Props {
  view: TaskView;
}

/** In the chat that handed the work over: who has it, where it stands, and
 *  the way to their chat, where the task's own card is. A finished task's
 *  result shown here counts as seen. */
export function ChatPointerCard({ view }: Props) {
  const tasks = useChatTasks();
  const actions = useTaskActions();
  const results = useTaskResultActions();
  const seenRef = useSeenWhenShown(isUnseenResult(view), () =>
    results.markSeen(view),
  );
  const [stoppedHere, setStoppedHere] = useState(false);
  const roster = tasks?.roster ?? new Map();
  // The other chat's turns are not streamed here: the server's word stands.
  const status = cardStatus(view, false);
  const cancel = cancelInfo(view, roster, stoppedHere);
  const expert = personOf(view.expert, roster);

  function handleReassign(expertId: string) {
    const name = tasks?.team.find((member) => member.id === expertId)?.name;
    void actions.reassignTask(view, expertId, name ?? "them");
  }

  async function handleStopTracking() {
    if (await actions.stopTracking(view)) setStoppedHere(true);
  }

  // Tracked again from here, the task's pointer takes this card's place.
  function handleTrack() {
    if (!tasks) return;
    void actions.trackChat(view.session_id, view.id, {
      fromSessionId: tasks.sessionId,
      ownerName: personName(expert),
    });
  }

  return (
    <div ref={seenRef} className="flex w-full">
      <TaskPointerCard
        id={taskCardId(view.id)}
        title={view.title}
        expert={expert}
        status={status}
        currentLine={currentLine(view, status, null, "fact")}
        resultLine={resultOf(view)?.lead || null}
        nextStep={nextStepOf(view)}
        answeringNextStep={results.answeringNextStep}
        onAcceptNextStep={() => void results.answerNextStep(view, true)}
        onDeclineNextStep={() => void results.answerNextStep(view, false)}
        stuckReason={stuckReasonOf(view)}
        cancelReason={cancel.reason}
        chatHref={taskChatHref(view)}
        isLive={Boolean(view.chat_running)}
        teammates={teammatesFor(tasks?.team ?? [], view)}
        onReassign={handleReassign}
        onStopTracking={() => void handleStopTracking()}
        onTrack={view.cancel_reason === "untracked" ? handleTrack : undefined}
        isTracking={actions.isTracking}
      />
    </div>
  );
}
