"use client";

import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { ExpertTaskCard } from "../../../ExpertTaskCard/ExpertTaskCard";
import { taskCardId } from "../../helpers";
import { useSeenWhenShown } from "../../useSeenWhenShown";
import { TaskAskSlot } from "../TaskAskSlot/TaskAskSlot";
import { useChatTaskCard } from "./useChatTaskCard";

interface Props {
  view: TaskView;
  /** Files the reply right above already shows: one file row in the chat. */
  filesAbove?: string[];
}

/** A task in its own chat, wired to the record, the running turn and the
 *  approvals it waits on. */
export function ChatTaskCard({ view, filesAbove = [] }: Props) {
  const card = useChatTaskCard(view, filesAbove);
  const seenRef = useSeenWhenShown(card.unseenResult, card.onSeen);
  return (
    <div ref={seenRef} className="flex w-full">
      <ExpertTaskCard
        id={taskCardId(view.id)}
        title={view.title}
        expert={card.person}
        status={card.status}
        isLive={card.isLive}
        emailOn={card.emailOn}
        steps={card.steps}
        currentLine={card.line}
        ask={card.hasAsk ? <TaskAskSlot view={view} /> : undefined}
        decided={card.decided}
        result={card.result}
        nextStep={card.nextStep}
        stuckReason={card.stuckReason}
        cancelReason={card.cancelReason}
        movedTo={card.movedTo}
        nextRun={card.nextRun}
        teammates={card.teammates}
        answeringNextStep={card.answeringNextStep}
        isTracking={card.isTracking}
        isRetrying={card.isRetrying}
        onRetry={card.onRetry}
        onAcceptNextStep={card.onAcceptNextStep}
        onDeclineNextStep={card.onDeclineNextStep}
        onOpenFile={card.onOpenFile}
        onReassign={card.onReassign}
        onStopTracking={card.onStopTracking}
        onTrack={card.onTrack}
      />
    </div>
  );
}
