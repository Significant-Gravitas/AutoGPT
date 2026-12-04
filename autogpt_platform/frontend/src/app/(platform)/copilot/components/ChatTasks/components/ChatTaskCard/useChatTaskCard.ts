import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useState } from "react";
import { useCopilotUIStore } from "../../../../store";
import { defaultWorkspaceFileUrl } from "../../../ChatMessagesContainer/helpers";
import { formatWhen } from "../../../ToolChain/resultHelpers";
import { useChatTasks } from "../../ChatTasksContext";
import {
  cardStatus,
  currentLine,
  decisionOf,
  nextStepOf,
  overlayLiveSteps,
  personOf,
  recordSteps,
  resultOf,
  teammatesFor,
} from "../../helpers";
import { useCancelInfo } from "../../useCancelInfo";
import { useSeenWhenShown } from "../../useSeenWhenShown";
import { useTaskActions } from "../../useTaskActions";

/** The card's props, from the task record and what is true right now: the
 *  running turn's ticks, whether the chat runs, who else is on the team. */
export function useChatTaskCard(view: TaskView) {
  const tasks = useChatTasks();
  const actions = useTaskActions();
  const openArtifact = useCopilotUIStore((state) => state.openArtifact);
  const [stopped, setStopped] = useState(false);
  const chatRunning = tasks?.chatRunning ?? false;
  const roster = tasks?.roster ?? new Map();
  const status = cardStatus(view, chatRunning);
  const live = tasks?.live?.taskId === view.id ? tasks.live.todos : null;
  const person = personOf(view.expert, roster);
  const cancel = useCancelInfo(view, status === "cancelled" && !stopped, roster);
  const seenRef = useSeenWhenShown(status === "done" && !view.seen, () =>
    actions.markSeen(view),
  );

  function handleStopTracking() {
    setStopped(true);
    actions.stopTracking(view);
  }

  function handleReassign(expertId: string) {
    const name = tasks?.team.find((member) => member.id === expertId)?.name;
    actions.reassignTask(view, expertId, name ?? "them");
  }

  function handleOpenFile(fileId: string) {
    const file = view.result?.files?.find((candidate) => candidate.id === fileId);
    openArtifact({
      id: fileId,
      title: file?.name ?? "File",
      mimeType: null,
      sourceUrl: defaultWorkspaceFileUrl(fileId),
      origin: "agent",
    });
  }

  const hasOpenTask = (tasks?.tasks ?? []).some(
    (task) => task.status !== "DONE" && task.status !== "CANCELLED",
  );
  const cancelReason = stopped ? "untracked" : cancel.reason;

  return {
    seenRef,
    person,
    status,
    steps: overlayLiveSteps(recordSteps(view.steps), live),
    line: currentLine(view, status, live),
    decided: decisionOf(view.result),
    result: resultOf(view.result),
    nextStep: nextStepOf(view),
    stuckReason: view.waiting_on || view.standing || null,
    cancelReason,
    movedTo: stopped ? null : cancel.movedTo,
    nextRun: view.next_run_at
      ? formatWhen(new Date(view.next_run_at).toISOString())
      : null,
    teammates: teammatesFor(tasks?.team ?? [], view.expert?.id),
    hasAsk:
      status === "needs_you" &&
      (view.approvals ?? []).some((approval) => approval.waiting),
    isAnsweringNextStep: actions.isAnsweringNextStep,
    isTracking: actions.isTracking,
    onRetry: chatRunning ? undefined : actions.retry,
    onAcceptNextStep: () => actions.answerNextStep(view, true),
    onDeclineNextStep: () => actions.answerNextStep(view, false),
    onOpenFile: handleOpenFile,
    onReassign: handleReassign,
    onStopTracking: handleStopTracking,
    onTrack:
      cancelReason === "untracked" && !hasOpenTask
        ? actions.trackChat
        : undefined,
  };
}
