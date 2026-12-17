import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useState } from "react";
import { useCopilotUIStore } from "../../../../store";
import { defaultWorkspaceFileUrl } from "../../../ChatMessagesContainer/helpers";
import { useChatTasks } from "../../ChatTasksContext";
import { canTrackAgain, cardFacts, withoutFiles } from "../../cardFacts";
import {
  cardStatus,
  overlayLiveSteps,
  personOf,
  recordSteps,
  teammatesFor,
} from "../../helpers";
import { cancelInfo } from "../../cancelInfo";
import { useTaskActions } from "../../useTaskActions";
import { useTaskEmailOn } from "../../useTaskEmailOn";
import { useTaskResultActions } from "../../useTaskResultActions";

/** The card's props, from the task record and what is true right now: the
 *  latest turn's ticks, whether the chat runs, who else is on the team. A
 *  file the reply right above already shows is left out of the result. */
export function useChatTaskCard(view: TaskView, filesAbove: string[] = []) {
  const tasks = useChatTasks();
  const actions = useTaskActions();
  const results = useTaskResultActions();
  const openArtifact = useCopilotUIStore((state) => state.openArtifact);
  const emailOn = useTaskEmailOn();
  // Said until the list is read again; the list has the last word.
  const [stoppedHere, setStoppedHere] = useState(false);
  const chatRunning = tasks?.chatRunning ?? false;
  const roster = tasks?.roster ?? new Map();
  const live = tasks?.live?.taskId === view.id ? tasks.live.todos : null;
  const status = cardStatus(
    view,
    chatRunning,
    overlayLiveSteps(recordSteps(view.steps), live),
  );
  const cancel = cancelInfo(view, roster, stoppedHere);

  async function handleStopTracking() {
    if (await actions.stopTracking(view)) setStoppedHere(true);
  }

  function handleReassign(expertId: string) {
    const name = tasks?.team.find((member) => member.id === expertId)?.name;
    void actions.reassignTask(view, expertId, name ?? "them");
  }

  function handleOpenFile(fileId: string) {
    const file = view.result?.files?.find((item) => item.id === fileId);
    openArtifact({
      id: fileId,
      title: file?.name ?? "File",
      mimeType: null,
      sourceUrl: defaultWorkspaceFileUrl(fileId),
      origin: "agent",
    });
  }

  const untracked = view.cancel_reason === "untracked";
  const facts = cardFacts(view, status, live);
  return {
    ...facts,
    result: withoutFiles(facts.result, filesAbove),
    person: personOf(view.expert, roster),
    status,
    // Worked on only while a reply runs, which ends with its stream; the
    // chat's status as last read lags that end.
    isLive: tasks?.replyRunning ?? false,
    emailOn,
    cancelReason: cancel.reason,
    movedTo: cancel.movedTo,
    teammates: teammatesFor(tasks?.team ?? [], view),
    answeringNextStep: results.answeringNextStep,
    isTracking: actions.isTracking,
    isRetrying: results.isRetrying,
    onRetry:
      chatRunning || !results.canRetry
        ? undefined
        : () => void results.retry(view),
    onAcceptNextStep: () => void results.answerNextStep(view, true),
    onDeclineNextStep: () => void results.answerNextStep(view, false),
    onOpenFile: handleOpenFile,
    onReassign: handleReassign,
    onStopTracking: () => void handleStopTracking(),
    onSeen: () => results.markSeen(view),
    onTrack:
      untracked && canTrackAgain(tasks?.tasks)
        ? () => void actions.trackChat(view.session_id, view.id)
        : undefined,
  };
}
