"use client";

import { ExpertTaskCardError } from "../../../ExpertTaskCard/components/ExpertTaskCardError/ExpertTaskCardError";
import { ExpertTaskCardSkeleton } from "../../../ExpertTaskCard/components/ExpertTaskCardSkeleton/ExpertTaskCardSkeleton";
import { isUnseenResult } from "../../asks";
import { useChatTasks, type ChatTasksValue } from "../../ChatTasksContext";
import { useScrollRelease } from "../../useScrollRelease";
import { useTaskResultActions } from "../../useTaskResultActions";
import { PlacedCards } from "../PlacedCards/PlacedCards";
import { TaskAskPointer } from "../TaskAskPointer/TaskAskPointer";

/** After the transcript: the card a `#task-<id>` link is waiting for, the
 *  tasks with no row to follow, a failed load, and a pointer up to each
 *  card that asks for an answer above the end of the chat, or that still
 *  matters on a page of older messages not loaded yet. */
export function ChatTasksTrailer() {
  const tasks = useChatTasks();
  return tasks ? <Trailer tasks={tasks} /> : null;
}

interface Props {
  tasks: ChatTasksValue;
}

function Trailer({ tasks }: Props) {
  const { placement, awaitedTaskId, isError, asksAbove } = tasks;
  const results = useTaskResultActions();
  useScrollRelease(tasks.releaseScroll, tasks.scrollArea);

  return (
    <>
      {awaitedTaskId ? <ExpertTaskCardSkeleton /> : null}
      {isError ? (
        <ExpertTaskCardError
          context="this chat's tasks"
          onRetry={() => tasks.refetch()}
        />
      ) : null}
      {placement.trailing.length > 0 ? (
        <PlacedCards cards={placement.trailing} className="mt-0" />
      ) : null}
      {asksAbove.map((view) => (
        <TaskAskPointer
          key={view.id}
          view={view}
          chatRunning={tasks.chatRunning}
          isUnseen={isUnseenResult(view)}
          onSeen={() => {
            tasks.keepPointer(view.id);
            results.markSeen(view);
          }}
          onJump={() => tasks.jump(view, false)}
        />
      ))}
    </>
  );
}
