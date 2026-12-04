"use client";

import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { ExpertTaskCardError } from "../../../ExpertTaskCard/components/ExpertTaskCardError/ExpertTaskCardError";
import { ExpertTaskCardSkeleton } from "../../../ExpertTaskCard/components/ExpertTaskCardSkeleton/ExpertTaskCardSkeleton";
import { useChatTasks, type ChatTasksValue } from "../../ChatTasksContext";
import { useScrollRelease } from "../../useScrollRelease";
import { PlacedCards } from "../PlacedCards/PlacedCards";
import { TaskAskPointer } from "../TaskAskPointer/TaskAskPointer";

/** After the transcript: the card a `#task-<id>` link is waiting for, the
 *  tasks with no row to follow, a failed load, and a pointer up to each
 *  card that asks for an answer above the end of the chat. */
export function ChatTasksTrailer() {
  const tasks = useChatTasks();
  return tasks ? <Trailer tasks={tasks} /> : null;
}

interface Props {
  tasks: ChatTasksValue;
}

function Trailer({ tasks }: Props) {
  const { placement, awaitedTaskId, isError, error, asksAbove } = tasks;
  useScrollRelease(tasks.releaseScroll);

  return (
    <>
      {awaitedTaskId ? <ExpertTaskCardSkeleton /> : null}
      {isError ? (
        <ExpertTaskCardError
          context="this chat's tasks"
          status={error instanceof ApiError ? error.status : undefined}
          message={error instanceof Error ? error.message : undefined}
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
          onJump={() => tasks.jump(view, false)}
        />
      ))}
    </>
  );
}
