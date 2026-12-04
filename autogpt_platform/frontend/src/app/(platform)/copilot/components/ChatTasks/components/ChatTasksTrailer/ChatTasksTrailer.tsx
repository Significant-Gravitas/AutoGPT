"use client";

import { Button } from "@/components/atoms/Button/Button";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { CheckListIcon } from "@hugeicons/core-free-icons";
import { useContext } from "react";
import { CopilotChatActionsContext } from "../../../CopilotChatActionsProvider/useCopilotChatActions";
import { ExpertTaskCardError } from "../../../ExpertTaskCard/components/ExpertTaskCardError/ExpertTaskCardError";
import { ExpertTaskCardSkeleton } from "../../../ExpertTaskCard/components/ExpertTaskCardSkeleton/ExpertTaskCardSkeleton";
import { useChatTasks, type ChatTasksValue } from "../../ChatTasksContext";
import { useTaskActions } from "../../useTaskActions";
import { PlacedCards } from "../PlacedCards/PlacedCards";

/** After the transcript: the card a `#task-<id>` link is waiting for, the
 *  tasks with no row to follow, a failed load, and, in a chat that is not
 *  a task, the way to track it. */
export function ChatTasksTrailer() {
  const tasks = useChatTasks();
  return tasks ? <Trailer tasks={tasks} /> : null;
}

function Trailer({ tasks }: { tasks: ChatTasksValue }) {
  const actions = useTaskActions();
  // The builder's chat edits a workflow; it is never a task of its own.
  const surface = useContext(CopilotChatActionsContext)?.chatSurface;
  const { placement, awaitedTaskId, isError, error } = tasks;
  const canTrack = tasks.canTrack && surface !== "builder";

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
      {canTrack ? (
        <div className="flex">
          <Button
            variant="ghost"
            size="xs"
            tone="quiet"
            leadingIcon={CheckListIcon}
            loading={actions.isTracking}
            onClick={actions.trackChat}
          >
            Track this chat
          </Button>
        </div>
      ) : null}
    </>
  );
}
