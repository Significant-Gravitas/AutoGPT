import { useListChatTasks } from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { okData } from "@/app/api/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useEffect, useRef, useState } from "react";
import { isClosedTask } from "./helpers";

// The keeper reads the chat after each turn, within its 20 s budget; follow
// it for a little longer than that, then stop asking.
export const KEEPER_FOLLOW_MS = 25_000;
const KEEPER_POLL_MS = 2_000;
// A task handed to another chat moves there without a stream here.
const POINTER_POLL_MS = 30_000;
const NO_TASKS: TaskView[] = [];

interface Args {
  sessionId: string;
  enabled: boolean;
  /** The chat runs a turn now, here or on the server. */
  chatRunning: boolean;
}

/** The chat's tasks and the tasks it handed out. Read again when a turn
 *  ends, then every few seconds while the keeper may still be writing, and
 *  now and then while a handed-out task is open. */
export function useChatTasksQuery({ sessionId, enabled, chatRunning }: Args) {
  const [followUntil, setFollowUntil] = useState<number | null>(null);
  const wasRunning = useRef(chatRunning);

  const query = useListChatTasks(sessionId, {
    query: {
      enabled: enabled && Boolean(sessionId),
      select: okData,
      // A chat whose tasks are off for this person answers 404: no tasks.
      retry: (count, error) => !isNotFound(error) && count < 1,
      refetchInterval: (current) => {
        if (followUntil !== null && Date.now() < followUntil)
          return KEEPER_POLL_MS;
        const data = okData(current.state.data);
        const openPointer = data?.pointers.some((view) => !isClosedTask(view));
        return openPointer ? POINTER_POLL_MS : false;
      },
    },
  });

  const { refetch } = query;
  useEffect(() => {
    const ended = wasRunning.current && !chatRunning;
    wasRunning.current = chatRunning;
    if (!ended || !enabled) return;
    setFollowUntil(Date.now() + KEEPER_FOLLOW_MS);
    refetch();
  }, [chatRunning, enabled, refetch]);

  useEffect(() => {
    if (followUntil === null) return;
    const timer = setTimeout(
      () => setFollowUntil(null),
      Math.max(0, followUntil - Date.now()),
    );
    return () => clearTimeout(timer);
  }, [followUntil]);

  const notFound = isNotFound(query.error);
  return {
    tasks: query.data?.tasks ?? NO_TASKS,
    pointers: query.data?.pointers ?? NO_TASKS,
    isLoading: query.isLoading,
    isLoaded: query.isSuccess || notFound,
    isError: query.isError && !notFound,
    error: notFound ? null : query.error,
    refetch,
  };
}

function isNotFound(error: unknown) {
  return error instanceof ApiError && error.status === 404;
}
