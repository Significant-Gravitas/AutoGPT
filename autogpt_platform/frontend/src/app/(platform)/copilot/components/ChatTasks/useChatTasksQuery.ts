import { useListChatTasks } from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { okData } from "@/app/api/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useEffect, useRef } from "react";
import { isClosedTask } from "./helpers";

// The keeper reads the chat after each turn, within its 20 s budget; follow
// it for a little longer than that, then stop asking.
export const KEEPER_FOLLOW_MS = 25_000;
const KEEPER_POLL_MS = 2_000;
// A task handed to another chat moves there without a stream here. While
// that chat runs a turn, its pointer's dot pulses, so it is read more often
// and the dot stops within seconds of the turn ending.
const LIVE_POINTER_POLL_MS = 5_000;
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
  // Until when to follow the keeper, read by the poll after each answer.
  const followUntil = useRef(0);
  const wasRunning = useRef(chatRunning);

  const query = useListChatTasks(sessionId, {
    query: {
      enabled: enabled && Boolean(sessionId),
      select: okData,
      // A chat whose tasks are off for this person answers 404: no tasks.
      // Asked once more, as the server's check can time out.
      retry: 1,
      refetchInterval: (current) =>
        tasksPollInterval(
          okData(current.state.data)?.pointers,
          Date.now() < followUntil.current,
        ),
    },
  });

  const { refetch } = query;
  useEffect(() => {
    const ended = wasRunning.current && !chatRunning;
    wasRunning.current = chatRunning;
    if (!ended || !enabled) return;
    followUntil.current = Date.now() + KEEPER_FOLLOW_MS;
    refetch();
  }, [chatRunning, enabled, refetch]);

  const notFound = isNotFound(query.error);
  return {
    tasks: query.data?.tasks ?? NO_TASKS,
    pointers: query.data?.pointers ?? NO_TASKS,
    // Unknown until the list answers, and unknown is no.
    emailReachable: query.data?.email_reachable === true,
    // Answered, or failed for good: a 404 is a chat with no tasks.
    isLoaded: !query.isPending,
    isError: query.isError && !notFound,
    error: notFound ? null : query.error,
    refetch,
  };
}

/** How often to read the chat's tasks again, or false to stop: after a turn
 *  here while the keeper may still write, then while a handed-out task is
 *  open, more often while its own chat runs a turn. */
export function tasksPollInterval(
  pointers: TaskView[] | undefined,
  isFollowingKeeper: boolean,
): number | false {
  if (isFollowingKeeper) return KEEPER_POLL_MS;
  const open = (pointers ?? []).filter((view) => !isClosedTask(view));
  if (open.some((view) => view.chat_running)) return LIVE_POINTER_POLL_MS;
  return open.length ? POINTER_POLL_MS : false;
}

function isNotFound(error: unknown) {
  return error instanceof ApiError && error.status === 404;
}
