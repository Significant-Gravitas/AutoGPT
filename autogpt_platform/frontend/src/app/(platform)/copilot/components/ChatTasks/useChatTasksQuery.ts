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
// A task can start during a reply, while the turn runs: read for it until
// the chat has an open task, whose card then ticks from the stream. A
// sign-in the reply shows needs the person at once, which the stream does
// not say: read for it too while the reply runs.
const STARTING_POLL_MS = 3_000;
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
  /** The latest reply shows a sign-in ("Connect your apps"). */
  signInShown: boolean;
}

/** The chat's tasks and the tasks it handed out. Read every few seconds
 *  while a reply runs and no task is open yet or the reply shows a sign-in,
 *  again when a turn ends, then every few seconds while the keeper may still
 *  be writing, and now and then while a handed-out task is open. */
export function useChatTasksQuery({
  sessionId,
  enabled,
  chatRunning,
  signInShown,
}: Args) {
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
      refetchInterval: (current) => {
        const data = okData(current.state.data);
        return tasksPollInterval(
          data?.pointers,
          Date.now() < followUntil.current,
          { running: chatRunning, tasks: data?.tasks, signInShown },
        );
      },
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

interface ChatNow {
  /** The chat runs a turn now. */
  running: boolean;
  /** The chat's own tasks, as last read. */
  tasks: TaskView[] | undefined;
  /** The running reply shows a sign-in. */
  signInShown?: boolean;
}

/** How often to read the chat's tasks again, or false to stop: after a turn
 *  here while the keeper may still write, while a reply runs in a chat with
 *  no open task yet or shows a sign-in, then while a handed-out task is
 *  open, more often while its own chat runs a turn. */
export function tasksPollInterval(
  pointers: TaskView[] | undefined,
  isFollowingKeeper: boolean,
  chat?: ChatNow,
): number | false {
  if (isFollowingKeeper) return KEEPER_POLL_MS;
  if (chat?.running && (chat.signInShown || !hasOpenTask(chat.tasks))) {
    return STARTING_POLL_MS;
  }
  const open = (pointers ?? []).filter((view) => !isClosedTask(view));
  if (open.some((view) => view.chat_running)) return LIVE_POINTER_POLL_MS;
  return open.length ? POINTER_POLL_MS : false;
}

function hasOpenTask(tasks: TaskView[] | undefined) {
  return (tasks ?? []).some((view) => !isClosedTask(view));
}

function isNotFound(error: unknown) {
  return error instanceof ApiError && error.status === 404;
}
