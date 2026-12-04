import type { MutableRefObject } from "react";
import type { TurnStatsMap } from "../../helpers/convertChatSessionToUiMessages";
import { useExpertMap } from "../../useExpertMap";
import type { JumpToMessage } from "../ChatMessagesContainer/components/VirtualTranscript/useVirtualTranscript";
import { getLatestTaskList } from "../TaskProgressBar/helpers";
import type { ChatTasksValue } from "./ChatTasksContext";
import { approvalKey } from "./ChatTasksContext";
import { cardStatus, isClosedTask } from "./helpers";
import { placeTasks } from "./placement";
import { quoteUpdates } from "./quotes";
import { isTypedRow, type ChatRow } from "./rowFacts";
import { useChatTasksQuery } from "./useChatTasksQuery";
import { useTaskHash } from "./useTaskHash";
import { useTaskJump } from "./useTaskJump";

export interface ChatTasksArgs {
  sessionId: string;
  /** Every row the chat has loaded, in order. */
  rows: ChatRow[];
  turnStats?: TurnStatsMap;
  /** The chat runs a turn now, here or on the server. */
  chatRunning: boolean;
  jumpRef: MutableRefObject<JumpToMessage | null>;
  hasMore: boolean;
  isLoadingMore: boolean;
  onLoadMore?: () => void;
  compact: boolean;
}

export function useChatTasksState(args: ChatTasksArgs): ChatTasksValue {
  const { sessionId, rows, turnStats, chatRunning, hasMore } = args;
  const query = useChatTasksQuery({ sessionId, enabled: true, chatRunning });
  const { expertsById, activeExperts } = useExpertMap();
  const { tasks, pointers } = query;

  const placement = placeTasks({
    rows,
    sessionId,
    tasks,
    pointers,
    turnStats,
    hasMore,
  });
  const quotes = quoteUpdates({ rows, sessionId, tasks, turnStats });
  const jump = useTaskJump({ ...args, placement });
  const awaitedTaskId = useTaskHash({
    sessionId,
    isLoaded: query.isLoaded && rows.length > 0,
    views: [...tasks, ...pointers],
    jump,
  });

  const openTasks = tasks.filter((view) => !isClosedTask(view));
  const liveTask = chatRunning ? openTasks.at(-1) : undefined;
  const todos = liveTask ? getLatestTaskList(lastAnswer(rows)) : [];

  return {
    sessionId,
    compact: args.compact,
    chatRunning,
    live: liveTask && todos.length > 0 ? { taskId: liveTask.id, todos } : null,
    roster: expertsById,
    team: activeExperts,
    placement,
    quotes,
    onCards: approvalsOnCards(tasks, placement.shown, chatRunning),
    tasks,
    isLoaded: query.isLoaded,
    isError: query.isError,
    error: query.error,
    refetch: query.refetch,
    awaitedTaskId,
    canTrack:
      query.isLoaded &&
      tasks.length === 0 &&
      pointers.length === 0 &&
      !chatRunning &&
      rows.some(isTypedRow) &&
      rows.some((row) => row.role === "assistant"),
    jump,
  };
}

/** The running turn's reply: its newest to-do list is the live one. */
function lastAnswer(rows: ChatRow[]) {
  const last = rows.at(-1);
  return last?.role === "assistant" ? [last] : [];
}

/** The approvals a shown card asks for, so the chat's queue leaves them out. */
function approvalsOnCards(
  tasks: ChatTasksValue["tasks"],
  shown: Set<string>,
  chatRunning: boolean,
) {
  const keys = new Set<string>();
  for (const view of tasks) {
    if (!shown.has(view.id) || cardStatus(view, chatRunning) !== "needs_you")
      continue;
    for (const approval of view.approvals ?? []) {
      if (approval.waiting)
        keys.add(approvalKey(approval.review_id, approval.tool_call_id));
    }
  }
  return keys;
}
