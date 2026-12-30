import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useRef, useState, type MutableRefObject } from "react";
import type { TurnStatsMap } from "../../helpers/convertChatSessionToUiMessages";
import type { JumpToMessage } from "../ChatMessagesContainer/components/VirtualTranscript/useVirtualTranscript";
import { approvalsOnCards, asksAboveEnd, hiddenAsks } from "./asks";
import { chipFacts } from "./chipFacts";
import { placeTasks } from "./placement";
import { quoteUpdates } from "./quotes";
import { showsSignIn, type ChatRow } from "./rowFacts";
import { useChatTasksQuery } from "./useChatTasksQuery";
import { useLiveTodos } from "./useLiveTodos";
import { useSidebarTitle } from "./useSidebarTitle";
import { useTaskChipLink } from "./useTaskChipLink";
import { useTaskHash } from "./useTaskHash";
import { useTaskJump } from "./useTaskJump";
import { useTaskTeam } from "./useTaskTeam";

export interface ChatTasksArgs {
  /** Tasks are on and the chat is the person's own. */
  enabled: boolean;
  sessionId: string;
  /** Every row the chat renders, in order. */
  rows: ChatRow[];
  /** The chat's last message, whole, before a mid-turn split. */
  lastMessage: ChatRow | undefined;
  turnStats?: TurnStatsMap;
  /** The chat runs a turn now, here or on the server. */
  chatRunning: boolean;
  /** A reply streams here now, or the page is joining one the server runs.
   *  Unlike `chatRunning`, it ends the moment the reply does. */
  replyRunning: boolean;
  /** The chat has scrolled to its end after loading. */
  settled: boolean;
  jumpRef: MutableRefObject<JumpToMessage | null>;
  hasMore: boolean;
  isLoadingMore: boolean;
  onLoadMore?: () => void;
  compact: boolean;
}

/** The chat's tasks for its cards and quotes; null while tasks are off,
 *  which asks for nothing. */
export function useChatTasksState(args: ChatTasksArgs) {
  const { enabled, sessionId, rows, turnStats, chatRunning } = args;
  const query = useChatTasksQuery({
    sessionId,
    enabled,
    chatRunning,
    signInShown: showsSignIn(args.lastMessage),
  });
  const { roster, team } = useTaskTeam(enabled);
  const releaseScroll = useRef<(() => void) | null>(null);
  const scrollArea = useRef<(() => HTMLElement | null) | null>(null);
  const [pointed, setPointed] = useState<string[]>([]);
  const { tasks, pointers } = query;

  const placement = placeTasks({ ...args, tasks, pointers });
  const quotes = quoteUpdates({ rows, sessionId, tasks, turnStats });
  const jump = useTaskJump({
    ...args,
    placement,
    releaseScroll,
    scrollArea,
  });
  const awaitedTaskId = useTaskHash({
    enabled,
    sessionId,
    isLoaded: query.isLoaded && rows.length > 0 && args.settled,
    views: [...tasks, ...pointers],
    jump,
  });
  const live = useLiveTodos({
    tasks,
    chatRunning,
    lastMessage: args.lastMessage,
  });
  useSidebarTitle({ enabled, sessionId, tasks, chatRunning });
  useTaskChipLink({
    enabled,
    compact: args.compact,
    sessionId,
    chip: chipFacts({
      tasks,
      live,
      chatRunning,
      replyRunning: args.replyRunning,
    }),
    tasks,
    jump,
  });

  if (!enabled) return null;
  return {
    sessionId,
    compact: args.compact,
    chatRunning,
    replyRunning: args.replyRunning,
    live,
    roster,
    team,
    placement,
    quotes,
    onCards: approvalsOnCards(tasks, placement, chatRunning),
    asksAbove: uniqueById([
      ...asksAboveEnd(tasks, chatRunning, { rows, placement, quotes }),
      ...hiddenAsks(tasks, placement, chatRunning, pointed),
    ]),
    keepPointer(id: string) {
      setPointed((ids) => (ids.includes(id) ? ids : [...ids, id]));
    },
    tasks,
    emailReachable: query.emailReachable,
    isLoaded: query.isLoaded,
    isError: query.isError,
    error: query.error,
    refetch: query.refetch,
    awaitedTaskId,
    releaseScroll,
    scrollArea,
    jump,
  };
}

function uniqueById(views: TaskView[]) {
  const seen = new Set<string>();
  return views.filter((view) => {
    if (seen.has(view.id)) return false;
    seen.add(view.id);
    return true;
  });
}
