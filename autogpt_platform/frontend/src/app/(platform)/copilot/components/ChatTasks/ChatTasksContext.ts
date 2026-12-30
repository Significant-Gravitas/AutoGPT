import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { createContext, useContext, type MutableRefObject } from "react";
import type { ExpertIdentity, ExpertIdentityMap } from "../../useExpertMap";
import type { TodoItem } from "../TaskProgressBar/helpers";
import type { TaskPlacement } from "./placement";
import type { TaskQuoteInfo } from "./quotes";

export interface ChatTasksValue {
  sessionId: string;
  compact: boolean;
  /** The chat runs a turn now: open tasks show Working. */
  chatRunning: boolean;
  /** A reply runs now: a Working card moves and says the person can leave
   *  only while it does. */
  replyRunning: boolean;
  /** The latest turn's to-do list, for the task it works on. */
  live: { taskId: string; todos: TodoItem[] } | null;
  roster: ExpertIdentityMap;
  /** Hired Experts a task can be given to. */
  team: ExpertIdentity[];
  placement: TaskPlacement;
  quotes: Map<string, TaskQuoteInfo>;
  /** Approval cards a task card shows in its ask, as `review:call` keys. */
  onCards: ReadonlySet<string>;
  /** Tasks the end of the chat points up to: a card above it that asks
   *  for an answer, or one on a page not loaded yet that still matters. */
  asksAbove: TaskView[];
  /** Keeps a finished task's end-of-chat pointer for the rest of the
   *  visit once it has shown, though showing it marks the task seen. */
  keepPointer: (id: string) => void;
  tasks: TaskView[];
  /** The server says Otto's task email can reach the person now. False
   *  until the list answers. */
  emailReachable: boolean;
  /** The list has answered, so the chat's queue knows what cards ask. */
  isLoaded: boolean;
  isError: boolean;
  error: unknown;
  refetch: () => unknown;
  /** The task the page's `#task-<id>` names, while it is still on its way. */
  awaitedTaskId: string | null;
  /** Lets go of the chat's hold on its end, so a jump up stays put. Set by
   *  the scroll area, which owns that hold. */
  releaseScroll: MutableRefObject<(() => void) | null>;
  /** The chat's own scroll area, the one element a jump scrolls. Set by
   *  the scroll area. */
  scrollArea: MutableRefObject<(() => HTMLElement | null) | null>;
  /** Scroll to a task's card, and to where it started with `toStart`. */
  jump: (view: TaskView, toStart: boolean) => void;
}

export const ChatTasksContext = createContext<ChatTasksValue | null>(null);

/** The chat's tasks; null when tasks are off or the chat is read-only. */
export function useChatTasks() {
  return useContext(ChatTasksContext);
}

export function approvalKey(reviewId: string, toolCallId: string) {
  return `${reviewId}:${toolCallId}`;
}

/** Whether a task card shows this approval, so the chat's queue leaves it
 *  out. Review ids repeat across parks; the call id tells them apart. A card
 *  that names no call (an MCP tool's) is the one waiting under its review
 *  id, whichever proposal's call the task's link holds it by. */
export function isOnTaskCard(
  onCards: ReadonlySet<string> | undefined,
  review: PendingHumanReviewModel,
) {
  if (!onCards || onCards.size === 0) return false;
  const payload = review.payload as Record<string, unknown> | null;
  const callId =
    payload && typeof payload.tool_call_id === "string"
      ? payload.tool_call_id
      : "";
  if (!callId) {
    const prefix = approvalKey(review.node_exec_id, "");
    return [...onCards].some((key) => key.startsWith(prefix));
  }
  return (
    onCards.has(approvalKey(review.node_exec_id, callId)) ||
    onCards.has(approvalKey(review.node_exec_id, ""))
  );
}
