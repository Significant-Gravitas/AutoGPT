import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { TurnStatsMap } from "../../helpers/convertChatSessionToUiMessages";
import { hasWaitingApproval, taskCardId } from "./helpers";
import { startIndex, type TaskPlacement } from "./placement";
import type { ChatRow } from "./rowFacts";

// Frames to wait for a row the transcript scrolled to before giving up.
const MAX_FRAMES = 30;
// A chat keeps at most 2,000 older messages, 50 to a page.
const MAX_PAGES = 40;
// How long focus waits for a card to redraw after an action: 2 seconds.
const REFOCUS_EVERY_MS = 50;
const REFOCUS_TRIES = 40;

export interface JumpTarget {
  view: TaskView;
  toStart: boolean;
  pages: number;
  /** How many rows there were when the last page was asked for. */
  askedAt: number | null;
}

interface Where {
  rows: ChatRow[];
  sessionId: string;
  turnStats?: TurnStatsMap;
  placement: TaskPlacement;
}

interface Paging {
  hasMore: boolean;
  isLoadingMore: boolean;
  canPage: boolean;
}

/** The row a task started from and the row its card follows, as far as
 *  the loaded messages tell. */
export function locateTask(view: TaskView, where: Where) {
  const index = startIndex(view, where.rows, where.sessionId, where.turnStats);
  const hasStart =
    view.start_sequence != null || Boolean(view.start_message_id);
  let card: string | null = null;
  for (const [rowId, cards] of where.placement.after) {
    if (cards.some((placed) => placed.view.id === view.id)) card = rowId;
  }
  if (where.placement.trailing.some((placed) => placed.view.id === view.id))
    card = "trailing";
  return {
    start: index >= 0 ? where.rows[index].id : null,
    needsStart: hasStart && index < 0,
    card,
  };
}

/** What a jump does next: wait for a page, ask for one, or go to the rows
 *  it has. Counts the pages it asks for on `target`. */
export function nextJumpStep(target: JumpTarget, where: Where, paging: Paging) {
  const found = locateTask(target.view, where);
  const missing = !found.card || (target.toStart && found.needsStart);
  if (missing && paging.hasMore && paging.canPage && target.pages < MAX_PAGES) {
    if (paging.isLoadingMore || target.askedAt === where.rows.length)
      return { kind: "wait" as const };
    target.pages += 1;
    target.askedAt = where.rows.length;
    return { kind: "page" as const };
  }
  const start = target.toStart ? found.start : null;
  return { kind: "go" as const, start, rowId: start ?? found.card };
}

/** Calls `then` once the card (and the start row, when asked for) is in
 *  the page, waiting a few frames for the transcript to mount them.
 *  Returns a function that stops waiting. */
export function whenOnScreen(
  taskId: string,
  startRowId: string | null,
  then: (start: Element | null, card: Element | null) => void,
) {
  let frame = 0;
  let handle = 0;
  function look() {
    const card = document.getElementById(taskCardId(taskId));
    const row = startRowId
      ? document.querySelector(`[data-message-id="${CSS.escape(startRowId)}"]`)
      : null;
    // The message's bubble, so the mark follows its shape.
    const start = row?.firstElementChild ?? row;
    const ready = card && (start || !startRowId);
    if (ready || ((card || start) && frame >= MAX_FRAMES)) {
      then(start, card);
      return;
    }
    if (++frame > MAX_FRAMES) return;
    handle = requestAnimationFrame(look);
  }
  look();
  return () => cancelAnimationFrame(handle);
}

/** Whether the windowed transcript has the row on the page now. */
export function isRowOnScreen(scroller: HTMLElement | null, rowId: string) {
  const scope = scroller ?? (typeof document === "undefined" ? null : document);
  return Boolean(scope?.querySelector(`[data-key="${CSS.escape(rowId)}"]`));
}

/** Where a jump to a task that waits on the person's answer lands: the
 *  newest open ask in the chat (a question, an app to connect), marked
 *  `data-chat-ask` with tasks on. An app sign-in asked during the reply
 *  waits on the person while the record still says Working. Null for a
 *  task waiting on an approval, which its card holds, and for every other
 *  task. */
export function openAskFor(view: TaskView, scroller: HTMLElement | null) {
  const asking =
    view.status === "NEEDS_YOU" ||
    (view.status === "WORKING" && view.live_status === "NEEDS_YOU");
  if (!scroller || !asking || hasWaitingApproval(view)) return null;
  const asks = scroller.querySelectorAll("[data-chat-ask]");
  return asks.length > 0 ? asks[asks.length - 1] : null;
}

/** Moves focus to what the page jumped to, so a keyboard or screen reader
 *  user lands there too. */
export function focusQuietly(element: Element | null) {
  if (!(element instanceof HTMLElement)) return;
  if (!element.hasAttribute("tabindex")) element.setAttribute("tabindex", "-1");
  element.focus({ preventScroll: true });
}

/** After an action on a task, once the control that had focus has gone
 *  with the old state, puts focus on the card that shows the new one.
 *  Looks for a while, as the card redraws when the list is read again. */
export function refocusCard(taskId: string) {
  let tries = 0;
  function look() {
    // The page can go before the next try (a closed tab, a finished test).
    if (typeof document === "undefined") return;
    const active = document.activeElement;
    const lost = !active || active === document.body || !active.isConnected;
    const card = document.getElementById(taskCardId(taskId));
    if (lost && card) return focusQuietly(card);
    if (++tries <= REFOCUS_TRIES) setTimeout(look, REFOCUS_EVERY_MS);
  }
  look();
}
