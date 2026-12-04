import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { TurnStatsMap } from "../../helpers/convertChatSessionToUiMessages";
import { taskCardId } from "./helpers";
import { startIndex, type TaskPlacement } from "./placement";
import type { ChatRow } from "./rowFacts";

// Frames to wait for a row the transcript scrolled to before giving up.
const MAX_FRAMES = 30;

interface Where {
  rows: ChatRow[];
  sessionId: string;
  turnStats?: TurnStatsMap;
  placement: TaskPlacement;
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

/** Moves focus to what the page jumped to, so a keyboard or screen reader
 *  user lands there too. */
export function focusQuietly(element: Element | null) {
  if (!(element instanceof HTMLElement)) return;
  if (!element.hasAttribute("tabindex")) element.setAttribute("tabindex", "-1");
  element.focus({ preventScroll: true });
}
