import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { approvalKey } from "./ChatTasksContext";
import { cardStatus, hasWaitingApproval } from "./helpers";
import type { TaskPlacement } from "./placement";
import type { TaskQuoteInfo } from "./quotes";
import { isAnswerRow, type ChatRow } from "./rowFacts";

/** The tasks whose card asks for the person's OK on screen now. */
function asking(
  tasks: TaskView[],
  placement: TaskPlacement,
  chatRunning: boolean,
) {
  return tasks.filter(
    (view) =>
      placement.shown.has(view.id) &&
      cardStatus(view, chatRunning) === "needs_you" &&
      (view.approvals ?? []).some((approval) => approval.waiting),
  );
}

/** The approvals a shown card asks for, so the chat's queue leaves them
 *  out. A card that is not on screen, or not asking, leaves them in the
 *  queue, so every approval stays answerable somewhere. */
export function approvalsOnCards(
  tasks: TaskView[],
  placement: TaskPlacement,
  chatRunning: boolean,
) {
  const keys = new Set<string>();
  for (const view of asking(tasks, placement, chatRunning)) {
    for (const approval of view.approvals ?? []) {
      if (approval.waiting)
        keys.add(approvalKey(approval.review_id, approval.tool_call_id));
    }
  }
  return keys;
}

interface Where {
  rows: ChatRow[];
  placement: TaskPlacement;
  quotes: Map<string, TaskQuoteInfo>;
}

/** Asking cards with the chat's later conversation below them: the end of
 *  the chat points up to them, so the ask is not lost above. A finished
 *  task's next step still waiting for a yes or no asks too. */
export function asksAboveEnd(
  tasks: TaskView[],
  chatRunning: boolean,
  where: Where,
) {
  const offering = tasks.filter(
    (view) => where.placement.shown.has(view.id) && offersNextStep(view),
  );
  return [...asking(tasks, where.placement, chatRunning), ...offering].filter(
    (view) => !isAtEnd(view, where),
  );
}

/** Tasks whose card is not on screen, because the message that started
 *  them is on a page not loaded yet, and that still matter: a next step
 *  offered, a result not seen yet, or Stuck. One waiting for an approval
 *  is left out, as the chat's queue shows its approval, and so is one
 *  worked on now, which the chip above the message box names. A finished
 *  task whose pointer was shown (`kept`) stays for the rest of the visit,
 *  though showing it marked it seen. */
export function hiddenAsks(
  tasks: TaskView[],
  placement: TaskPlacement,
  chatRunning: boolean,
  kept: string[] = [],
) {
  return tasks.filter((view) => {
    if (placement.shown.has(view.id) || hasWaitingApproval(view)) return false;
    if (offersNextStep(view) || isUnseenResult(view)) return true;
    if (view.status === "DONE" && kept.includes(view.id)) return true;
    return cardStatus(view, chatRunning) === "stuck";
  });
}

export type PointerKind = "approval" | "offer" | "finished" | "stuck";

/** What the end-of-chat pointer says about a task; nothing for work going
 *  on, which the chip above the message box names. */
export function pointerKind(
  view: TaskView,
  chatRunning: boolean,
): PointerKind | null {
  if (offersNextStep(view)) return "offer";
  if (view.status === "DONE") return "finished";
  const status = cardStatus(view, chatRunning);
  if (status === "stuck") return "stuck";
  if (status === "working") return null;
  return "approval";
}

/** A finished task whose result the person has not seen anywhere yet. */
export function isUnseenResult(view: TaskView) {
  return view.status === "DONE" && !view.seen;
}

/** A finished task whose next step is offered and not answered yet. */
export function offersNextStep(view: TaskView) {
  const step = view.next_step;
  return (
    view.status === "DONE" &&
    Boolean(step) &&
    (step?.state ?? "offered") === "offered"
  );
}

/** Whether nothing but the task's own updates and answers follows its card. */
function isAtEnd(view: TaskView, { rows, placement, quotes }: Where) {
  if (placement.trailing.some((placed) => placed.view.id === view.id))
    return true;
  let anchor = -1;
  for (const [rowId, cards] of placement.after) {
    if (cards.some((placed) => placed.view.id === view.id))
      anchor = rows.findIndex((row) => row.id === rowId);
  }
  if (anchor < 0) return true;
  return rows
    .slice(anchor + 1)
    .every(
      (row) => isAnswerRow(row) || quotes.get(row.id)?.task.id === view.id,
    );
}
