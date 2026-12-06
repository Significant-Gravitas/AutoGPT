import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { TurnStatsMap } from "../../helpers/convertChatSessionToUiMessages";
import { startIndex } from "./placement";
import {
  answeredReviewId,
  isAnswerRow,
  isBackgroundRow,
  isCardRow,
  isTypedRow,
  rowCreatedAt,
  rowSequence,
  rowText,
  type ChatRow,
} from "./rowFacts";

export interface TaskQuoteInfo {
  task: TaskView;
  /** The row the task started from, when it is loaded. */
  startRowId: string | null;
  /** What the person wrote there, from the row when it is loaded, else
   *  from the task list; null quotes the task's title. */
  startText: string | null;
}

interface Args {
  rows: ChatRow[];
  sessionId: string;
  tasks: TaskView[];
  turnStats?: TurnStatsMap;
}

interface Located {
  task: TaskView;
  index: number;
}

/** The Expert's updates that quote where their task started, by row id.
 *
 *  An update is an Expert reply to a turn the person did not start by
 *  typing: an approval being answered, a background result, or a turn the
 *  platform started (a schedule), which lands right after another reply.
 *  It quotes its task's start only when the person has written since the
 *  task started, so it reads as a reply to that earlier message. The task
 *  is the one whose approval was answered, else the newest one started
 *  before the update and not finished before it. A stopped or moved
 *  task's chat is a plain chat again. */
export function quoteUpdates({
  rows,
  sessionId,
  tasks,
  turnStats,
}: Args): Map<string, TaskQuoteInfo> {
  const quotes = new Map<string, TaskQuoteInfo>();
  const located = tasks
    .filter((task) => task.status !== "CANCELLED")
    .map((task) => ({
      task,
      index: startIndex(task, rows, sessionId, turnStats),
    }));
  if (located.length === 0) return quotes;
  let answered: string[] = [];
  rows.forEach((row, index) => {
    if (isTypedRow(row)) answered = [];
    const reviewId = answeredReviewId(row);
    if (reviewId) answered.push(reviewId);
    if (!isUpdate(rows, index)) return;
    const found = pickTask(located, rows, index, answered, turnStats);
    if (!found || !hasMovedOn(found, rows, index, turnStats)) return;
    const loaded = found.index >= 0 ? rows[found.index] : null;
    quotes.set(row.id, {
      task: found.task,
      startRowId: loaded?.id ?? null,
      // Not paged in yet: the words the task list keeps of its start.
      startText:
        (loaded ? rowText(loaded) : "") || found.task.start_text || null,
    });
  });
  return quotes;
}

function isUpdate(rows: ChatRow[], index: number) {
  const row = rows[index];
  if (row.role !== "assistant" || isCardRow(row)) return false;
  if (isBackgroundRow(row)) return true;
  const previous = rows[index - 1];
  if (!previous || isTypedRow(previous)) return false;
  return isAnswerRow(previous) || previous.role === "assistant";
}

function startedBefore(
  found: Located,
  rows: ChatRow[],
  index: number,
  turnStats?: TurnStatsMap,
) {
  if (found.index >= 0) return found.index < index;
  const { start_sequence: startSeq, created_at: createdAt } = found.task;
  const seq = rowSequence(rows[index]);
  if (startSeq != null) return seq === null || startSeq < seq;
  const created = rowCreatedAt(rows[index], turnStats);
  return created === null || new Date(createdAt).getTime() <= created;
}

/** A finished task's updates end with the one that finished it: a later
 *  reply is about something else. */
function finishedBefore(
  task: TaskView,
  row: ChatRow,
  turnStats?: TurnStatsMap,
) {
  if (task.status !== "DONE") return false;
  const created = rowCreatedAt(row, turnStats);
  if (!task.finished_at || created === null) return true;
  return new Date(task.finished_at).getTime() < created;
}

function pickTask(
  located: Located[],
  rows: ChatRow[],
  index: number,
  answered: string[],
  turnStats?: TurnStatsMap,
): Located | null {
  const before = located.filter((found) =>
    startedBefore(found, rows, index, turnStats),
  );
  const byAnswer = before.find((found) =>
    (found.task.approvals ?? []).some((approval) =>
      answered.includes(approval.review_id),
    ),
  );
  if (byAnswer) return byAnswer;
  return before
    .filter((found) => !finishedBefore(found.task, rows[index], turnStats))
    .reduce<Located | null>(
      (newest, found) =>
        !newest ||
        new Date(found.task.created_at) >= new Date(newest.task.created_at)
          ? found
          : newest,
      null,
    );
}

/** Whether the person wrote something between the task's start and the
 *  update at `index`. */
function hasMovedOn(
  found: Located,
  rows: ChatRow[],
  index: number,
  turnStats?: TurnStatsMap,
) {
  const began = new Date(found.task.created_at).getTime();
  const startSeq = found.task.start_sequence;
  for (let i = index - 1; i >= 0; i--) {
    if (found.index >= 0 && i <= found.index) return false;
    const row = rows[i];
    if (!isTypedRow(row)) continue;
    if (found.index >= 0) return true;
    const seq = rowSequence(row);
    if (startSeq != null) {
      if (seq === null || seq > startSeq) return true;
      continue;
    }
    const created = rowCreatedAt(row, turnStats);
    if (created === null || created > began) return true;
  }
  return false;
}
