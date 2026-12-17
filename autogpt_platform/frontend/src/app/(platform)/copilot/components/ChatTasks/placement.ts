import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { TurnStatsMap } from "../../helpers/convertChatSessionToUiMessages";
import { getMessageArtifacts } from "../ChatMessagesContainer/helpers";
import { sameInstant } from "./helpers";
import {
  handedOffChats,
  isAnswerRow,
  isTypedRow,
  rowCreatedAt,
  rowSequence,
  type ChatRow,
} from "./rowFacts";

export interface PlacedCard {
  /** The task the card shows. */
  view: TaskView;
  /** A task living in this chat, or one this chat handed to another. */
  kind: "task" | "pointer";
  /** Files the reply right above the card already shows, so the card can
   *  leave them out. */
  filesAbove: string[];
}

export interface TaskPlacement {
  /** Cards shown right after a row, by the row's id. */
  after: Map<string, PlacedCard[]>;
  /** Cards with no row to follow, shown after the transcript. */
  trailing: PlacedCard[];
  /** Ids of every task with a card on screen. */
  shown: Set<string>;
}

interface Args {
  rows: ChatRow[];
  sessionId: string;
  tasks: TaskView[];
  pointers: TaskView[];
  turnStats?: TurnStatsMap;
  /** Older messages are still to load, so a start not found is above. */
  hasMore: boolean;
}

interface Pending extends Omit<PlacedCard, "filesAbove"> {
  /** Whose place the card takes: itself, or the task it was moved from. */
  at: TaskView;
  atKind: "task" | "pointer";
}

/** Where each task's card goes: after the reply to the message that started
 *  it (a pointer after the reply that handed it out), or by when it began
 *  when it has no start message. A task given to someone else shows the new
 *  owner's pointer in its place. */
export function placeTasks(args: Args): TaskPlacement {
  const placement: TaskPlacement = {
    after: new Map(),
    trailing: [],
    shown: new Set(),
  };
  for (const card of cardsToPlace(args.tasks, args.pointers)) {
    const anchor = anchorOf(card, args);
    if (anchor === "hidden") continue;
    placement.shown.add(card.view.id);
    if (anchor === "trailing") {
      placement.trailing.push({
        view: card.view,
        kind: card.kind,
        filesAbove: [],
      });
      continue;
    }
    const placed = {
      view: card.view,
      kind: card.kind,
      filesAbove: filesInReplyAbove(args.rows, anchor),
    };
    placement.after.set(anchor, [
      ...(placement.after.get(anchor) ?? []),
      placed,
    ]);
  }
  return placement;
}

/** The row where the task started, by its sequence or its saved row id,
 *  else the message the person just sent, still live on the page. */
export function startIndex(
  view: TaskView,
  rows: ChatRow[],
  sessionId: string,
  turnStats?: TurnStatsMap,
) {
  if (view.start_sequence != null) {
    const id = `${sessionId}-seq-${view.start_sequence}`;
    const index = rows.findIndex((row) => row.id === id);
    if (index >= 0) return index;
  }
  if (view.start_message_id) {
    const index = rows.findIndex(
      (row) =>
        row.role === "user" &&
        turnStats?.get(row.id)?.rawMessageId === view.start_message_id,
    );
    if (index >= 0) return index;
  }
  return liveStartIndex(view, rows);
}

/** While its first reply runs, the message that started a task is still
 *  live, under the id the stream gave it. A start saved after every row the
 *  chat has loaded is one of those live messages. Like the server, take the
 *  newest one the person typed before the live reply's to-do list (or
 *  before the end, with no list yet): a message can be sent mid-reply. */
function liveStartIndex(view: TaskView, rows: ChatRow[]) {
  const start = view.start_sequence;
  if (start == null) return -1;
  if (rows.some((row) => (rowSequence(row) ?? -1) >= start)) return -1;
  const plan = rows.findIndex((row) => isLiveRow(row) && holdsTodoList(row));
  const before = plan >= 0 ? rows.slice(0, plan) : rows;
  return before.findLastIndex((row) => isLiveRow(row) && isTypedRow(row));
}

function isLiveRow(row: ChatRow) {
  return rowSequence(row) === null;
}

function holdsTodoList(row: ChatRow) {
  return (
    row.role === "assistant" &&
    row.parts.some((part) => part.type === "tool-TodoWrite")
  );
}

/** The files shown in the reply that ends at `rowId`, the card's row. */
function filesInReplyAbove(rows: ChatRow[], rowId: string) {
  const files = new Set<string>();
  let index = rows.findIndex((row) => row.id === rowId);
  while (
    index >= 0 &&
    rows[index].role === "assistant" &&
    !isAnswerRow(rows[index])
  ) {
    for (const file of getMessageArtifacts(rows[index])) files.add(file.id);
    index -= 1;
  }
  return [...files];
}

function cardsToPlace(tasks: TaskView[], pointers: TaskView[]): Pending[] {
  const remaining = [...pointers];
  // The task a cancelled one was moved to was created the moment it closed;
  // a stopped pointer gives way to the one that tracked its chat again.
  function movedTo(view: TaskView): TaskView | null {
    if (view.status !== "CANCELLED") return null;
    const index = remaining.findIndex(
      (pointer) =>
        sameInstant(pointer.created_at, view.finished_at) ||
        tracksAgain(view, pointer),
    );
    if (index < 0) return null;
    const [next] = remaining.splice(index, 1);
    return movedTo(next) ?? next;
  }
  const cards: Pending[] = tasks.map((task) => {
    const next = movedTo(task);
    return next
      ? { view: next, kind: "pointer", at: task, atKind: "task" }
      : { view: task, kind: "task", at: task, atKind: "task" };
  });
  while (remaining.length > 0) {
    const pointer = remaining.shift() as TaskView;
    const next = movedTo(pointer) ?? pointer;
    cards.push({ view: next, kind: "pointer", at: pointer, atKind: "pointer" });
  }
  return cards;
}

/** The chat's task shown from here since tracking stopped: tracked again,
 *  or a task of its own (a new to-do list) that "Track it" pointed here. A
 *  chat has one open task at a time, so any made after the stop is it. */
function tracksAgain(stopped: TaskView, pointer: TaskView) {
  return (
    stopped.cancel_reason === "untracked" &&
    Boolean(stopped.from_session_id) &&
    pointer.session_id === stopped.session_id &&
    pointer.from_session_id === stopped.from_session_id &&
    new Date(pointer.created_at) >= new Date(stopped.finished_at ?? 0)
  );
}

function anchorOf(card: Pending, args: Args): string | "trailing" | "hidden" {
  const { rows, sessionId, turnStats, hasMore } = args;
  if (card.atKind === "pointer") {
    const handedOff = rows.find((row) =>
      handedOffChats(row).includes(card.at.session_id),
    );
    return handedOff ? handedOff.id : timeAnchor(card.at, args);
  }
  const start = startIndex(card.at, rows, sessionId, turnStats);
  if (start >= 0) return rows[replyEnd(rows, start)].id;
  const hasStart =
    card.at.start_sequence != null || Boolean(card.at.start_message_id);
  if (hasStart && hasMore) return "hidden";
  return timeAnchor(card.at, args);
}

/** The last row of the reply to the message at `index`. */
function replyEnd(rows: ChatRow[], index: number) {
  if (rows[index].role !== "user") return index;
  let end = index;
  while (rows[end + 1]?.role === "assistant" && !isAnswerRow(rows[end + 1])) {
    end += 1;
  }
  return end;
}

/** After the last row saved by the time the task began. */
function timeAnchor(
  view: TaskView,
  args: Args,
): string | "trailing" | "hidden" {
  const { rows, turnStats, hasMore } = args;
  const began = new Date(view.created_at).getTime();
  let found = -1;
  let dated = false;
  rows.forEach((row, index) => {
    const created = rowCreatedAt(row, turnStats);
    if (created === null || isAnswerRow(row)) return;
    dated = true;
    if (created <= began) found = index;
  });
  if (found < 0) return dated && hasMore ? "hidden" : "trailing";
  return rows[replyEnd(rows, found)].id;
}
