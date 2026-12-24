import type { UIMessage } from "ai";
import { v5 as uuidv5 } from "uuid";

import { CANCELLED_MARKER } from "../useCopilotStop";
import {
  COPILOT_RETRYABLE_ERROR_PREFIX,
  isMarker,
  logRowFromPersisted,
  type LogRow,
  type PersistedRow,
  type TurnLog,
} from "./turnLog";
import { diffRows } from "./turnShadow";

/**
 * The runtime's tail: the prompts, turns and persisted rows it renders after
 * the session's history, and which of the session's persisted rows belong to
 * each. Everything here is pure; the runtime holds the state.
 */

export interface UserSegment {
  kind: "user";
  key: string;
  message: UIMessage;
  sequence: number | null;
  /** `sent` is the turn's own prompt; `chip` a promoted follow-up. */
  origin: "sent" | "chip";
  /** Number of drained user rows visible before this follow-up was queued. */
  drainedBefore?: number;
  rawId: string | null;
  createdAt: string | null;
  /** The id of the row the backend writes for a send: null for a chip, a
   *  kickoff, or a send before any view named the session's user. */
  persistedId: string | null;
  /** The `message_id` its request named, which a send again reuses: null
   *  for a chip. */
  clientMessageId: string | null;
}

export interface TurnSegment {
  kind: "turn";
  key: string;
  log: TurnLog;
  ended: boolean;
  stopped: boolean;
  /** Two drift events on one turn: the persisted view is shown instead. */
  frozen: boolean;
  reconciled: boolean;
  recoveredError: LogRow | null;
  /** Fields that never stream, adopted at the reconcile. */
  durationMs: number | null;
  createdAt: string | null;
  /** When each persisted row was written, by row key. */
  rowCreatedAt: Readonly<Record<string, string>>;
  /** The last saved reply row of a turn that started before the session
   *  window and so never reconciles: its reply can still be rated. */
  lastReplySequence: number | null;
  /** Where an attached turn's rows begin before it names a checkpoint. */
  startHint: number | null;
}

/** Persisted rows the tail holds but no turn of this mount produced. */
export interface RowsSegment {
  kind: "rows";
  key: string;
  rows: readonly PersistedRow[];
}

export type Segment = UserSegment | TurnSegment | RowsSegment;

export interface TurnCheckpoint {
  entry_id: string;
  rows: number;
  sequence: number;
}

export const INTERRUPTED_MARKER = `${COPILOT_RETRYABLE_ERROR_PREFIX} Response was interrupted. Resend to try again.`;
export const FROZEN_NOTE =
  "[__COPILOT_SYSTEM_e3b0__] This reply is shown as saved; it will update when the turn ends.";

export function newTurnSegment(
  turnId: string,
  log: TurnLog,
  startHint: number | null = null,
): TurnSegment {
  return {
    kind: "turn",
    key: `turn:${turnId}`,
    log,
    ended: false,
    stopped: false,
    frozen: false,
    reconciled: false,
    recoveredError: null,
    durationMs: null,
    createdAt: null,
    rowCreatedAt: {},
    lastReplySequence: null,
    startHint,
  };
}

const CHIP_KEY_PREFIX = "pending-chip-";

/** The row a promoted follow-up shows as until its drained row stands in. */
export function chipKey(queuedId: string): string {
  return `${CHIP_KEY_PREFIX}${queuedId}`;
}

export function isChipKey(key: string): boolean {
  return key.startsWith(CHIP_KEY_PREFIX);
}

export function userSegment(
  message: UIMessage,
  origin: UserSegment["origin"],
  persistedId: string | null = null,
  clientMessageId: string | null = null,
): UserSegment {
  return {
    kind: "user",
    key: message.id,
    message,
    sequence: null,
    origin,
    rawId: null,
    createdAt: null,
    persistedId,
    clientMessageId,
  };
}

// `_CLIENT_MESSAGE_NAMESPACE` in backend/copilot/expert_kickoff.py.
const CLIENT_MESSAGE_NAMESPACE = "d70473da-722b-55cb-963f-4729e64d7b06";

/** The row id `scoped_client_message_id` gives a send: the prompt's identity in the session. */
export function persistedPromptId(
  userId: string,
  sessionId: string,
  clientMessageId: string,
) {
  return uuidv5(
    `${userId}:${sessionId}:${clientMessageId}`,
    CLIENT_MESSAGE_NAMESPACE,
  );
}

/** Where a turn's rows start: its first checkpoint, its seed, or the row after its prompt. */
export function turnStart(
  segments: readonly Segment[],
  ownedFrom: number | null,
  seg: TurnSegment,
  rows: readonly PersistedRow[],
) {
  const known = segmentStart(seg);
  if (known !== null) return known;
  const index = segments.indexOf(seg);
  const before = segments[index - 1];
  if (before?.kind === "user") {
    const prompt =
      before.sequence ??
      locatePrompt(before, rows, promptFloor(segments, index - 1, ownedFrom))
        ?.sequence;
    return typeof prompt === "number" ? prompt + 1 : null;
  }
  return index === 0 ? ownedFrom : null;
}

/**
 * A turn's persisted rows: from its start up to the next segment, whose
 * prompt is found by its text while it has no sequence of its own yet (a
 * send right after a stop).
 */
export function turnRows(
  segments: readonly Segment[],
  ownedFrom: number | null,
  seg: TurnSegment,
  rows: readonly PersistedRow[],
) {
  const start = turnStart(segments, ownedFrom, seg, rows);
  if (start === null) return null;
  const end =
    segments
      .slice(segments.indexOf(seg) + 1)
      .map((later) => {
        const known = segmentStart(later);
        if (known !== null || later.kind !== "user" || later.origin !== "sent")
          return known;
        return locatePrompt(later, rows, start + 1)?.sequence ?? null;
      })
      .find((n): n is number => typeof n === "number") ?? Infinity;
  const inRange = rows.filter(
    (r) =>
      typeof r.sequence === "number" && r.sequence >= start && r.sequence < end,
  );
  // A stopped turn's rows end with the marker its stop saves; a read that
  // comes after it was saved can show the next turn's rows too.
  const marker = seg.stopped
    ? inRange.findIndex(
        (r) => r.role === "assistant" && r.content === CANCELLED_MARKER,
      )
    : -1;
  const raw = marker === -1 ? inRange : inRange.slice(0, marker + 1);
  return { start, raw, rows: raw.map(logRowFromPersisted) };
}

/**
 * The end-of-turn reconcile, row by row: an equal row adopts its sequence and
 * keeps its object, a differing one takes the persisted content under its own
 * key, and a streamed row the DB lacks stays on screen.
 */
export function reconcileTurn(
  seg: TurnSegment,
  persisted: { raw: readonly PersistedRow[]; rows: readonly LogRow[] },
): TurnSegment {
  const rows = seg.frozen
    ? [...persisted.rows]
    : mergeRows(
        seg.log.rows.filter((row) => row.key !== seg.recoveredError?.key),
        persisted.rows,
      );
  const rowCreatedAt: Record<string, string> = {};
  rows.forEach((row, i) => {
    const at = createdAtOf(persisted.raw[i]);
    if (at) rowCreatedAt[row.key] = at;
  });
  if (seg.recoveredError && (!rows.length || !isMarker(rows[rows.length - 1])))
    rows.push(seg.recoveredError);
  const durations = persisted.raw
    .map((r) => (r as { duration_ms?: unknown }).duration_ms)
    .filter((d): d is number => typeof d === "number");
  return {
    ...seg,
    reconciled: true,
    ended: true,
    log: { ...closeBlocks(seg.log), rows },
    durationMs: durations.length ? Math.max(...durations) : seg.durationMs,
    createdAt:
      createdAtOf(persisted.raw[persisted.raw.length - 1]) ?? seg.createdAt,
    rowCreatedAt,
  };
}

const REPLY_ROLES = new Set(["assistant", "reasoning"]);

/**
 * The last row of a turn's persisted rows a reply rating can name, only if it
 * answers the turn's latest user row: one before it belongs to an earlier
 * bubble, not the last one this id is put on. A user row the turn didn't
 * send (another tab's turn in the same window) leaves the owner unclear, so
 * nothing is named.
 */
export function lastReplySequence(
  raw: readonly PersistedRow[],
  ownUserTexts: ReadonlySet<string>,
): number | null {
  const isForeign = (r: PersistedRow) =>
    r.role === "user" && !ownUserTexts.has(String(r.content ?? ""));
  if (raw.some(isForeign)) return null;
  const lastUser = raw.findLastIndex((r) => r.role === "user");
  const row = raw
    .slice(lastUser + 1)
    .findLast((r) => typeof r.sequence === "number" && REPLY_ROLES.has(r.role));
  return row?.sequence ?? null;
}

/** A local prompt takes its persisted row's place: sequence, id and timestamp. */
export function withPromptRow(
  seg: UserSegment,
  row: PersistedRow,
): UserSegment {
  return {
    ...seg,
    sequence: row.sequence ?? null,
    rawId: typeof row.id === "string" ? row.id : null,
    createdAt: createdAtOf(row),
  };
}

/**
 * Rows persisted after the tail's end and before `start` that no segment
 * holds. None when the window starts past the tail's end: the rows it shows
 * would follow the tail with a hole before them.
 */
export function gapSegment(
  segments: readonly Segment[],
  start: number,
  rows: readonly PersistedRow[],
  windowStart = -Infinity,
): RowsSegment | null {
  const tailEnd = tailEndSequence(segments);
  if (tailEnd === null || windowStart > tailEnd + 1) return null;
  return rowsBetween(tailEnd, start, rows);
}

/**
 * Rows persisted between the tail before a prompt and the prompt's own row:
 * another tab's or device's turn, which a tab that had not read it sent
 * after. A tail that starts with the prompt owns every row from `ownedFrom`.
 * None when the segment before ends at no known row, or the window starts
 * past the gap.
 */
export function gapBeforePrompt(
  segments: readonly Segment[],
  index: number,
  ownedFrom: number | null,
  rows: readonly PersistedRow[],
  windowStart: number,
): RowsSegment | null {
  const prompt = segments[index];
  if (prompt?.kind !== "user" || prompt.sequence === null) return null;
  const end =
    index > 0
      ? tailEndSequence(segments, index)
      : ownedFrom === null
        ? null
        : ownedFrom - 1;
  if (end === null || windowStart > end + 1) return null;
  return rowsBetween(end, prompt.sequence, rows);
}

/**
 * Rows persisted between the tail's end and a running turn the tab attaches
 * to, which starts at `start`. From a window that starts past the tail's end,
 * only the user rows that turn answers: the rows before them may begin
 * inside another turn.
 */
export function gapBeforeTurn(
  segments: readonly Segment[],
  start: number,
  rows: readonly PersistedRow[],
  windowStart: number,
): RowsSegment | null {
  const tailEnd = tailEndSequence(segments);
  if (tailEnd === null || windowStart <= tailEnd + 1)
    return gapSegment(segments, start, rows, windowStart);
  let first = start;
  while (rows.some((r) => r.sequence === first - 1 && r.role === "user"))
    first -= 1;
  return rowsBetween(first - 1, start, rows);
}

/** The chips a turn already renders, one per matching user row. */
export function drainedChips(segments: readonly Segment[]) {
  const drained = new Set<UserSegment>();
  const chips = new Map<string, UserSegment[]>();
  // Pop the earliest chip first when several have the same text.
  for (let i = segments.length - 1; i >= 0; i--) {
    const seg = segments[i];
    if (seg.kind !== "user" || seg.origin !== "chip") continue;
    const text = textOf(seg.message);
    const group = chips.get(text) ?? [];
    group.push(seg);
    chips.set(text, group);
  }
  if (!chips.size) return drained;

  function take(text: string, rowIndex: number) {
    const group = chips.get(text);
    if (!group?.length) return false;
    const chip = group[group.length - 1];
    if ((chip.drainedBefore ?? 0) > rowIndex) return false;
    group.pop();
    drained.add(chip);
    return true;
  }

  // Count the same user rows as drainedRowCount. A row already on screen
  // when a chip was queued cannot stand in for that chip.
  let count = 0;
  for (const seg of segments) {
    if (seg.kind !== "turn") continue;
    for (const row of seg.log.rows) {
      if (row.role !== "user") continue;
      const index = count++;
      if (take(row.content, index)) continue;
      // A message can itself contain page or file markers. Prefer the
      // longest queued text followed by a suffix from pending_message_text.
      const text = row.content;
      for (
        let end = text.lastIndexOf("\n\n[");
        end > 0;
        end = text.lastIndexOf("\n\n[", end - 1)
      ) {
        if (
          /^(?:Page URL: [^\n]+\](?=$|\n\n\[)|Page content\]\n|Attached files\]\n- file_id=)/.test(
            text.slice(end + 3),
          ) &&
          take(text.slice(0, end), index)
        )
          break;
      }
    }
  }
  return drained;
}

function textOf(message: UIMessage) {
  return message.parts
    .map((part) => (part.type === "text" ? part.text : ""))
    .join("");
}

export function tailEndSequence(
  segments: readonly Segment[],
  before = segments.length,
) {
  let index = before - 1;
  let last = segments[index];
  // Even a turn after the prompt can take an earlier chip. Match against
  // the whole snapshot, but look for the boundary only before the prompt.
  if (last?.kind === "user" && last.origin === "chip") {
    const drained = drainedChips(segments);
    while (last?.kind === "user" && drained.has(last)) {
      last = segments[--index];
    }
  }
  if (!last) return null;
  if (last.kind === "rows")
    return last.rows[last.rows.length - 1]?.sequence ?? null;
  if (last.kind === "user") return last.sequence;
  const rows = last.log.rows.filter(
    (row) => row.key !== last.recoveredError?.key,
  );
  return rows[rows.length - 1]?.sequence ?? null;
}

/** Rows equal to the ones on screen keep their object and key; others take the persisted content under the on-screen key. */
export function mergeRows(
  live: readonly LogRow[],
  persisted: readonly LogRow[],
): LogRow[] {
  const differing = new Set(diffRows(live, persisted).map((d) => d.index));
  // A streamed row past the DB's end is one it lacks only if every row before
  // it matched; after a mismatch it is a persisted row at another index.
  const aligned = [...differing].every((i) => i >= persisted.length);
  const length = aligned ? live.length : 0;
  const merged: LogRow[] = [];
  for (let i = 0; i < Math.max(length, persisted.length); i++) {
    const a = live[i];
    const b = persisted[i];
    if (!b) merged.push(a);
    else if (!a) merged.push(b);
    else if (differing.has(i)) merged.push({ ...b, key: a.key });
    else merged.push(adoptPersisted(a, b));
  }
  return merged;
}

/** A resync's seed keeps the rows already on screen where they are equal. */
export function keepIdentity(
  live: readonly LogRow[],
  seeded: readonly LogRow[],
) {
  const differing = new Set(
    diffRows(live.slice(0, seeded.length), seeded).map((d) => d.index),
  );
  return seeded.map((row, i) => {
    const current = live[i];
    if (!current) return row;
    return differing.has(i)
      ? { ...row, key: current.key }
      : adoptPersisted(current, row);
  });
}

export function withStopMarker(log: TurnLog): TurnLog {
  const last = log.rows[log.rows.length - 1];
  const rows =
    last && isMarker(last)
      ? log.rows
      : [...log.rows, markerRow(`stop:${log.turnId}`, CANCELLED_MARKER)];
  return { ...closeBlocks(log), status: "finished", rows };
}

/** Rows that end in a marker row of their own, unless one is there already. */
export function withMarker(
  rows: readonly LogRow[],
  key: string,
  content: string,
) {
  const last = rows[rows.length - 1];
  return last && isMarker(last)
    ? [...rows]
    : [...rows, markerRow(key, content)];
}

export function closeBlocks(log: TurnLog): TurnLog {
  const open = Object.entries(log.blocks).filter(([, b]) => b.open);
  if (open.length === 0) return log;
  const blocks = { ...log.blocks };
  for (const [id, block] of open) blocks[id] = { ...block, open: false };
  return { ...log, blocks };
}

/** A block still writing or a tool call still waiting on its output. */
export function hasOpenParts(log: TurnLog) {
  return (
    Object.values(log.blocks).some((b) => b.open) ||
    Object.values(log.tools).some((t) => t.phase !== "output-available")
  );
}

export function persistedRows(
  messages: readonly unknown[] | null | undefined,
): PersistedRow[] {
  return (messages ?? [])
    .map((row) => row as PersistedRow)
    .filter((row) => typeof row.sequence === "number")
    .sort((a, b) => (a.sequence ?? 0) - (b.sequence ?? 0));
}

/**
 * The prompt's row: a send's is the row with its persisted id, wherever it
 * is, since another tab's prompt can carry the same words. Without that id,
 * the first user row in the tail whose text it carries (the backend appends
 * an attached-files block after it).
 */
export function locatePrompt(
  seg: UserSegment,
  rows: readonly PersistedRow[],
  from: number | null,
) {
  if (seg.persistedId)
    return rows.find((r) => r.id === seg.persistedId) ?? null;
  const text = textOf(seg.message);
  const row = rows.find(
    (r) =>
      r.role === "user" &&
      (r.sequence ?? -1) >= (from ?? 0) &&
      typeof r.content === "string" &&
      r.content.startsWith(text),
  );
  return row ?? null;
}

/** A prompt's row comes after every row the segments before it already hold. */
export function promptFloor(
  segments: readonly Segment[],
  index: number,
  ownedFrom: number | null,
) {
  let floor = ownedFrom ?? 0;
  for (const seg of segments.slice(0, index)) {
    const sequences =
      seg.kind === "user"
        ? [seg.sequence]
        : (seg.kind === "rows" ? seg.rows : seg.log.rows).map(
            (r) => r.sequence,
          );
    for (const sequence of sequences)
      if (typeof sequence === "number" && sequence + 1 > floor)
        floor = sequence + 1;
  }
  return floor;
}

export function lastCheckpoint(log: TurnLog): TurnCheckpoint | null {
  const last = log.checkpoints[log.checkpoints.length - 1];
  return last
    ? { entry_id: last.entryId, rows: last.rows, sequence: last.sequence }
    : null;
}

/** The checkpoint a 409 names, as the route writes it. */
export function checkpointOf(body: unknown): TurnCheckpoint | null {
  const checkpoint = (body as { checkpoint?: unknown } | null)?.checkpoint;
  if (!checkpoint || typeof checkpoint !== "object") return null;
  const { entry_id, rows, sequence } = checkpoint as Record<string, unknown>;
  return typeof entry_id === "string" &&
    typeof rows === "number" &&
    typeof sequence === "number"
    ? { entry_id, rows, sequence }
    : null;
}

function adoptPersisted(live: LogRow, persisted: LogRow): LogRow {
  const sameMetadata =
    JSON.stringify(live.metadata ?? null) ===
    JSON.stringify(persisted.metadata ?? live.metadata ?? null);
  if (live.sequence === persisted.sequence && sameMetadata) return live;
  return {
    ...live,
    sequence: persisted.sequence,
    metadata: persisted.metadata ?? live.metadata,
  };
}

function markerRow(key: string, content: string): LogRow {
  return {
    key,
    role: "assistant",
    content,
    toolCalls: [],
    toolCallId: null,
    sequence: null,
    metadata: null,
  };
}

function rowsBetween(
  after: number,
  before: number,
  rows: readonly PersistedRow[],
): RowsSegment | null {
  const gap = rows.filter(
    (r) => (r.sequence ?? -1) > after && (r.sequence ?? -1) < before,
  );
  return gap.length
    ? { kind: "rows", key: `rows:${gap[0].sequence}`, rows: gap }
    : null;
}

function segmentStart(seg: Segment): number | null {
  if (seg.kind === "user") return seg.sequence;
  if (seg.kind === "rows") return seg.rows[0]?.sequence ?? null;
  return (
    seg.log.checkpoints[0]?.sequence ??
    seg.log.rows[0]?.sequence ??
    seg.startHint
  );
}

function createdAtOf(row: PersistedRow | undefined): string | null {
  const value = (row as { created_at?: unknown } | undefined)?.created_at;
  if (typeof value === "string") return value;
  return value instanceof Date ? value.toISOString() : null;
}
