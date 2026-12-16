import type { UIDataTypes, UIMessage, UITools } from "ai";
import { isKickoffMessage } from "../../expertKickoff";
import type { TurnStatsMap } from "../../helpers/convertChatSessionToUiMessages";
import { getHeldCallRowKind } from "../ChatMessagesContainer/heldCallRows";
import { sourceMessageID } from "../ChatMessagesContainer/midTurnSplit";
import { getScheduledChatNotice } from "../ScheduledChatNoticeCard/helpers";
import { asObject } from "../ToolChain/resultHelpers";
import { getWorkRunMetadata } from "../WorkCard/helpers";

export type ChatRow = UIMessage<unknown, UIDataTypes, UITools>;

const SEQ_RE = /-seq-(\d+)$/;
const HANDOFF_PARTS = new Set([
  "tool-handoff_to_expert",
  "tool-delegate_to_expert",
]);
// Tool answers that ask the person to sign in or connect an account first.
const SIGN_IN_TYPES = new Set(["setup_requirements", "need_login"]);

function metadataOf(row: ChatRow): Record<string, unknown> | null {
  const { metadata } = row;
  return metadata && typeof metadata === "object"
    ? (metadata as Record<string, unknown>)
    : null;
}

/** The saved row's place in the chat; null for a live row. */
export function rowSequence(row: ChatRow): number | null {
  const match = SEQ_RE.exec(sourceMessageID(row));
  return match ? Number(match[1]) : null;
}

export function rowCreatedAt(
  row: ChatRow,
  turnStats: TurnStatsMap | undefined,
): number | null {
  const created = turnStats?.get(row.id)?.createdAt;
  if (!created) return null;
  const time = new Date(created).getTime();
  return Number.isNaN(time) ? null : time;
}

/** A row the server wrote when an approval was answered: the wake, or the
 *  answered call's result. */
export function isAnswerRow(row: ChatRow) {
  return getHeldCallRowKind(row.metadata) !== null;
}

/** A background job's result, which opens the Expert's next turn. */
export function isBackgroundRow(row: ChatRow) {
  return metadataOf(row)?.background_task_stage === "followup";
}

/** A message the person typed, not one the platform wrote for them. */
export function isTypedRow(row: ChatRow) {
  return (
    row.role === "user" &&
    !isAnswerRow(row) &&
    !isBackgroundRow(row) &&
    !isKickoffMessage(row)
  );
}

/** A row that draws a card of its own (a run's post, a skipped-run note). */
export function isCardRow(row: ChatRow) {
  return Boolean(
    getWorkRunMetadata(row.metadata) || getScheduledChatNotice(row.metadata),
  );
}

/** The approval an answered call's result row is for. */
export function answeredReviewId(row: ChatRow): string | null {
  const held = metadataOf(row)?.held_call;
  if (!held || typeof held !== "object") return null;
  const reviewId = (held as Record<string, unknown>).review_id;
  return typeof reviewId === "string" && reviewId ? reviewId : null;
}

export function rowText(row: ChatRow) {
  return row.parts
    .flatMap((part) => (part.type === "text" ? [part.text] : []))
    .join("\n")
    .trim();
}

/** The chats this row handed work to. */
export function handedOffChats(row: ChatRow): string[] {
  if (row.role !== "assistant") return [];
  const chats: string[] = [];
  for (const part of row.parts) {
    if (!HANDOFF_PARTS.has(part.type) || !("output" in part)) continue;
    const sessionId = asObject(part.output)?.sub_session_id;
    if (typeof sessionId === "string" && sessionId) chats.push(sessionId);
  }
  return chats;
}

/** The reply shows a sign-in: one of its tools answered that the person has
 *  to connect an account first ("Connect your apps"). */
export function showsSignIn(row: ChatRow | undefined) {
  if (row?.role !== "assistant") return false;
  return row.parts.some((part) => {
    if (!part.type.startsWith("tool-") || !("output" in part)) return false;
    const kind = asObject(part.output)?.type;
    return typeof kind === "string" && SIGN_IN_TYPES.has(kind);
  });
}
