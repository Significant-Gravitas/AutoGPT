import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import type { UIDataTypes, UIMessage, UITools } from "ai";
import { cardArguments, fallbackAsk } from "../ApprovalQueue/helpers";
import { heldAskText, heldToolName, isHeldReadId } from "../ToolChain/heldRow";
import type { MessagePart } from "./helpers";

// Rows the server writes for a held call: the one that starts the turn when a
// card is answered, and the call's late result, which the reply narrates.
export function getHeldCallRowKind(
  metadata: unknown,
): "answered" | "result" | null {
  if (!metadata || typeof metadata !== "object") return null;
  if ("held_call" in metadata) return "result";
  if ("held_calls_answered" in metadata) return "answered";
  return null;
}

export function isHeldCallRow(message: { metadata?: unknown }): boolean {
  return getHeldCallRowKind(message.metadata) !== null;
}

// How many calls on screen were held. A new one means a new card to fetch;
// an old one says nothing about whether its card is still open.
export function countHeldCalls(
  messages: UIMessage<unknown, UIDataTypes, UITools>[],
): number {
  return messages.reduce(
    (count, message) =>
      count +
      message.parts.filter(
        (part) => "output" in part && heldReviewId(part.output) !== null,
      ).length,
    0,
  );
}

// What a wake row says: the cards its turn delivered, by their own headlines,
// and what each answer sent on, from the result row's recorded outcome.
// `who` hears the answers: the chat's Expert, or Otto.
export function answeredLabel(
  messages: UIMessage<unknown, UIDataTypes, UITools>[],
  wakeIndex: number,
  who: string = AUTOPILOT_NAME,
): string {
  const asks = new Map<string, string>();
  for (const message of messages.slice(0, wakeIndex)) {
    for (const part of message.parts) {
      if (!("output" in part)) continue;
      const card = heldCardOutput(part.output);
      const reviewId = card ? str(card.review_id) : null;
      if (!card || !reviewId) continue;
      asks.set(reviewId, heldAskText(card, heldToolName(card, partTool(part))));
    }
  }
  const byOutcome = new Map<
    AnswerKind | null,
    { names: string[]; notes: number }
  >();
  for (const message of messages.slice(wakeIndex + 1)) {
    if (getHeldCallRowKind(message.metadata) !== "result") break;
    const held = (message.metadata as { held_call: Record<string, unknown> })
      .held_call;
    const tool = str(held?.tool_name);
    const name =
      asks.get(str(held?.review_id) ?? "") ?? (tool && fallbackAsk(tool));
    if (!name) continue;
    const outcome = str(held?.outcome);
    const recorded =
      outcome && OUTCOMES.has(outcome) ? (outcome as HeldOutcomeKind) : null;
    // Only a read closes after an identical re-read already delivered it.
    const kind =
      recorded === "closed" && isHeldReadId(str(held?.review_id))
        ? "closed-read"
        : recorded;
    const group = byOutcome.get(kind) ?? { names: [], notes: 0 };
    byOutcome.set(kind, {
      names: [...group.names, name],
      notes: group.notes + (str(held?.note) !== null ? 1 : 0),
    });
  }
  if (!byOutcome.size) return "Approval answered";
  const clauses = [...byOutcome].map(([outcome, { names, notes }]) =>
    [
      `${names.join(", ")}.`,
      outcome && sentOn(outcome, names.length > 1, notes, who),
    ]
      .filter(Boolean)
      .join(" "),
  );
  return `Approval answered: ${clauses.join(" ")}`;
}

// The note a person sent with their answer, as their own message reads it:
// "Rejected: use the shared drive instead". Null when they wrote none.
export function heldNoteText(metadata: unknown): string | null {
  if (getHeldCallRowKind(metadata) !== "result") return null;
  const held = (metadata as { held_call: Record<string, unknown> }).held_call;
  const note = str(held?.note);
  if (!note) return null;
  const read = isHeldReadId(str(held?.review_id));
  const outcome = str(held?.outcome);
  if (outcome === "approved")
    return `${read ? "Released" : "Approved"}: ${note}`;
  if (outcome === "rejected")
    return `${read ? "Kept out" : "Rejected"}: ${note}`;
  return note;
}

// A live chat can hold one result row twice, under two ids. Only a repeat
// within the same answer is dropped: the same call proposed again later is
// held under the same review id, and its answer is a new one.
export function withoutRepeatedResults<Row extends { metadata?: unknown }>(
  rows: Row[],
): Row[] {
  let seen = new Set<string>();
  const kept = rows.filter((row) => {
    if (getHeldCallRowKind(row.metadata) !== "result") {
      seen = new Set();
      return true;
    }
    const held = (row.metadata as { held_call: Record<string, unknown> })
      .held_call;
    const reviewId = str(held?.review_id);
    if (!reviewId) return true;
    if (seen.has(reviewId)) return false;
    seen.add(reviewId);
    return true;
  });
  // Same array back when nothing was dropped, so memos keyed on it hold.
  return kept.length === rows.length ? rows : kept;
}

// Every answer writes a result row, but only an approval's carries a result;
// a note written with the answer goes with it whatever came of the card.
function sentOn(
  outcome: AnswerKind,
  several: boolean,
  notes: number,
  who: string,
): string {
  const clause = outcomeClause(outcome, several, notes, who);
  if (!notes || ["approved", "rejected", "expired"].includes(outcome))
    return clause;
  return `${clause} ${yourNotes(notes, true)} ${wasSent(notes)} to ${who}.`;
}

function yourNotes(notes: number, capital: boolean) {
  return `${capital ? "Your" : "your"} ${notes > 1 ? "notes" : "note"}`;
}

function wasSent(notes: number) {
  return notes > 1 ? "were sent" : "was sent";
}

function outcomeClause(
  outcome: AnswerKind,
  several: boolean,
  notes: number,
  who: string,
): string {
  switch (outcome) {
    case "approved":
      return `${several ? "Results" : "Result"} sent to ${who}${notes ? `, with ${yourNotes(notes, false)}` : ""}.`;
    case "rejected":
      return notes
        ? `Declined; ${yourNotes(notes, false)} ${wasSent(notes)} to ${who}.`
        : `Declined; nothing was sent to ${who}.`;
    case "expired":
      return notes
        ? `Expired; only ${yourNotes(notes, false)} ${wasSent(notes)} to ${who}.`
        : `Expired; nothing was sent to ${who}.`;
    case "closed":
      return "Closed; nothing ran.";
    case "closed-read":
      return `Closed; nothing was released, or ${who} already had it.`;
    case "unknown":
      return "Unclear; check before relying on it.";
  }
}

function heldReviewId(output: unknown): string | null {
  const reviewId = heldCardOutput(output)?.review_id;
  return typeof reviewId === "string" ? reviewId : null;
}

function heldCardOutput(output: unknown): Record<string, unknown> | null {
  let value = output;
  if (typeof value === "string") {
    try {
      value = JSON.parse(value);
    } catch {
      return null;
    }
  }
  if (
    !value ||
    typeof value !== "object" ||
    (value as { type?: unknown }).type !== "approval_required"
  )
    return null;
  return value as Record<string, unknown>;
}

function partTool(part: { type: string; toolName?: unknown }): string {
  if (part.type === "dynamic-tool") return str(part.toolName) ?? "";
  return part.type.startsWith("tool-") ? part.type.slice(5) : "";
}

function str(value: unknown): string | null {
  return typeof value === "string" && value ? value : null;
}

export type HeldOutcomeKind =
  | "approved"
  | "rejected"
  | "expired"
  | "closed"
  | "unknown";

type AnswerKind = HeldOutcomeKind | "closed-read";

export interface HeldOutcome {
  outcome: HeldOutcomeKind;
  // The run's own output, as the tool would have returned it directly.
  output: unknown;
  // The arguments as the card showed them; the card itself is gone by now.
  card?: HeldCard;
}

export type HeldCard = ReturnType<typeof cardArguments>;

const OUTCOMES = new Set<string>([
  "approved",
  "rejected",
  "expired",
  "closed",
  "unknown",
]);
// Anchored at the end: the output itself may contain the closing tag.
const RESULT_RE =
  /<held_call_result[^>]*>\n?([\s\S]*?)\n?<\/held_call_result>\s*$/;

export function getHeldOutcomes(
  messages: UIMessage<unknown, UIDataTypes, UITools>[],
): Map<string, HeldOutcome> {
  const outcomes = new Map<string, HeldOutcome>();
  // Held calls not yet paired with a result, oldest first per review id.
  const unanswered = new Map<string, string[]>();
  for (const message of messages) {
    const held = heldCallMetadata(message.metadata);
    if (!held) {
      for (const part of message.parts) {
        if (!("output" in part) || !("toolCallId" in part)) continue;
        const reviewId = heldReviewId(part.output);
        if (reviewId === null) continue;
        unanswered.set(reviewId, [
          ...(unanswered.get(reviewId) ?? []),
          part.toolCallId,
        ]);
      }
      continue;
    }
    const text = message.parts
      .map((part) => (part.type === "text" ? part.text : ""))
      .join("");
    const body = RESULT_RE.exec(text)?.[1] ?? "";
    const outcome: HeldOutcome = {
      // Rows persisted before the outcome was recorded say "Nothing ran" when refused.
      outcome:
        held.outcome ??
        (body.startsWith("Nothing ran") ? "closed" : "approved"),
      output: parseOutput(body),
      card: held.card,
    };
    outcomes.set(held.toolCallId, outcome);
    // The SDK engine records a stand-in id, not the model's; the review id
    // pairs the result with the earliest held call still waiting on it.
    const waiting = held.reviewId ? unanswered.get(held.reviewId) : undefined;
    if (!waiting?.length) continue;
    const index = waiting.includes(held.toolCallId)
      ? waiting.indexOf(held.toolCallId)
      : 0;
    outcomes.set(waiting[index], outcome);
    waiting.splice(index, 1);
  }
  return outcomes;
}

// A part drawn outside the chain renders from what its held call returned, as
// a chain row does through applyHeldOutcome.
export function withHeldOutcome(
  part: MessagePart,
  outcomes: ReadonlyMap<string, HeldOutcome>,
): MessagePart {
  if (!("toolCallId" in part) || !("output" in part)) return part;
  if (heldReviewId(part.output) === null) return part;
  const outcome = outcomes.get(part.toolCallId);
  return outcome ? ({ ...part, output: outcome.output } as MessagePart) : part;
}

function heldCallMetadata(metadata: unknown) {
  if (!metadata || typeof metadata !== "object") return null;
  const held = (metadata as { held_call?: unknown }).held_call;
  if (!held || typeof held !== "object") return null;
  const { tool_call_id, review_id, outcome } = held as Record<string, unknown>;
  if (typeof tool_call_id !== "string" || !tool_call_id) return null;
  const card = cardArguments(held as Record<string, unknown>);
  return {
    toolCallId: tool_call_id,
    reviewId: typeof review_id === "string" ? review_id : null,
    outcome:
      typeof outcome === "string" && OUTCOMES.has(outcome)
        ? (outcome as HeldOutcomeKind)
        : null,
    card: Object.keys(card.args).length > 0 ? card : undefined,
  };
}

function parseOutput(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}
